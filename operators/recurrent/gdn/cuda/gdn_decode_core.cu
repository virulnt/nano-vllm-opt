// Qwen3.5 GDN decode core：按 state slot 原地更新 recurrent state。
//
//   packed Q/K/V + [b|a]
//            |
//      Q/K norm + gate
//            |
//      GDN recurrence
//            |
//   update recurrent state
//            |
//     output / epilogue
//
// 每个 CTA 处理一个 (batch, value head)，state 直接从 persistent pool 读写。
//
// kernel 按 GdnEpilogue 模板化出三个变体，共用同一份 recurrence、layout 与同步不变式：
//   Raw                     = 现有生产 core，直接写 BF16 readout；
//   GatedNorm               = V2 primitive，epilogue 复现 standalone gated_rmsnorm_quant 的
//                             RMSNorm/SiLU-gate 数值边界（不接生产 dispatch）；
//   GatedNormWithHeadAbsmax = V3 stage 1，在 GatedNorm 上追加 per-(sequence, value_head)
//                             absmax，配合本文件的 gdn_quant_finalize_kernel 产出
//                             token 级 INT8/FP8 payload + scale。
// 三个 recurrent 变体各自有独立的零 spill 资源门禁，互不复用属性结果。

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>
#include <torch/types.h>

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "quant_policy.cuh"

namespace nano_gdn {

namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kHeadDim = 128;
constexpr int kRowsPerWarp = kHeadDim / kWarps;  // 16
constexpr int kColsPerLane = 4;
constexpr float kSoftplusThreshold = 20.0f;

static_assert(kHeadDim == 32 * kColsPerLane, "一个 warp 的 32 个 lane 各持 4 列，正好覆盖 V=128");
static_assert(kHeadDim % kWarps == 0, "K 行必须能均分到 8 个 warp");
static_assert(sizeof(c10::Float8_e4m3fn) == sizeof(__nv_fp8_e4m3),
              "torch 与 CUDA 的 E4M3 标量宽度必须一致，否则 payload 会错位");

// epilogue 变体：只改变收尾，recurrence / state layout / CTA 映射完全一致。
enum class GdnEpilogue {
    Raw,                      // 现有生产 core：直接写 BF16 readout
    GatedNorm,                // V2 primitive：epilogue 内做 Gated RMSNorm
    GatedNormWithHeadAbsmax,  // V3 stage 1：GatedNorm + per-(sequence, value_head) absmax
};

template <bool kDtBiasIsBF16>
__device__ __forceinline__ float load_dt_bias(const void *dt_bias, int hv) {
    if constexpr (kDtBiasIsBF16) {
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16 *>(dt_bias)[hv]);
    } else {
        return reinterpret_cast<const float *>(dt_bias)[hv];
    }
}

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    }
    return value;
}

// fmaxf 归约保持 nanmax 口径：NaN 不污染 max 结果。
__device__ __forceinline__ float warp_max(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset));
    }
    return value;
}

// 单 token GDN recurrence，1 CTA = (sequence, value_head)，state 全程驻寄存器（映射见文件头）。
// dt_bias 按参数实际 dtype 模板化载入后升 FP32，避免在 Python 侧物化一份 FP32 副本。
// kEpilogue 只改变收尾：Raw 写 BF16 readout；GatedNorm 由 warp0 复现 standalone
// gated_rmsnorm_quant kernel 的 RMSNorm/SiLU-gate 数值边界；GatedNormWithHeadAbsmax 在其上
// 追加 per-(sequence, value_head) absmax。Raw 路径经 if constexpr 编译期裁掉全部
// epilogue 代码，不引入 runtime branch。
template <bool kDtBiasIsBF16, GdnEpilogue kEpilogue>
__global__ void __launch_bounds__(kThreads)
    gdn_decode_core_kernel(const __nv_bfloat16 *__restrict__ mixed_qkv,  // [B, C]:(qkv_stride, 1)，packed [Q | K | V]
                           const __nv_bfloat16 *__restrict__ a,          // [B, HV]:(gate_stride, 1)
                           const __nv_bfloat16 *__restrict__ b,          // [B, HV]:(gate_stride, 1)
                           const float *__restrict__ A_log,              // [HV]
                           const void *__restrict__ dt_bias,             // [HV]，BF16 或 FP32
                           float *__restrict__ pool,                     // [capacity, HV, K, V]，原地
                           const int64_t *__restrict__ state_slots,      // [B]
                           __nv_bfloat16 *__restrict__ out,              // [B, HV, V]
                           const __nv_bfloat16 *__restrict__ output_gate,   // [B, HV, V]，Raw 为 nullptr
                           const __nv_bfloat16 *__restrict__ norm_weight,   // [V]，Raw 为 nullptr
                           float *__restrict__ head_absmax,  // [B, HV]，仅 GatedNormWithHeadAbsmax
                           int num_key_heads, int num_value_heads, int64_t qkv_stride, int capacity, int gate_stride,
                           int64_t gate_token_stride, int64_t gate_head_stride, float scale, float recurrence_eps,
                           float norm_eps) {
    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_v[kHeadDim];
    __shared__ __align__(16) float s_delta[kHeadDim];
    __shared__ __align__(16) float s_red[kWarps][kHeadDim];  // 跨 warp 归约，pred 与 o 复用
    __shared__ float s_decay;
    __shared__ float s_beta;

    const int hv = blockIdx.x;
    const int64_t sequence = blockIdx.y;
    const int h = hv / (num_value_heads / num_key_heads);
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid % 32;

    const int64_t slot = state_slots[sequence];
    // 非法 slot 必须显式失败：当成 padding 会静默改写别的请求的 state。-UNDEBUG 保证断言不被删。
    assert(slot >= 0 && slot < capacity && "GDN state slot 越界");

    // 阶段 1: prologue——warp0 独占 Q/K 全部 128 维做 L2 norm，其余 warp 并行写 s_v，
    // thread 0 算 decay 与 beta。4 个 32 维 chunk 的部分和仍按 (sum0+sum1)+(sum2+sum3)
    // 分组（chunk i 的 lane 分布与历史上 warp i 的完全一致，部分和逐位相同），单 warp
    // ownership 省掉原来 s_sq 就绪所需的一次 CTA barrier。
    const __nv_bfloat16 *token = mixed_qkv + sequence * qkv_stride;
    if (warp == 0) {
        float q01 = 0.0f;
        float q23 = 0.0f;
        float k01 = 0.0f;
        float k23 = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int dim = lane + i * 32;
            const float q = __bfloat162float(token[h * kHeadDim + dim]);
            const float k = __bfloat162float(token[num_key_heads * kHeadDim + h * kHeadDim + dim]);
            // 先暂存 raw 值，拿到 scale 后从 smem 回读缩放，避免在寄存器里常驻 8 个分量。
            s_q[dim] = q;
            s_k[dim] = k;
            const float qq = warp_sum(q * q);
            const float kk = warp_sum(k * k);
            if (lane == 0) {
                if (i < 2) {
                    q01 += qq;
                    k01 += kk;
                } else {
                    q23 += qq;
                    k23 += kk;
                }
            }
        }
        const float sum_q = q01 + q23;
        const float sum_k = k01 + k23;
        const float q_scale =
            __shfl_sync(0xffffffffu, lane == 0 ? rsqrtf(sum_q + recurrence_eps) * scale : 0.0f, 0);
        const float k_scale = __shfl_sync(0xffffffffu, lane == 0 ? rsqrtf(sum_k + recurrence_eps) : 0.0f, 0);
        __syncwarp();  // 上面暂存的 raw s_q/s_k 对 warp0 全部 lane 可见后再缩放
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int dim = lane + i * 32;
            s_q[dim] *= q_scale;
            s_k[dim] *= k_scale;
        }
    }
    // warp 1..7 跳过 Q/K norm 直接写 s_v，与 warp0 并行；warp0 在完成 Q/K norm 后写
    // s_v[0..31]——这部分只能由它自己写，且必须排在其 warp 级归约之后。
    if (tid < kHeadDim) {
        s_v[tid] = __bfloat162float(token[2 * num_key_heads * kHeadDim + hv * kHeadDim + tid]);
    }
    if (tid == 0) {
        const int64_t gate_index = sequence * static_cast<int64_t>(gate_stride) + hv;
        const float x = __bfloat162float(a[gate_index]) + load_dt_bias<kDtBiasIsBF16>(dt_bias, hv);
        const float softplus = x > kSoftplusThreshold ? x : log1pf(expf(x));
        s_decay = expf(-expf(A_log[hv]) * softplus);
        // sigmoid 先舍到 BF16 再升回 FP32：复现生产路径 `in_proj_b(...).sigmoid()` 的 BF16 输出。
        const float sigmoid = 1.0f / (1.0f + expf(-__bfloat162float(b[gate_index])));
        s_beta = __bfloat162float(__float2bfloat16(sigmoid));
    }
    __syncthreads();  // s_q / s_k / s_v / s_decay / s_beta 对全 CTA 可见

    // 阶段 2: pass 1——state 进寄存器并衰减，同时算 pred = k̂ᵀ S 的本 warp 部分和。
    float *const state = pool + (slot * num_value_heads + hv) * static_cast<int64_t>(kHeadDim * kHeadDim);
    const float decay = s_decay;
    float4 s[kRowsPerWarp];
    float4 pred = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int i = 0; i < kRowsPerWarp; ++i) {
        const int row = warp + kWarps * i;
        float4 value = *reinterpret_cast<const float4 *>(state + row * kHeadDim + lane * kColsPerLane);
        value.x *= decay;
        value.y *= decay;
        value.z *= decay;
        value.w *= decay;
        s[i] = value;
        const float kr = s_k[row];
        pred.x = fmaf(kr, value.x, pred.x);
        pred.y = fmaf(kr, value.y, pred.y);
        pred.z = fmaf(kr, value.z, pred.z);
        pred.w = fmaf(kr, value.w, pred.w);
    }
    *reinterpret_cast<float4 *>(&s_red[warp][lane * kColsPerLane]) = pred;
    __syncthreads();  // 8 个 warp 的 pred 部分和全部落到 s_red
    if (tid < kHeadDim) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            total += s_red[w][tid];
        }
        s_delta[tid] = s_beta * (s_v[tid] - total);
    }
    __syncthreads();  // s_delta 就绪；此后 s_red 可复用

    // 阶段 3: pass 2——rank-1 更新、写回 pool、并算 o = q̂ᵀ S 的本 warp 部分和。
    const float4 delta = *reinterpret_cast<const float4 *>(&s_delta[lane * kColsPerLane]);
    float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int i = 0; i < kRowsPerWarp; ++i) {
        const int row = warp + kWarps * i;
        const float kr = s_k[row];
        const float qr = s_q[row];
        float4 value = s[i];
        value.x = fmaf(kr, delta.x, value.x);
        value.y = fmaf(kr, delta.y, value.y);
        value.z = fmaf(kr, delta.z, value.z);
        value.w = fmaf(kr, delta.w, value.w);
        *reinterpret_cast<float4 *>(state + row * kHeadDim + lane * kColsPerLane) = value;
        o.x = fmaf(qr, value.x, o.x);
        o.y = fmaf(qr, value.y, o.y);
        o.z = fmaf(qr, value.z, o.z);
        o.w = fmaf(qr, value.w, o.w);
    }
    *reinterpret_cast<float4 *>(&s_red[warp][lane * kColsPerLane]) = o;
    // 这个 barrier 同时保证：所有 warp 已完成 pass 2 开头对 s_delta 的读取，
    // epilogue 在此之后才能复用 s_delta。
    __syncthreads();  // 8 个 warp 的 o 部分和全部落到 s_red

    if constexpr (kEpilogue == GdnEpilogue::Raw) {
        if (tid < kHeadDim) {
            float total = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                total += s_red[w][tid];
            }
            out[(sequence * num_value_heads + hv) * kHeadDim + tid] = __float2bfloat16(total);
        }
    } else {
        // 阶段 4: Gated RMSNorm epilogue。先把 head 输出舍到 BF16 再升回 FP32 写入 s_delta，
        // 复现 standalone 路径「core_out 以 BF16 落盘后再读回 FP32」的数值边界——这一步不能省。
        if (tid < kHeadDim) {
            float total = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                total += s_red[w][tid];
            }
            s_delta[tid] = __bfloat162float(__float2bfloat16(total));
        }
        __syncthreads();  // s_delta 的 BF16-rounded 表示对 warp0 可见
        if (warp == 0) {
            // RMS 归约与 standalone gated_rmsnorm_quant_kernel 同口径：lane 步进累加后 warp 归约。
            float sumsq = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float value = s_delta[lane + i * 32];
                sumsq += value * value;
            }
            sumsq = warp_sum(sumsq);
            const float inv_rms = __shfl_sync(
                0xffffffffu, lane == 0 ? rsqrtf(sumsq / static_cast<float>(kHeadDim) + norm_eps) : 0.0f, 0);
            const __nv_bfloat16 *gate_head = output_gate + sequence * gate_token_stride + hv * gate_head_stride;
            [[maybe_unused]] float local_absmax = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int dim = lane + i * 32;
                // 与 standalone producer 相同的逐级舍入边界：normalize→BF16，×weight→BF16，
                // ×SiLU(z)→BF16。
                const __nv_bfloat16 normalized = __float2bfloat16(s_delta[dim] * inv_rms);
                const __nv_bfloat16 weighted =
                    __float2bfloat16(__bfloat162float(normalized) * __bfloat162float(norm_weight[dim]));
                const float gate_value = __bfloat162float(gate_head[dim]);
                const float silu = gate_value / (1.0f + expf(-gate_value));
                const __nv_bfloat16 output = __float2bfloat16(__bfloat162float(weighted) * silu);
                out[(sequence * num_value_heads + hv) * kHeadDim + dim] = output;
                if constexpr (kEpilogue == GdnEpilogue::GatedNormWithHeadAbsmax) {
                    // absmax 基于 BF16 round 后的最终输出（不是 rounding 前的 FP32）；
                    // fmaxf 的 nanmax 口径与 standalone producer 一致：NaN 不污染 scale，
                    // payload 自身保留 NaN。
                    local_absmax = fmaxf(local_absmax, fabsf(__bfloat162float(output)));
                }
            }
            if constexpr (kEpilogue == GdnEpilogue::GatedNormWithHeadAbsmax) {
                const float max_value = warp_max(local_absmax);
                if (lane == 0) {
                    head_absmax[sequence * num_value_heads + hv] = max_value;
                }
            }
        }
    }
}

// token 级量化收尾：Stage 1（gdn_decode_core_kernel<GatedNormWithHeadAbsmax>）的
// 1 CTA = (sequence, value_head) 算不出 token-wide scale（CTA 之间没有同步），因此这里
// 1 CTA = 1 token，先跨全部 value head 归约 per-head absmax 得 token scale，再把
// [HV, 128] BF16 payload 量化写出。量化尾段由 QuantPolicy 注入（quant_policy.cuh），
// 与 standalone gated_rmsnorm_quant_kernel 同口径；不假设 HV == 32。
template <typename QuantPolicy>
__global__ void __launch_bounds__(kThreads)
    gdn_quant_finalize_kernel(const __nv_bfloat16 *__restrict__ normed,  // [B, HV, 128] contiguous
                              const float *__restrict__ head_absmax,     // [B, HV]
                              typename QuantPolicy::payload_t *__restrict__ q,  // [B, HV, 128] contiguous
                              float *__restrict__ scale,                        // [B]
                              int num_value_heads) {
    __shared__ float s_warp[kWarps];
    const int64_t sequence = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid % 32;

    // 阶段 1: token absmax = 全部 value head 的 per-head absmax 的 max（一般 block reduction）。
    float local_max = 0.0f;
    for (int h = tid; h < num_value_heads; h += kThreads) {
        local_max = fmaxf(local_max, head_absmax[sequence * num_value_heads + h]);
    }
    local_max = warp_max(local_max);
    if (lane == 0) {
        s_warp[warp] = local_max;
    }
    __syncthreads();  // 各 warp 的部分 max 对 warp0 可见
    if (warp == 0) {
        local_max = lane < kWarps ? s_warp[lane] : 0.0f;
        local_max = warp_max(local_max);
        if (lane == 0) {
            s_warp[0] = local_max;
        }
    }
    __syncthreads();  // token absmax 对全 CTA 可见后再定 scale 并量化
    const float token_scale = QuantPolicy::scale(s_warp[0]);
    if (tid == 0) {
        scale[sequence] = token_scale;
    }

    // 阶段 2: 量化整行 [HV, 128]——只做 payload 转换，不重算 norm / gate / absmax。
    const float inv_scale = 1.0f / token_scale;
    const int64_t total = static_cast<int64_t>(num_value_heads) * kHeadDim;
    const __nv_bfloat16 *src = normed + sequence * total;
    typename QuantPolicy::payload_t *dst = q + sequence * total;
    for (int64_t index = tid; index < total; index += kThreads) {
        dst[index] = QuantPolicy::quantize(__bfloat162float(src[index]), token_scale, inv_scale);
    }
}

}  // namespace

namespace {

// 两个模板实例共享同一份寄存器/local 预算判定：取两者中更差的一侧上报。
cudaFuncAttributes worst_of(const cudaFuncAttributes &lhs, const cudaFuncAttributes &rhs) {
    cudaFuncAttributes worst = lhs;
    worst.numRegs = std::max(lhs.numRegs, rhs.numRegs);
    worst.localSizeBytes = std::max(lhs.localSizeBytes, rhs.localSizeBytes);
    worst.sharedSizeBytes = std::max(lhs.sharedSizeBytes, rhs.sharedSizeBytes);
    worst.maxThreadsPerBlock = std::min(lhs.maxThreadsPerBlock, rhs.maxThreadsPerBlock);
    return worst;
}

void check_kernel_attributes(const char *kernel_name, const std::map<std::string, int64_t> &attributes) {
    TORCH_CHECK(attributes.at("max_threads_per_block") >= kThreads, kernel_name, " 的 CTA 需要 ", kThreads,
                " 线程，但本设备上该 kernel 只允许 ", attributes.at("max_threads_per_block"));
    // 零 spill 门禁：localSizeBytes 覆盖 ptxas 的 spill store/load 与任何 local 数组。state 一旦落到
    // local memory，「读一次写一次」的设计前提就没了，性能会静默退化，必须在这里显式失败。
    TORCH_CHECK(attributes.at("local_size_bytes") == 0, kernel_name, " kernel 使用了 ",
                attributes.at("local_size_bytes"), " 字节 local memory（寄存器 spill 或 local 数组）；",
                "零 spill 是该 kernel 的性能不变式，请检查 ptxas -v 与寄存器预算（当前 numRegs=",
                attributes.at("num_regs"), "）");
}

// 同一 epilogue 下两个 dt_bias dtype 实例取更差一侧；不同 epilogue 的资源占用各自独立上报，
// 不让 GatedNorm / QuantPrep 的寄存器增长污染 Raw 的门禁。
template <GdnEpilogue kEpilogue>
std::map<std::string, int64_t> decode_core_attributes() {
    cudaFuncAttributes with_bias{};
    cudaFuncAttributes without_bias{};
    C10_CUDA_CHECK(cudaFuncGetAttributes(&with_bias, gdn_decode_core_kernel<true, kEpilogue>));
    C10_CUDA_CHECK(cudaFuncGetAttributes(&without_bias, gdn_decode_core_kernel<false, kEpilogue>));
    const cudaFuncAttributes worst = worst_of(with_bias, without_bias);
    return {
        {"threads_per_block", kThreads},
        {"num_regs", worst.numRegs},
        {"local_size_bytes", static_cast<int64_t>(worst.localSizeBytes)},
        {"shared_size_bytes", static_cast<int64_t>(worst.sharedSizeBytes)},
        {"max_threads_per_block", worst.maxThreadsPerBlock},
    };
}

}  // namespace

/// \brief 读取 Raw decode core kernel 的资源属性（两个 dt_bias dtype 实例取更差一侧）。
/// \return threads_per_block / num_regs / local_size_bytes / shared_size_bytes / max_threads_per_block。
///
/// 只覆盖 GdnEpilogue::Raw（现有生产 core）；GatedNorm / QuantPrep 变体各自有独立的
/// attributes 入口。供 benchmark 与测试记录寄存器预算并断言零 spill；生产 launch 首次调用时
/// 用同一组属性做门禁。
std::map<std::string, int64_t> gdn_decode_core_kernel_attributes() {
    return decode_core_attributes<GdnEpilogue::Raw>();
}

/// \brief 读取 GatedNorm（V2）epilogue 变体的资源属性，口径同 gdn_decode_core_kernel_attributes。
std::map<std::string, int64_t> gdn_decode_core_gated_norm_kernel_attributes() {
    return decode_core_attributes<GdnEpilogue::GatedNorm>();
}

/// \brief 读取 GatedNormWithHeadAbsmax（V3 stage 1）变体的资源属性，口径同上。
std::map<std::string, int64_t> gdn_decode_core_quant_prep_kernel_attributes() {
    return decode_core_attributes<GdnEpilogue::GatedNormWithHeadAbsmax>();
}

namespace {

// 校验 packed [b | a] 并解析列基址；B=0 时返回空指针对（不参与寻址），gate_stride 恒为 2*HV。
std::pair<const __nv_bfloat16 *, const __nv_bfloat16 *> resolve_packed_ba(const at::Tensor &mixed_qkv,
                                                                          const at::Tensor &ba,
                                                                          int64_t num_value_heads) {
    TORCH_CHECK(ba.is_cuda() && ba.device() == mixed_qkv.device(),
                "gdn_decode_core requires all tensors on the same CUDA device");
    TORCH_CHECK(ba.is_contiguous(), "gdn_decode_core requires contiguous inputs");
    TORCH_CHECK(ba.scalar_type() == at::kBFloat16, "gdn_decode_core_packed only supports bfloat16 ba, got ",
                ba.scalar_type());
    TORCH_CHECK(ba.dim() == 2, "gdn_decode_core_packed: ba must be [B, 2*HV]");
    TORCH_CHECK(ba.size(0) == mixed_qkv.size(0) && ba.size(1) == 2 * num_value_heads,
                "ba must be [B, 2*HV] with HV=", num_value_heads, ", got ", ba.sizes());
    if (mixed_qkv.size(0) == 0) {
        return {nullptr, nullptr};
    }
    const auto *base = reinterpret_cast<const __nv_bfloat16 *>(ba.data_ptr<at::BFloat16>());
    return {base + num_value_heads, base};
}

// output_gate 是 qkvz split 后的 view [B, HV, V]：末维连续、head 步长恰为 V，token 步长
// 允许大于 HV*V——绝不要求 contiguous，也不允许调用侧 .contiguous() 物化副本。
void check_output_gate_and_weight(const at::Tensor &output_gate, const at::Tensor &norm_weight,
                                  const at::Tensor &mixed_qkv, int64_t num_value_heads) {
    TORCH_CHECK(output_gate.is_cuda() && output_gate.device() == mixed_qkv.device(),
                "gdn_decode_core requires all tensors on the same CUDA device");
    TORCH_CHECK(output_gate.scalar_type() == at::kBFloat16, "output_gate must be bfloat16, got ",
                output_gate.scalar_type());
    TORCH_CHECK(output_gate.dim() == 3 && output_gate.size(0) == mixed_qkv.size(0) &&
                    output_gate.size(1) == num_value_heads && output_gate.size(2) == kHeadDim,
                "output_gate must be [B, HV, 128] with HV=", num_value_heads, ", got ", output_gate.sizes());
    TORCH_CHECK(output_gate.stride(2) == 1 && output_gate.stride(1) == kHeadDim,
                "output_gate requires stride(2)==1 and stride(1)==128, got strides ", output_gate.strides());
    TORCH_CHECK(output_gate.size(0) <= 1 || output_gate.stride(0) >= num_value_heads * kHeadDim,
                "output_gate requires stride(0) >= HV*V, got stride ", output_gate.stride(0));
    TORCH_CHECK(norm_weight.is_cuda() && norm_weight.device() == mixed_qkv.device(),
                "gdn_decode_core requires all tensors on the same CUDA device");
    TORCH_CHECK(norm_weight.scalar_type() == at::kBFloat16, "norm_weight must be bfloat16, got ",
                norm_weight.scalar_type());
    TORCH_CHECK(norm_weight.dim() == 1 && norm_weight.size(0) == kHeadDim, "norm_weight must be [128], got ",
                norm_weight.sizes());
    TORCH_CHECK(norm_weight.is_contiguous(), "norm_weight must be contiguous");
}

// 校验与 launch：a / b 指针已按 packed 布局解析，gate_stride 为它们的行步长（元素）。
// output_gate / norm_weight / head_absmax 仅在 epilogue 变体下非空；Raw 调用全部传空，
// 编译期裁掉相关路径。
template <GdnEpilogue kEpilogue>
at::Tensor launch_gdn_decode_core(const at::Tensor &mixed_qkv, const at::Tensor &gate_owner, const __nv_bfloat16 *a,
                                  const __nv_bfloat16 *b, int64_t gate_stride, const at::Tensor &A_log,
                                  const at::Tensor &dt_bias, const at::Tensor &recurrent_state,
                                  const at::Tensor &state_slots, int64_t num_key_heads, int64_t head_dim, double scale,
                                  double recurrence_eps, const __nv_bfloat16 *output_gate = nullptr,
                                  int64_t gate_token_stride = 0, int64_t gate_head_stride = 0,
                                  const __nv_bfloat16 *norm_weight = nullptr, float *head_absmax = nullptr,
                                  double norm_eps = 0.0) {
    for (const auto *tensor : {&mixed_qkv, &gate_owner, &A_log, &dt_bias, &recurrent_state, &state_slots}) {
        TORCH_CHECK(tensor->is_cuda() && tensor->device() == mixed_qkv.device(),
                    "gdn_decode_core requires all tensors on the same CUDA device");
    }
    for (const auto *tensor : {&gate_owner, &A_log, &dt_bias, &recurrent_state, &state_slots}) {
        TORCH_CHECK(tensor->is_contiguous(), "gdn_decode_core requires contiguous inputs (except mixed_qkv rows)");
    }
    // mixed_qkv 只要求最后维连续：它通常是 in_proj_qkvz 输出 [B, C + value_dim] 的前 C 列视图，
    // 由 causal_conv_update_packed 原地写好；行步长直接取 stride(0)（B<=1 时不参与寻址）。
    TORCH_CHECK(mixed_qkv.dim() == 2 && (mixed_qkv.size(1) == 0 || mixed_qkv.stride(1) == 1),
                "gdn_decode_core requires mixed_qkv [B, C] with a contiguous last dim, got strides ",
                mixed_qkv.strides());
    TORCH_CHECK(mixed_qkv.size(0) <= 1 || mixed_qkv.stride(0) >= mixed_qkv.size(1),
                "gdn_decode_core requires mixed_qkv.stride(0) >= C, got stride ", mixed_qkv.stride(0),
                " for C=", mixed_qkv.size(1));
    TORCH_CHECK(mixed_qkv.scalar_type() == at::kBFloat16, "gdn_decode_core only supports bfloat16 mixed_qkv, got ",
                mixed_qkv.scalar_type());
    TORCH_CHECK(A_log.scalar_type() == at::kFloat, "A_log must be float32, got ", A_log.scalar_type());
    TORCH_CHECK(dt_bias.scalar_type() == at::kBFloat16 || dt_bias.scalar_type() == at::kFloat,
                "dt_bias must be bfloat16 or float32, got ", dt_bias.scalar_type());
    TORCH_CHECK(recurrent_state.scalar_type() == at::kFloat, "recurrent_state must be float32");
    TORCH_CHECK(state_slots.scalar_type() == at::kLong, "state_slots must be int64");
    TORCH_CHECK(mixed_qkv.dim() == 2 && A_log.dim() == 1 && dt_bias.dim() == 1 && recurrent_state.dim() == 4 &&
                    state_slots.dim() == 1,
                "gdn_decode_core: mixed_qkv [B,C], A_log/dt_bias [HV], recurrent_state [capacity,HV,K,V], "
                "state_slots [B]");
    TORCH_CHECK(head_dim == kHeadDim && recurrent_state.size(2) == kHeadDim && recurrent_state.size(3) == kHeadDim,
                "gdn_decode_core v1 only supports K = V = 128, got head_dim=", head_dim,
                " state=", recurrent_state.sizes());

    const int64_t batch = mixed_qkv.size(0);
    const int64_t conv_dim = mixed_qkv.size(1);
    const int64_t qkv_stride = batch > 1 ? mixed_qkv.stride(0) : conv_dim;
    const int64_t capacity = recurrent_state.size(0);
    const int64_t num_value_heads = recurrent_state.size(1);
    TORCH_CHECK(num_key_heads > 0 && num_value_heads % num_key_heads == 0, "HV must be a multiple of H");
    TORCH_CHECK(A_log.size(0) == num_value_heads && dt_bias.size(0) == num_value_heads, "A_log/dt_bias must be [HV]");
    TORCH_CHECK(conv_dim == 2 * num_key_heads * head_dim + num_value_heads * head_dim, "mixed_qkv width ", conv_dim,
                " != 2*H*K + HV*V");
    TORCH_CHECK(state_slots.size(0) == batch, "state_slots must hold one slot per sequence, got ", state_slots.size(0),
                " for batch ", batch);
    TORCH_CHECK(capacity <= std::numeric_limits<int>::max(), "capacity exceeds the CUDA kernel index range");
    TORCH_CHECK(gate_stride <= std::numeric_limits<int>::max(), "gate stride exceeds the CUDA kernel index range");
    // state 按 float4 读写；contiguous 不蕴含 16 字节对齐（任意 storage offset 的 view 也 contiguous）。
    TORCH_CHECK((reinterpret_cast<uintptr_t>(recurrent_state.data_ptr()) & 0xF) == 0,
                "recurrent_state must be 16-byte aligned for float4 access");

    const at::cuda::CUDAGuard guard(mixed_qkv.device());
    // 与 causal_conv_update_qkv 同一理由：首次调用核对 launch 配置并解析 function handle；这里还多守
    // 一条零 spill 门禁（见文件头）。三个 epilogue 变体各自持有独立的 static 门禁，互不复用
    // 属性结果：V2/V3 的寄存器增长不会让 Raw 路径失效，反之亦然。
    if constexpr (kEpilogue == GdnEpilogue::Raw) {
        static const bool launch_config_checked = [] {
            check_kernel_attributes("gdn_decode_core_raw", gdn_decode_core_kernel_attributes());
            return true;
        }();
        (void)launch_config_checked;
    } else if constexpr (kEpilogue == GdnEpilogue::GatedNorm) {
        static const bool launch_config_checked = [] {
            check_kernel_attributes("gdn_decode_core_gated_norm", gdn_decode_core_gated_norm_kernel_attributes());
            return true;
        }();
        (void)launch_config_checked;
    } else {
        static const bool launch_config_checked = [] {
            check_kernel_attributes("gdn_decode_core_quant_prep", gdn_decode_core_quant_prep_kernel_attributes());
            return true;
        }();
        (void)launch_config_checked;
    }

    auto out = at::empty({batch, num_value_heads, head_dim}, mixed_qkv.options());
    if (batch == 0) {
        return out;
    }
    const float resolved_scale = scale > 0.0 ? static_cast<float>(scale) : 1.0f / sqrtf(static_cast<float>(head_dim));
    const dim3 grid(static_cast<unsigned int>(num_value_heads), static_cast<unsigned int>(batch));
    auto stream = at::cuda::getCurrentCUDAStream();
    auto launch = [&](auto kernel) {
        kernel<<<grid, kThreads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16 *>(mixed_qkv.data_ptr<at::BFloat16>()), a, b, A_log.data_ptr<float>(),
            dt_bias.data_ptr(), recurrent_state.data_ptr<float>(), state_slots.data_ptr<int64_t>(),
            reinterpret_cast<__nv_bfloat16 *>(out.data_ptr<at::BFloat16>()), output_gate, norm_weight, head_absmax,
            static_cast<int>(num_key_heads), static_cast<int>(num_value_heads), qkv_stride, static_cast<int>(capacity),
            static_cast<int>(gate_stride), gate_token_stride, gate_head_stride, resolved_scale,
            static_cast<float>(recurrence_eps), static_cast<float>(norm_eps));
    };
    if (dt_bias.scalar_type() == at::kBFloat16) {
        launch(gdn_decode_core_kernel<true, kEpilogue>);
    } else {
        launch(gdn_decode_core_kernel<false, kEpilogue>);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// V3 两个 public 入口的公共实现：stage 1（recurrent + GatedNorm + per-head absmax）写
// BF16 normed scratch，随后同 stream 上 launch token 级 finalize kernel 产 A8 + scale。
// 全程无 host 同步、无额外 event，保持与 Raw 入口相同的 async / graph-capturable 结构。
template <typename QuantPolicy>
std::vector<at::Tensor> gdn_decode_core_quantized_packed_impl(const at::Tensor &mixed_qkv, const at::Tensor &ba,
                                                              const at::Tensor &output_gate, const at::Tensor &A_log,
                                                              const at::Tensor &dt_bias,
                                                              const at::Tensor &recurrent_state,
                                                              const at::Tensor &state_slots,
                                                              const at::Tensor &norm_weight, int64_t num_key_heads,
                                                              int64_t head_dim, double scale, double recurrence_eps,
                                                              double norm_eps, at::ScalarType q_dtype) {
    const int64_t num_value_heads = recurrent_state.dim() == 4 ? recurrent_state.size(1) : -1;
    const auto [a, b] = resolve_packed_ba(mixed_qkv, ba, num_value_heads);
    check_output_gate_and_weight(output_gate, norm_weight, mixed_qkv, num_value_heads);
    const int64_t batch = mixed_qkv.size(0);
    const at::cuda::CUDAGuard guard(mixed_qkv.device());
    auto q = at::empty({batch, num_value_heads, head_dim}, mixed_qkv.options().dtype(q_dtype));
    auto token_scale = at::empty({batch}, mixed_qkv.options().dtype(at::kFloat));
    if (batch == 0) {
        return {q, token_scale};
    }
    auto head_absmax = at::empty({batch, num_value_heads}, mixed_qkv.options().dtype(at::kFloat));
    // stage 1 的输出只作为 finalize 的输入，不对外暴露。
    at::Tensor normed = launch_gdn_decode_core<GdnEpilogue::GatedNormWithHeadAbsmax>(
        mixed_qkv, ba, a, b, 2 * num_value_heads, A_log, dt_bias, recurrent_state, state_slots, num_key_heads,
        head_dim, scale, recurrence_eps,
        reinterpret_cast<const __nv_bfloat16 *>(output_gate.data_ptr<at::BFloat16>()), output_gate.stride(0),
        output_gate.stride(1), reinterpret_cast<const __nv_bfloat16 *>(norm_weight.data_ptr<at::BFloat16>()),
        head_absmax.data_ptr<float>(), norm_eps);
    typename QuantPolicy::payload_t *q_ptr;
    if (q_dtype == at::kChar) {
        q_ptr = reinterpret_cast<typename QuantPolicy::payload_t *>(q.data_ptr<int8_t>());
    } else {
        q_ptr = reinterpret_cast<typename QuantPolicy::payload_t *>(q.data_ptr<c10::Float8_e4m3fn>());
    }
    auto stream = at::cuda::getCurrentCUDAStream();
    gdn_quant_finalize_kernel<QuantPolicy><<<static_cast<unsigned int>(batch), kThreads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(normed.data_ptr<at::BFloat16>()), head_absmax.data_ptr<float>(),
        q_ptr, token_scale.data_ptr<float>(), static_cast<int>(num_value_heads));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {q, token_scale};
}

}  // namespace

/// \brief Qwen3.5 GDN 单 token decode core：按 state_slots 原地更新 recurrent pool 并返回 per-head 输出。
/// \param mixed_qkv [B, C] BF16，packed [Q | K | V]，C = 2·H·K + HV·V；最后维连续，行步长可大于 C
///        （in_proj_qkvz 输出的前 C 列视图）。
/// \param ba [B, 2·HV] BF16 contiguous，前 HV 列是 b、后 HV 列是 a（`in_proj_ba = [in_proj_b | in_proj_a]` 的输出）。
/// \param A_log [HV] FP32 contiguous。
/// \param dt_bias [HV] BF16 或 FP32 contiguous，按参数实际 dtype；kernel 载入后升 FP32。
/// \param recurrent_state [capacity, HV, K, V] FP32 contiguous、16 字节对齐；原地改写 state_slots 指向的行。
/// \param state_slots [B] int64 contiguous，互异且落在 [0, capacity)；越界 device assert。
/// \param scale 非正表示按 head_dim^-0.5 解析。
/// \return [B, HV, V] BF16，新分配。
///
/// 当前 stream 上异步执行，无 host 同步、无 kernel 内分配，可被 CUDA graph 捕获。B=0 在解析 packed 指针
/// 偏移之前直接返回空结果、不 launch。只接受 K = V = 128、HV % H == 0；其它几何显式报错，不做 fallback。
at::Tensor gdn_decode_core_packed_cuda(const at::Tensor &mixed_qkv, const at::Tensor &ba, const at::Tensor &A_log,
                                       const at::Tensor &dt_bias, const at::Tensor &recurrent_state,
                                       const at::Tensor &state_slots, int64_t num_key_heads, int64_t head_dim,
                                       double scale, double eps) {
    const int64_t num_value_heads = recurrent_state.dim() == 4 ? recurrent_state.size(1) : -1;
    const auto [a, b] = resolve_packed_ba(mixed_qkv, ba, num_value_heads);
    return launch_gdn_decode_core<GdnEpilogue::Raw>(mixed_qkv, ba, a, b, 2 * num_value_heads, A_log, dt_bias,
                                                    recurrent_state, state_slots, num_key_heads, head_dim, scale,
                                                    eps);
}

/// \brief V2 primitive：decode core + Gated RMSNorm epilogue，返回 BF16 gated 输出。未接生产 dispatch。
/// \param mixed_qkv / ba / A_log / dt_bias / recurrent_state / state_slots / scale 同 gdn_decode_core_packed_cuda。
/// \param output_gate [B, HV, V] BF16，qkvz split 后 z 的 view：stride(2)==1、stride(1)==V，
///        stride(0) 允许大于 HV·V；不要求 contiguous。
/// \param norm_weight [V] BF16 contiguous，即 Qwen3_5RMSNormGated.weight。
/// \param recurrence_eps Q/K L2 norm 的 epsilon。
/// \param norm_eps Gated RMSNorm 的 epsilon（与 recurrence_eps 是两个独立数学含义）。
/// \return [B, HV, V] BF16，新分配；数值边界与「gdn_decode_core_packed → standalone
///         gated_rmsnorm_quant 的 norm/gate 段」一致。
///
/// 当前 stream 上异步执行，可被 CUDA graph 捕获。该路径尚未完成 oracle / tolerance 验证，
/// 生产路径仍使用 gdn_decode_core_packed_cuda。
at::Tensor gdn_decode_core_gated_norm_packed_cuda(const at::Tensor &mixed_qkv, const at::Tensor &ba,
                                                  const at::Tensor &output_gate, const at::Tensor &A_log,
                                                  const at::Tensor &dt_bias, const at::Tensor &recurrent_state,
                                                  const at::Tensor &state_slots, const at::Tensor &norm_weight,
                                                  int64_t num_key_heads, int64_t head_dim, double scale,
                                                  double recurrence_eps, double norm_eps) {
    const int64_t num_value_heads = recurrent_state.dim() == 4 ? recurrent_state.size(1) : -1;
    const auto [a, b] = resolve_packed_ba(mixed_qkv, ba, num_value_heads);
    check_output_gate_and_weight(output_gate, norm_weight, mixed_qkv, num_value_heads);
    return launch_gdn_decode_core<GdnEpilogue::GatedNorm>(
        mixed_qkv, ba, a, b, 2 * num_value_heads, A_log, dt_bias, recurrent_state, state_slots, num_key_heads,
        head_dim, scale, recurrence_eps,
        mixed_qkv.size(0) == 0
            ? nullptr
            : reinterpret_cast<const __nv_bfloat16 *>(output_gate.data_ptr<at::BFloat16>()),
        output_gate.stride(0), output_gate.stride(1),
        mixed_qkv.size(0) == 0 ? nullptr
                               : reinterpret_cast<const __nv_bfloat16 *>(norm_weight.data_ptr<at::BFloat16>()),
        nullptr, norm_eps);
}

/// \brief V3 primitive（INT8）：decode core + Gated RMSNorm + per-token 对称 INT8 量化。
/// \return {q, scale}：q 为 [B, HV, V] int8，scale 为 [B] FP32 per-token scale；
///         q.flatten(1) 直接符合 LinearBase.forward_quantized 的 ABI。
///
/// 内部两段 launch：stage 1（recurrent + GatedNorm + per-head absmax，1 CTA = (seq, head)）
/// 与 finalize（token absmax + 量化，1 CTA = token），同一 stream、无 host 同步、可被
/// CUDA graph 捕获。量化尾段口径与 standalone gated_rmsnorm_quantized 一致。
/// 该路径尚未完成 oracle / tolerance 验证，未接生产 dispatch。
std::vector<at::Tensor> gdn_decode_core_quantized_packed_cuda(const at::Tensor &mixed_qkv, const at::Tensor &ba,
                                                              const at::Tensor &output_gate, const at::Tensor &A_log,
                                                              const at::Tensor &dt_bias,
                                                              const at::Tensor &recurrent_state,
                                                              const at::Tensor &state_slots,
                                                              const at::Tensor &norm_weight, int64_t num_key_heads,
                                                              int64_t head_dim, double scale, double recurrence_eps,
                                                              double norm_eps) {
    return gdn_decode_core_quantized_packed_impl<detail::Int8Policy>(
        mixed_qkv, ba, output_gate, A_log, dt_bias, recurrent_state, state_slots, norm_weight, num_key_heads,
        head_dim, scale, recurrence_eps, norm_eps, at::kChar);
}

/// \brief V3 primitive（FP8 E4M3）：与 INT8 版共用 stage 1 与 finalize 结构，只有量化尾段不同。
/// \return {q, scale}：q 为 [B, HV, V] float8_e4m3fn，scale 为 [B] FP32。
///
/// 该路径尚未完成 oracle / tolerance 验证，未接生产 dispatch。
std::vector<at::Tensor> gdn_decode_core_quantized_fp8_packed_cuda(const at::Tensor &mixed_qkv, const at::Tensor &ba,
                                                                  const at::Tensor &output_gate,
                                                                  const at::Tensor &A_log, const at::Tensor &dt_bias,
                                                                  const at::Tensor &recurrent_state,
                                                                  const at::Tensor &state_slots,
                                                                  const at::Tensor &norm_weight,
                                                                  int64_t num_key_heads, int64_t head_dim,
                                                                  double scale, double recurrence_eps,
                                                                  double norm_eps) {
    return gdn_decode_core_quantized_packed_impl<detail::Fp8Policy>(
        mixed_qkv, ba, output_gate, A_log, dt_bias, recurrent_state, state_slots, norm_weight, num_key_heads,
        head_dim, scale, recurrence_eps, norm_eps, at::kFloat8_e4m3fn);
}

}  // namespace nano_gdn
