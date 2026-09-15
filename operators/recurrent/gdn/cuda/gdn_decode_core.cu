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
// kernel 按 GdnEpilogue 模板化出两个变体，共用同一份 recurrence、layout 与同步不变式：
//   Raw       = recurrent core 的独立基线，直接写 BF16 readout；
//   GatedNorm = 生产 epilogue，复现 standalone Gated RMSNorm/SiLU-gate 的 BF16 数值边界。
// 两个变体各自有独立的零 spill 资源门禁。per-token 量化需要跨 value head 归约，保持为下游
// standalone producer，不把第二阶段伪装成 recurrent core 的一部分。
//
// state 存储按 kInt8State 模板化：FP32 池原样读写；INT8 池（与 GDN 检查点同一格式：int8 负载 +
// 每（头，v）列沿 K 一个 FP32 缩放因子）在 pass 1 反量化、pass 2 更新后按列 absmax 重新量化写回。
// 量化沿用 KVInt8Policy（__fdiv_rn、round-half-up、非有限列收敛为 0 负载 / 1.0 缩放因子），与检查点
// 量化 kernel 对同一 FP32 输入逐位一致；列 absmax 是 max 归约，与归约次序无关。
//
// 另有 kPerPosition 变体供投机验证：同一 CTA 在寄存器里连续推进一条序列的 T_b 个 token
// （行区间 [cu[b], cu[b+1])，各序列 T_b 可不同），从 state_slots[b] 读初始状态，第 t 个 token
// 之后的状态写进 out_slots[b, t]。逐 token 数学与单 token kernel 完全相同，所以
// 「T 次单 token 调用」与「一次 T token 调用」逐位一致（测试以此为 oracle）。
// kPerPosition 与 kInt8State 可叠加：每个位置各自量化并把负载与缩放因子写进 out_slots[b, t]，
// 下一个 token 的寄存器起点取「量化后再反量化」的值（而不是 FP32 原值），与单 token 调用读回
// 已写回 state 的数值一致，逐位一致性因此对 INT8 同样成立。

#include "../../../common/cuda/block_reduce.cuh"
#include "../../../kv/cuda/kv_quant_policy.cuh"

#include <cuda_bf16.h>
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

namespace nano_gdn {

namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kHeadDim = 128;
constexpr int kRowsPerWarp = kHeadDim / kWarps;  // 16
constexpr int kColsPerLane = 4;
constexpr float kSoftplusThreshold = 20.0f;
constexpr int kGateThread = 32;  // warp1 lane0

static_assert(kHeadDim == 32 * kColsPerLane, "一个 warp 的 32 个 lane 各持 4 列，正好覆盖 V=128");
static_assert(kHeadDim % kWarps == 0, "K 行必须能均分到 8 个 warp");
static_assert(kGateThread / 32 != 0 && kGateThread < kThreads, "gate 线程必须落在 warp0 之外");
// epilogue 变体只改变收尾，recurrence / state layout / CTA 映射完全一致。
enum class GdnEpilogue {
    Raw,
    GatedNorm,
};

template <bool kDtBiasIsBF16>
__device__ __forceinline__ float load_dt_bias(const void *dt_bias, int hv) {
    if constexpr (kDtBiasIsBF16) {
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16 *>(dt_bias)[hv]);
    } else {
        return reinterpret_cast<const float *>(dt_bias)[hv];
    }
}

// 满 warp XOR 归约，结果广播给全部 lane；与 standalone gated_rmsnorm_quant 共用同一 helper。
__device__ __forceinline__ float warp_sum(float value) {
    return nano_reduce::warp_reduce(value, nano_reduce::SumOp{});
}

// 单 token GDN recurrence，1 CTA = (sequence, value_head)，state 全程驻寄存器（映射见文件头）。
// dt_bias 按参数实际 dtype 模板化载入后升 FP32，避免在 Python 侧物化一份 FP32 副本。
// kEpilogue 只改变收尾：Raw 写 BF16 readout；GatedNorm 由 warp0 复现模型
// RMSNorm/SiLU-gate 的数值边界。Raw 路径经 if constexpr 编译期裁掉全部 epilogue 代码，
// 不引入 runtime branch。
template <bool kDtBiasIsBF16, GdnEpilogue kEpilogue, bool kInt8State, bool kPerPosition = false>
__global__ void __launch_bounds__(kThreads)
    gdn_decode_core_kernel(const __nv_bfloat16 *__restrict__ mixed_qkv,  // [B*T, C]:(qkv_stride, 1)，packed [Q | K | V]
                           const __nv_bfloat16 *__restrict__ a,          // [B*T, HV]:(gate_stride, 1)
                           const __nv_bfloat16 *__restrict__ b,          // [B*T, HV]:(gate_stride, 1)
                           const float *__restrict__ A_log,              // [HV]
                           const void *__restrict__ dt_bias,             // [HV]，BF16 或 FP32
                           void *__restrict__ pool,  // [capacity, HV, K, V]，FP32 或 int8 负载，原地
                           float *__restrict__ pool_scale,  // [capacity, HV, V]，仅 INT8；FP32 为 nullptr
                           const int64_t *__restrict__ state_slots,      // [B]，初始状态
                           const int64_t *__restrict__ out_slots,        // [B, T_max]，kPerPosition 时逐位置写回
                           const int64_t *__restrict__ verify_cu,        // [B+1]，kPerPosition 时各序列的行区间
                           int max_tokens,                               // T_max，out_slots 的行宽
                           __nv_bfloat16 *__restrict__ out,              // [B*T, HV, V]
                           const __nv_bfloat16 *__restrict__ output_gate,   // [B, HV, V]，Raw 为 nullptr
                           const __nv_bfloat16 *__restrict__ norm_weight,   // [V]，Raw 为 nullptr
                           int num_key_heads, int num_value_heads, int64_t qkv_stride, int capacity, int gate_stride,
                           int64_t gate_token_stride, int64_t gate_head_stride, float scale, float recurrence_eps,
                           float norm_eps, float state_qmax, float state_scale_min) {
    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_v[kHeadDim];
    __shared__ __align__(16) float s_delta[kHeadDim];
    __shared__ __align__(16) float s_red[kWarps][kHeadDim];  // 跨 warp 归约，pred 与 o 复用
    __shared__ float s_decay;
    __shared__ float s_beta;
    // INT8 state 专用：各 warp 的列 absmax 部分值、归约后的列缩放因子与 invalid 标记。
    __shared__ __align__(16) float s_amax[kInt8State ? kWarps : 1][kHeadDim];
    __shared__ __align__(16) float s_state_scale[kInt8State ? kHeadDim : 1];
    __shared__ bool s_state_invalid[kInt8State ? kHeadDim : 1];

    const int hv = blockIdx.x;
    const int64_t sequence = blockIdx.y;
    const int h = hv / (num_value_heads / num_key_heads);
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid % 32;

    const int64_t slot = state_slots[sequence];
    // 非法 slot 必须显式失败：当成 padding 会静默改写别的请求的 state。-UNDEBUG 保证断言不被删。
    assert(slot >= 0 && slot < capacity && "GDN state slot 越界");
    const int64_t row_begin = kPerPosition ? verify_cu[sequence] : sequence;
    const int num_tokens = kPerPosition ? static_cast<int>(verify_cu[sequence + 1] - row_begin) : 1;
    assert(num_tokens >= 1 && num_tokens <= (kPerPosition ? max_tokens : 1) && "投机验证行数越界");
    const int64_t source_offset = (slot * num_value_heads + hv) * static_cast<int64_t>(kHeadDim * kHeadDim);
    const int64_t source_scale_offset = (slot * num_value_heads + hv) * kHeadDim;
    const float *const source = static_cast<const float *>(pool) + source_offset;
    const int8_t *const source_q = static_cast<const int8_t *>(pool) + source_offset;
    const float *const source_scale = kInt8State ? pool_scale + source_scale_offset : nullptr;
    float4 s[kRowsPerWarp];
    // INT8：首个 token 取初始槽的缩放因子，之后沿用上一 token 量化时写出的缩放因子。
    float4 column_scale = make_float4(1.0f, 1.0f, 1.0f, 1.0f);

    for (int t = 0; t < num_tokens; ++t) {
    const int64_t row_index = row_begin + t;
    // 写回位置：单 token 原地写初始槽；逐位置变体写 out_slots[b, t]（可与初始槽相同，同一 CTA 先读后写）。
    int64_t state_offset = source_offset;
    int64_t state_scale_offset = source_scale_offset;
    if constexpr (kPerPosition) {
        const int64_t out_slot = out_slots[sequence * max_tokens + t];
        assert(out_slot >= 0 && out_slot < capacity && "GDN 投机状态槽越界");
        state_offset = (out_slot * num_value_heads + hv) * static_cast<int64_t>(kHeadDim * kHeadDim);
        state_scale_offset = (out_slot * num_value_heads + hv) * kHeadDim;
    }
    float *const state = static_cast<float *>(pool) + state_offset;
    int8_t *const state_q = static_cast<int8_t *>(pool) + state_offset;
    float *const state_scale = kInt8State ? pool_scale + state_scale_offset : nullptr;

    // 阶段 1: prologue——warp0 独占 Q/K 全部 128 维做 L2 norm，其余 warp 并行写 s_v，
    // warp1 的 lane 0 算 decay 与 beta。4 个 32 维 chunk 的部分和按 (sum0+sum1)+(sum2+sum3)
    // 分组，固定归约次序；单 warp 持有 Q/K 使 norm 不需要 CTA barrier。
    const __nv_bfloat16 *token = mixed_qkv + row_index * qkv_stride;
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
    // gate 不依赖 Q/K norm：放在 warp1 而不是 thread 0，避免排在 warp0 的 Q/K 归约之后串行执行。
    if (tid == kGateThread) {
        const int64_t gate_index = row_index * static_cast<int64_t>(gate_stride) + hv;
        const float x = __bfloat162float(a[gate_index]) + load_dt_bias<kDtBiasIsBF16>(dt_bias, hv);
        const float softplus = x > kSoftplusThreshold ? x : log1pf(expf(x));
        s_decay = expf(-expf(A_log[hv]) * softplus);
        // sigmoid 先舍到 BF16 再升回 FP32：复现生产路径 `in_proj_b(...).sigmoid()` 的 BF16 输出。
        const float sigmoid = 1.0f / (1.0f + expf(-__bfloat162float(b[gate_index])));
        s_beta = __bfloat162float(__float2bfloat16(sigmoid));
    }
    __syncthreads();  // s_q / s_k / s_v / s_decay / s_beta 对全 CTA 可见

    // 阶段 2: pass 1——state 进寄存器（INT8 先按列缩放因子反量化）并衰减，同时算 pred = k̂ᵀ S 的本 warp 部分和。
    // 第 0 个 token 从初始槽读；之后的 token 直接沿用寄存器里上一 token 的结果。
    if constexpr (kInt8State) {
        if (t == 0) {
            column_scale = *reinterpret_cast<const float4 *>(source_scale + lane * kColsPerLane);
        }
    }
    const float decay = s_decay;
    float4 pred = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int i = 0; i < kRowsPerWarp; ++i) {
        const int row = warp + kWarps * i;
        float4 value;
        if (kPerPosition && t > 0) {
            value = s[i];  // INT8 下已是上一 token 量化后再反量化的值
        } else if constexpr (kInt8State) {
            // 与 checkpoint_dequantize_state 同口径：float(q) * scale，衰减另乘，不合并。
            const char4 raw = *reinterpret_cast<const char4 *>(source_q + row * kHeadDim + lane * kColsPerLane);
            value = make_float4(static_cast<float>(raw.x) * column_scale.x, static_cast<float>(raw.y) * column_scale.y,
                                static_cast<float>(raw.z) * column_scale.z, static_cast<float>(raw.w) * column_scale.w);
        } else {
            value = *reinterpret_cast<const float4 *>(source + row * kHeadDim + lane * kColsPerLane);
        }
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

    // 阶段 3: pass 2——rank-1 更新、写回 pool（INT8 暂留寄存器并累积列 absmax）、并算 o = q̂ᵀ S 的本 warp 部分和。
    const float4 delta = *reinterpret_cast<const float4 *>(&s_delta[lane * kColsPerLane]);
    float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 amax = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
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
        s[i] = value;
        if constexpr (kInt8State) {
            amax.x = nano_kv_cache::absmax_with_nonfinite(amax.x, value.x);
            amax.y = nano_kv_cache::absmax_with_nonfinite(amax.y, value.y);
            amax.z = nano_kv_cache::absmax_with_nonfinite(amax.z, value.z);
            amax.w = nano_kv_cache::absmax_with_nonfinite(amax.w, value.w);
        } else {
            *reinterpret_cast<float4 *>(state + row * kHeadDim + lane * kColsPerLane) = value;
        }
        o.x = fmaf(qr, value.x, o.x);
        o.y = fmaf(qr, value.y, o.y);
        o.z = fmaf(qr, value.z, o.z);
        o.w = fmaf(qr, value.w, o.w);
    }
    *reinterpret_cast<float4 *>(&s_red[warp][lane * kColsPerLane]) = o;
    if constexpr (kInt8State) {
        *reinterpret_cast<float4 *>(&s_amax[warp][lane * kColsPerLane]) = amax;
    }
    // 这个 barrier 同时保证：所有 warp 已完成 pass 2 开头对 s_delta 的读取，
    // epilogue 在此之后才能复用 s_delta；INT8 下 8 个 warp 的列 absmax 部分值也已落到 s_amax。
    __syncthreads();  // 8 个 warp 的 o 部分和全部落到 s_red

    if constexpr (kInt8State) {
        // 阶段 3b: 列 absmax 跨 warp 归约 → 列缩放因子；全部线程在 pass 1 开头已读完旧缩放因子，
        // 此处覆写安全。随后按新缩放因子把寄存器里的 state 量化写回，放在 epilogue 之前，使
        // state 寄存器不必活到 epilogue。
        if (tid < kHeadDim) {
            float column_amax = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                column_amax = fmaxf(column_amax, s_amax[w][tid]);
            }
            const bool invalid = !isfinite(column_amax);
            const float new_scale =
                nano_kv_cache::KVInt8Policy::scale(column_amax, state_qmax, state_scale_min, invalid);
            s_state_scale[tid] = new_scale;
            s_state_invalid[tid] = invalid;
            state_scale[tid] = new_scale;
        }
        __syncthreads();  // 列缩放因子与 invalid 标记对全 CTA 可见
        const float4 sc = *reinterpret_cast<const float4 *>(&s_state_scale[lane * kColsPerLane]);
        const bool inv_x = s_state_invalid[lane * kColsPerLane + 0];
        const bool inv_y = s_state_invalid[lane * kColsPerLane + 1];
        const bool inv_z = s_state_invalid[lane * kColsPerLane + 2];
        const bool inv_w = s_state_invalid[lane * kColsPerLane + 3];
#pragma unroll
        for (int i = 0; i < kRowsPerWarp; ++i) {
            const int row = warp + kWarps * i;
            using Policy = nano_kv_cache::KVInt8Policy;
            char4 packed;
            packed.x = Policy::quantize(s[i].x, sc.x, -state_qmax, state_qmax, inv_x);
            packed.y = Policy::quantize(s[i].y, sc.y, -state_qmax, state_qmax, inv_y);
            packed.z = Policy::quantize(s[i].z, sc.z, -state_qmax, state_qmax, inv_z);
            packed.w = Policy::quantize(s[i].w, sc.w, -state_qmax, state_qmax, inv_w);
            *reinterpret_cast<char4 *>(state_q + row * kHeadDim + lane * kColsPerLane) = packed;
            if constexpr (kPerPosition) {
                // 下一个 token 必须读到与单 token 调用相同的值：float(q) * scale，而不是量化前的 FP32。
                s[i] = make_float4(static_cast<float>(packed.x) * sc.x, static_cast<float>(packed.y) * sc.y,
                                   static_cast<float>(packed.z) * sc.z, static_cast<float>(packed.w) * sc.w);
            }
        }
        if constexpr (kPerPosition) {
            column_scale = sc;
        }
    }

    if constexpr (kEpilogue == GdnEpilogue::Raw) {
        if (tid < kHeadDim) {
            float total = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                total += s_red[w][tid];
            }
            out[(row_index * num_value_heads + hv) * kHeadDim + tid] = __float2bfloat16(total);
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
            const __nv_bfloat16 *gate_head = output_gate + row_index * gate_token_stride + hv * gate_head_stride;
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
                out[(row_index * num_value_heads + hv) * kHeadDim + dim] = output;
            }
        }
    }
    if constexpr (kPerPosition) {
        // 下一个 token 的 prologue 会重写 s_q/s_k/s_v/s_red；epilogue 的读取必须先全部完成。
        __syncthreads();
    }
    }  // for t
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
// 不让 GatedNorm 的寄存器增长污染 Raw 的门禁。
template <GdnEpilogue kEpilogue, bool kInt8State = false, bool kPerPosition = false>
std::map<std::string, int64_t> decode_core_attributes() {
    cudaFuncAttributes with_bias{};
    cudaFuncAttributes without_bias{};
    C10_CUDA_CHECK(cudaFuncGetAttributes(&with_bias, gdn_decode_core_kernel<true, kEpilogue, kInt8State, kPerPosition>));
    C10_CUDA_CHECK(
        cudaFuncGetAttributes(&without_bias, gdn_decode_core_kernel<false, kEpilogue, kInt8State, kPerPosition>));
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
/// 只覆盖 GdnEpilogue::Raw；GatedNorm 有独立的 attributes 入口。供 benchmark 与测试记录
/// 寄存器预算并断言零 spill；生产 launch 首次调用时
/// 用同一组属性做门禁。
std::map<std::string, int64_t> gdn_decode_core_kernel_attributes() {
    return decode_core_attributes<GdnEpilogue::Raw>();
}

/// \brief 读取 GatedNorm epilogue 变体的资源属性，口径同 gdn_decode_core_kernel_attributes。
std::map<std::string, int64_t> gdn_decode_core_gated_norm_kernel_attributes() {
    return decode_core_attributes<GdnEpilogue::GatedNorm>();
}

/// \brief 读取 INT8 state 的 GatedNorm 变体资源属性（生产 INT8 活动态路径），口径同上。
std::map<std::string, int64_t> gdn_decode_core_gated_norm_int8_kernel_attributes() {
    return decode_core_attributes<GdnEpilogue::GatedNorm, true>();
}

/// \brief 读取投机验证用的逐位置 GatedNorm 变体（FP32 state）的资源属性，口径同上。
std::map<std::string, int64_t> gdn_decode_core_gated_norm_multi_kernel_attributes() {
    return decode_core_attributes<GdnEpilogue::GatedNorm, false, true>();
}

/// \brief 读取投机验证用的逐位置 GatedNorm 变体（INT8 state）的资源属性，口径同上。
std::map<std::string, int64_t> gdn_decode_core_gated_norm_multi_int8_kernel_attributes() {
    return decode_core_attributes<GdnEpilogue::GatedNorm, true, true>();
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
// output_gate / norm_weight 仅在 GatedNorm 下非空；Raw 调用传空并在编译期裁掉相关路径。
template <GdnEpilogue kEpilogue, bool kPerPosition = false>
at::Tensor launch_gdn_decode_core(const at::Tensor &mixed_qkv, const at::Tensor &gate_owner, const __nv_bfloat16 *a,
                                  const __nv_bfloat16 *b, int64_t gate_stride, const at::Tensor &A_log,
                                  const at::Tensor &dt_bias, const at::Tensor &recurrent_state,
                                  const c10::optional<at::Tensor> &state_scale, double state_qmax,
                                  double state_scale_min, const at::Tensor &state_slots, int64_t num_key_heads,
                                  int64_t head_dim, double scale, double recurrence_eps,
                                  const __nv_bfloat16 *output_gate = nullptr, int64_t gate_token_stride = 0,
                                  int64_t gate_head_stride = 0, const __nv_bfloat16 *norm_weight = nullptr,
                                  double norm_eps = 0.0, const at::Tensor *out_slots = nullptr,
                                  const at::Tensor *verify_cu = nullptr) {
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
    // state 格式由 recurrent_state 的 dtype 决定：FP32 不带缩放因子；int8 必须带 [capacity, HV, V]
    // FP32 列缩放因子（与 GDN INT8 检查点同一格式）。两者不匹配显式报错，不猜测。
    const bool int8_state = recurrent_state.scalar_type() == at::kChar;
    TORCH_CHECK(int8_state || recurrent_state.scalar_type() == at::kFloat,
                "recurrent_state must be float32 or int8, got ", recurrent_state.scalar_type());
    TORCH_CHECK(int8_state == state_scale.has_value(),
                "int8 recurrent_state requires state_scale, float32 recurrent_state must not pass it");
    TORCH_CHECK(state_slots.scalar_type() == at::kLong, "state_slots must be int64");
    TORCH_CHECK(mixed_qkv.dim() == 2 && A_log.dim() == 1 && dt_bias.dim() == 1 && recurrent_state.dim() == 4 &&
                    state_slots.dim() == 1,
                "gdn_decode_core: mixed_qkv [B,C], A_log/dt_bias [HV], recurrent_state [capacity,HV,K,V], "
                "state_slots [B]");
    TORCH_CHECK(head_dim == kHeadDim && recurrent_state.size(2) == kHeadDim && recurrent_state.size(3) == kHeadDim,
                "gdn_decode_core only supports K = V = 128, got head_dim=", head_dim,
                " state=", recurrent_state.sizes());

    const int64_t rows = mixed_qkv.size(0);
    const int64_t conv_dim = mixed_qkv.size(1);
    // kPerPosition 下各序列的行按 verify_cu 连续排布，state_slots 仍是每序列一个初始槽。
    // cu 的内容在 device 上，host 不做同步校验；行区间越界由 kernel 内 assert 拦截。
    int64_t max_tokens = 1;
    int64_t batch = rows;
    if constexpr (kPerPosition) {
        TORCH_CHECK(out_slots != nullptr && verify_cu != nullptr, "逐位置 decode core 需要 out_slots 与 verify_cu");
        TORCH_CHECK(out_slots->is_cuda() && out_slots->device() == mixed_qkv.device() && out_slots->is_contiguous() &&
                        out_slots->scalar_type() == at::kLong && out_slots->dim() == 2,
                    "out_slots must be contiguous int64 [B, T_max] on the same CUDA device");
        TORCH_CHECK(verify_cu->is_cuda() && verify_cu->device() == mixed_qkv.device() && verify_cu->is_contiguous() &&
                        verify_cu->scalar_type() == at::kLong && verify_cu->dim() == 1 &&
                        verify_cu->size(0) == out_slots->size(0) + 1,
                    "verify_cu must be contiguous int64 [B+1] matching out_slots [B, T_max]");
        batch = out_slots->size(0);
        max_tokens = out_slots->size(1);
        TORCH_CHECK(max_tokens >= 1 && rows <= batch * max_tokens && rows >= batch,
                    "mixed_qkv rows ", rows, " must lie in [B, B*T_max] for out_slots ", out_slots->sizes());
    }
    const int64_t qkv_stride = rows > 1 ? mixed_qkv.stride(0) : conv_dim;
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
    // FP32 state 按 float4、int8 负载按 char4 读写；contiguous 不蕴含对齐（任意 storage offset 的 view 也 contiguous）。
    TORCH_CHECK((reinterpret_cast<uintptr_t>(recurrent_state.data_ptr()) & (int8_state ? 0x3 : 0xF)) == 0,
                "recurrent_state must be ", int8_state ? 4 : 16, "-byte aligned for vector access");
    float *state_scale_ptr = nullptr;
    if (int8_state) {
        const at::Tensor &sc = *state_scale;
        TORCH_CHECK(sc.is_cuda() && sc.device() == mixed_qkv.device(),
                    "gdn_decode_core requires all tensors on the same CUDA device");
        TORCH_CHECK(sc.scalar_type() == at::kFloat && sc.is_contiguous() && sc.dim() == 3 &&
                        sc.size(0) == recurrent_state.size(0) && sc.size(1) == recurrent_state.size(1) &&
                        sc.size(2) == kHeadDim,
                    "state_scale must be contiguous float32 [capacity, HV, V], got ", sc.sizes(), " ",
                    sc.scalar_type());
        TORCH_CHECK((reinterpret_cast<uintptr_t>(sc.data_ptr()) & 0xF) == 0,
                    "state_scale must be 16-byte aligned for float4 access");
        state_scale_ptr = sc.data_ptr<float>();
    }

    const at::cuda::CUDAGuard guard(mixed_qkv.device());
    // 与 causal_conv_update_qkv 同一理由：首次调用核对 launch 配置并解析 function handle；这里还多守
    // 一条零 spill 门禁（见文件头）。两个 epilogue 变体各自持有独立门禁，GatedNorm 的寄存器增长
    // 不会让 Raw 路径失效，反之亦然。
    // INT8 state 与逐位置变体各有独立门禁（寄存器预算与 FP32 单 token 实例不同）。
    if constexpr (kPerPosition) {
        if (int8_state) {
            static const bool launch_config_checked = [] {
                check_kernel_attributes("gdn_decode_core_gated_norm_multi_int8",
                                        decode_core_attributes<kEpilogue, true, true>());
                return true;
            }();
            (void)launch_config_checked;
        } else {
            static const bool launch_config_checked = [] {
                check_kernel_attributes("gdn_decode_core_gated_norm_multi",
                                        decode_core_attributes<kEpilogue, false, true>());
                return true;
            }();
            (void)launch_config_checked;
        }
    } else if (int8_state) {
        static const bool launch_config_checked = [] {
            check_kernel_attributes(kEpilogue == GdnEpilogue::Raw ? "gdn_decode_core_raw_int8"
                                                                  : "gdn_decode_core_gated_norm_int8",
                                    decode_core_attributes<kEpilogue, true>());
            return true;
        }();
        (void)launch_config_checked;
    } else if constexpr (kEpilogue == GdnEpilogue::Raw) {
        static const bool launch_config_checked = [] {
            check_kernel_attributes("gdn_decode_core_raw", gdn_decode_core_kernel_attributes());
            return true;
        }();
        (void)launch_config_checked;
    } else {
        static const bool launch_config_checked = [] {
            check_kernel_attributes("gdn_decode_core_gated_norm", gdn_decode_core_gated_norm_kernel_attributes());
            return true;
        }();
        (void)launch_config_checked;
    }

    auto out = at::empty({rows, num_value_heads, head_dim}, mixed_qkv.options());
    if (batch == 0) {
        return out;
    }
    const float resolved_scale = scale > 0.0 ? static_cast<float>(scale) : 1.0f / sqrtf(static_cast<float>(head_dim));
    const dim3 grid(static_cast<unsigned int>(num_value_heads), static_cast<unsigned int>(batch));
    auto stream = at::cuda::getCurrentCUDAStream();
    auto launch = [&](auto kernel) {
        kernel<<<grid, kThreads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16 *>(mixed_qkv.data_ptr<at::BFloat16>()), a, b, A_log.data_ptr<float>(),
            dt_bias.data_ptr(), recurrent_state.data_ptr(), state_scale_ptr, state_slots.data_ptr<int64_t>(),
            kPerPosition ? out_slots->data_ptr<int64_t>() : nullptr,
            kPerPosition ? verify_cu->data_ptr<int64_t>() : nullptr, static_cast<int>(max_tokens),
            reinterpret_cast<__nv_bfloat16 *>(out.data_ptr<at::BFloat16>()), output_gate, norm_weight,
            static_cast<int>(num_key_heads), static_cast<int>(num_value_heads), qkv_stride, static_cast<int>(capacity),
            static_cast<int>(gate_stride), gate_token_stride, gate_head_stride, resolved_scale,
            static_cast<float>(recurrence_eps), static_cast<float>(norm_eps), static_cast<float>(state_qmax),
            static_cast<float>(state_scale_min));
    };
    const bool bf16_bias = dt_bias.scalar_type() == at::kBFloat16;
    if (int8_state) {
        bf16_bias ? launch(gdn_decode_core_kernel<true, kEpilogue, true, kPerPosition>)
                  : launch(gdn_decode_core_kernel<false, kEpilogue, true, kPerPosition>);
    } else {
        bf16_bias ? launch(gdn_decode_core_kernel<true, kEpilogue, false, kPerPosition>)
                  : launch(gdn_decode_core_kernel<false, kEpilogue, false, kPerPosition>);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

}  // namespace

/// \brief Qwen3.5 GDN 单 token decode core：按 state_slots 原地更新 recurrent pool 并返回 per-head 输出。
/// \param mixed_qkv [B, C] BF16，packed [Q | K | V]，C = 2·H·K + HV·V；最后维连续，行步长可大于 C
///        （in_proj_qkvz 输出的前 C 列视图）。
/// \param ba [B, 2·HV] BF16 contiguous，前 HV 列是 b、后 HV 列是 a（`in_proj_ba = [in_proj_b | in_proj_a]` 的输出）。
/// \param A_log [HV] FP32 contiguous。
/// \param dt_bias [HV] BF16 或 FP32 contiguous，按参数实际 dtype；kernel 载入后升 FP32。
/// \param recurrent_state [capacity, HV, K, V] FP32（16 字节对齐）或 int8 负载（4 字节对齐），contiguous；
///        原地改写 state_slots 指向的行。
/// \param state_scale int8 state 时必传：[capacity, HV, V] FP32 contiguous 列缩放因子，与负载同步原地改写；
///        FP32 state 时必须为空。
/// \param state_qmax / state_scale_min int8 state 的量化上界与缩放因子下限（GDN 检查点契约常量）。
/// \param state_slots [B] int64 contiguous，互异且落在 [0, capacity)；越界 device assert。
/// \param scale 非正表示按 head_dim^-0.5 解析。
/// \return [B, HV, V] BF16，新分配。
///
/// 当前 stream 上异步执行，无 host 同步、无 kernel 内分配，可被 CUDA graph 捕获。B=0 在解析 packed 指针
/// 偏移之前直接返回空结果、不 launch。只接受 K = V = 128、HV % H == 0；其它几何显式报错，不做 fallback。
at::Tensor gdn_decode_core_packed_cuda(const at::Tensor &mixed_qkv, const at::Tensor &ba, const at::Tensor &A_log,
                                       const at::Tensor &dt_bias, const at::Tensor &recurrent_state,
                                       const c10::optional<at::Tensor> &state_scale, double state_qmax,
                                       double state_scale_min, const at::Tensor &state_slots, int64_t num_key_heads,
                                       int64_t head_dim, double scale, double eps) {
    const int64_t num_value_heads = recurrent_state.dim() == 4 ? recurrent_state.size(1) : -1;
    const auto [a, b] = resolve_packed_ba(mixed_qkv, ba, num_value_heads);
    return launch_gdn_decode_core<GdnEpilogue::Raw>(mixed_qkv, ba, a, b, 2 * num_value_heads, A_log, dt_bias,
                                                    recurrent_state, state_scale, state_qmax, state_scale_min,
                                                    state_slots, num_key_heads, head_dim, scale, eps);
}

/// \brief 生产 decode core + Gated RMSNorm epilogue，返回 BF16 gated 输出。
/// \param mixed_qkv / ba / A_log / dt_bias / recurrent_state / state_scale / state_qmax / state_scale_min /
///        state_slots / scale 同 gdn_decode_core_packed_cuda。
/// \param output_gate [B, HV, V] BF16，qkvz split 后 z 的 view：stride(2)==1、stride(1)==V，
///        stride(0) 允许大于 HV·V；不要求 contiguous。
/// \param norm_weight [V] BF16 contiguous，即 Qwen3_5RMSNormGated.weight。
/// \param recurrence_eps Q/K L2 norm 的 epsilon。
/// \param norm_eps Gated RMSNorm 的 epsilon（与 recurrence_eps 是两个独立数学含义）。
/// \return [B, HV, V] BF16，新分配；数值边界与「gdn_decode_core_packed → standalone
///         gated_rmsnorm_quant 的 norm/gate 段」一致。
///
/// 当前 stream 上异步执行，可被 CUDA graph 捕获。token-wide INT8/FP8 量化由调用方在该输出上
/// 使用现有 per-token producer 完成。
at::Tensor gdn_decode_core_gated_norm_packed_cuda(const at::Tensor &mixed_qkv, const at::Tensor &ba,
                                                  const at::Tensor &output_gate, const at::Tensor &A_log,
                                                  const at::Tensor &dt_bias, const at::Tensor &recurrent_state,
                                                  const c10::optional<at::Tensor> &state_scale, double state_qmax,
                                                  double state_scale_min, const at::Tensor &state_slots,
                                                  const at::Tensor &norm_weight, int64_t num_key_heads,
                                                  int64_t head_dim, double scale, double recurrence_eps,
                                                  double norm_eps) {
    const int64_t num_value_heads = recurrent_state.dim() == 4 ? recurrent_state.size(1) : -1;
    const auto [a, b] = resolve_packed_ba(mixed_qkv, ba, num_value_heads);
    check_output_gate_and_weight(output_gate, norm_weight, mixed_qkv, num_value_heads);
    return launch_gdn_decode_core<GdnEpilogue::GatedNorm>(
        mixed_qkv, ba, a, b, 2 * num_value_heads, A_log, dt_bias, recurrent_state, state_scale, state_qmax,
        state_scale_min, state_slots, num_key_heads, head_dim, scale, recurrence_eps,
        mixed_qkv.size(0) == 0
            ? nullptr
            : reinterpret_cast<const __nv_bfloat16 *>(output_gate.data_ptr<at::BFloat16>()),
        output_gate.stride(0), output_gate.stride(1),
        mixed_qkv.size(0) == 0 ? nullptr
                               : reinterpret_cast<const __nv_bfloat16 *>(norm_weight.data_ptr<at::BFloat16>()),
        norm_eps);
}

/// \brief 投机验证用的逐位置 decode core：每条序列连续推进 T_b 个 token，逐位置写状态槽。
/// \param mixed_qkv / ba / output_gate [N, ...]，序列 b 占行 [verify_cu[b], verify_cu[b+1])；
///        其余布局契约同 gdn_decode_core_gated_norm_packed_cuda。
/// \param recurrent_state / state_scale / state_qmax / state_scale_min 同 gdn_decode_core_packed_cuda：FP32 或
///        INT8（带 [capacity, HV, V] 列缩放因子）；INT8 时每个位置各自量化并写出负载与缩放因子。
/// \param state_slots [B] int64，初始状态所在槽（上一步已提交的状态），只读。
/// \param out_slots [B, T_max] int64 contiguous，第 t 个 token 之后的状态写进 out_slots[b, t]；
///        允许与 state_slots[b] 相同（同一 CTA 先读后写），不同序列之间必须互不相交。
/// \param verify_cu [B+1] int64 device，行区间前缀和，1 <= T_b <= T_max。
/// \return [N, HV, V] BF16 gated 输出，新分配。
///
/// 当前 stream 上异步执行，无 host 同步，可被 CUDA graph 捕获。
at::Tensor gdn_decode_core_gated_norm_multi_packed_cuda(const at::Tensor &mixed_qkv, const at::Tensor &ba,
                                                        const at::Tensor &output_gate, const at::Tensor &A_log,
                                                        const at::Tensor &dt_bias, const at::Tensor &recurrent_state,
                                                        const c10::optional<at::Tensor> &state_scale,
                                                        double state_qmax, double state_scale_min,
                                                        const at::Tensor &state_slots, const at::Tensor &out_slots,
                                                        const at::Tensor &verify_cu, const at::Tensor &norm_weight,
                                                        int64_t num_key_heads, int64_t head_dim, double scale,
                                                        double recurrence_eps, double norm_eps) {
    const int64_t num_value_heads = recurrent_state.dim() == 4 ? recurrent_state.size(1) : -1;
    const auto [a, b] = resolve_packed_ba(mixed_qkv, ba, num_value_heads);
    check_output_gate_and_weight(output_gate, norm_weight, mixed_qkv, num_value_heads);
    return launch_gdn_decode_core<GdnEpilogue::GatedNorm, true>(
        mixed_qkv, ba, a, b, 2 * num_value_heads, A_log, dt_bias, recurrent_state, state_scale, state_qmax,
        state_scale_min, state_slots, num_key_heads, head_dim, scale, recurrence_eps,
        mixed_qkv.size(0) == 0
            ? nullptr
            : reinterpret_cast<const __nv_bfloat16 *>(output_gate.data_ptr<at::BFloat16>()),
        output_gate.stride(0), output_gate.stride(1),
        mixed_qkv.size(0) == 0 ? nullptr
                               : reinterpret_cast<const __nv_bfloat16 *>(norm_weight.data_ptr<at::BFloat16>()),
        norm_eps, &out_slots, &verify_cu);
}

}  // namespace nano_gdn
