// Qwen3.5 GDN decode core：按 state_slots 直接原地读写 persistent recurrent pool 的单 token recurrence。
//
// 替代「pool gather -> FLA fused_recurrent -> pool scatter」：T0b 实测 B<=8 时 batch-local state 驻留 L2，
// 可删除量只有 18–43 us/层；B>=16 起三段各 100–300 us（spec §10）。本 kernel 让 state 只从 pool 读一次、
// 写一次，并把 packed Q/K/V 寻址、grouped-head 映射、Q/K L2 norm、g/beta 收进同一个 CTA。
//
// 数学（每个 (b, hv)，h = hv / (HV/H)，spec §3.2）：
//   q̂ = q / sqrt(Σq² + eps) · scale        k̂ = k / sqrt(Σk² + eps)
//   g  = -exp(A_log[hv]) · softplus(a + dt_bias)      softplus 阈值 20，与 PyTorch 一致
//   β  = float(BF16(sigmoid(b)))                      生产路径在 BF16 上算 sigmoid，这次舍入必须复现
//   S <- e^g S ;  δ = β (v − k̂ᵀ S) ;  S <- S + k̂ δᵀ ;  o = q̂ᵀ S
//
// 线程映射：grid = (HV, B)，block = 256 = 8 warps。warp w 持有 K 行 {w, w+8, ..., w+120}（16 行），
// lane l 持有 V 列 [4l, 4l+4)：每线程 16 个 float4 = 64 个 FP32 state 寄存器，整个 [128,128] state
// 驻寄存器。一个 warp 读整行 512 B（float4、coalesced），写回同样。两次跨 warp 归约（pred 与 o）经
// 4 KB smem。不用 cp.async 分块流水——那是 vLLM 为 MTP 复用 state 才需要的。
//
// V0 只写 __launch_bounds__(256)、不写 minBlocks：任何 spill 都把「读一次写一次」变回寄存器与 local
// memory 的多次往返；零 spill 是硬门禁（spec §4.1），由首次调用时的 cudaFuncGetAttributes 检查
// localSizeBytes == 0 落实——functional test 看不出 spill 带来的性能退化，只能在这里守。
// `gdn_decode_core_kernel_attributes` 把同一组属性暴露给 Python，benchmark / 测试据此记录寄存器数。
//
// 与 FLA 的已知非 bit-exact 来源：K 向归约顺序（warp 交错行 + 跨 warp 求和 vs tl.sum）、sqrt 后除 vs
// rsqrt 乘、exp 实现。只影响 §3.3 的冻结容差，不改语义。
//
// gate 以 packed ba [B, 2·HV] 传入，b 在前、a 在后（b 指针 = base，a 指针 = base + HV，行步长 2·HV）；
// kernel 通过 gate_stride 参数寻址，与曾经的独立 a / b 布局（行步长 HV）共用同一实现。
//
// 只接受 K = V = 128、BF16 activation、FP32 state；其它几何显式报错，不做 fallback。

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

// 单 token GDN recurrence，1 CTA = (sequence, value_head)，state 全程驻寄存器（映射见文件头）。
// dt_bias 按参数实际 dtype 模板化载入后升 FP32，避免在 Python 侧物化一份 FP32 副本。
template <bool kDtBiasIsBF16>
__global__ void __launch_bounds__(kThreads) gdn_decode_core_kernel(
    const __nv_bfloat16 *__restrict__ mixed_qkv,  // [B, C]:(qkv_stride, 1)，packed [Q | K | V]
    const __nv_bfloat16 *__restrict__ a,          // [B, HV]:(gate_stride, 1)
    const __nv_bfloat16 *__restrict__ b,          // [B, HV]:(gate_stride, 1)
    const float *__restrict__ A_log,              // [HV]
    const void *__restrict__ dt_bias,             // [HV]，BF16 或 FP32
    float *__restrict__ pool,                     // [capacity, HV, K, V]，原地
    const int64_t *__restrict__ state_slots,      // [B]
    __nv_bfloat16 *__restrict__ out,              // [B, HV, V]
    int num_key_heads, int num_value_heads, int64_t qkv_stride, int capacity, int gate_stride, float scale,
    float eps) {
    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_v[kHeadDim];
    __shared__ __align__(16) float s_delta[kHeadDim];
    __shared__ __align__(16) float s_red[kWarps][kHeadDim];  // 跨 warp 归约，pred 与 o 复用
    __shared__ float s_sq[2][kWarps];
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

    // 阶段 1: prologue——q/k/v 进 smem，q/k 做 L2 norm，thread 0 算 decay 与 beta。
    const __nv_bfloat16 *token = mixed_qkv + sequence * qkv_stride;
    float q = 0.0f;
    float k = 0.0f;
    if (tid < kHeadDim) {
        q = __bfloat162float(token[h * kHeadDim + tid]);
        k = __bfloat162float(token[num_key_heads * kHeadDim + h * kHeadDim + tid]);
        s_v[tid] = __bfloat162float(token[2 * num_key_heads * kHeadDim + hv * kHeadDim + tid]);
        const float qq = warp_sum(q * q);
        const float kk = warp_sum(k * k);
        if (lane == 0) {
            s_sq[0][warp] = qq;
            s_sq[1][warp] = kk;
        }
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
    __syncthreads();  // s_sq / s_v / s_decay / s_beta 对全 CTA 可见
    if (tid < kHeadDim) {
        // 固定顺序求和 4 个 warp 的部分和，保证同一输入逐次运行结果一致。
        const float sum_q = (s_sq[0][0] + s_sq[0][1]) + (s_sq[0][2] + s_sq[0][3]);
        const float sum_k = (s_sq[1][0] + s_sq[1][1]) + (s_sq[1][2] + s_sq[1][3]);
        s_q[tid] = q / sqrtf(sum_q + eps) * scale;
        s_k[tid] = k / sqrtf(sum_k + eps);
    }
    __syncthreads();  // s_q / s_k 就绪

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
    __syncthreads();  // 8 个 warp 的 o 部分和全部落到 s_red
    if (tid < kHeadDim) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            total += s_red[w][tid];
        }
        out[(sequence * num_value_heads + hv) * kHeadDim + tid] = __float2bfloat16(total);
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

void check_kernel_attributes(const std::map<std::string, int64_t> &attributes) {
    TORCH_CHECK(attributes.at("max_threads_per_block") >= kThreads, "gdn_decode_core 的 CTA 需要 ", kThreads,
                " 线程，但本设备上该 kernel 只允许 ", attributes.at("max_threads_per_block"));
    // 零 spill 门禁：localSizeBytes 覆盖 ptxas 的 spill store/load 与任何 local 数组。state 一旦落到
    // local memory，「读一次写一次」的设计前提就没了，性能会静默退化，必须在这里显式失败。
    TORCH_CHECK(attributes.at("local_size_bytes") == 0, "gdn_decode_core kernel 使用了 ",
                attributes.at("local_size_bytes"), " 字节 local memory（寄存器 spill 或 local 数组）；",
                "零 spill 是该 kernel 的性能不变式，请检查 ptxas -v 与寄存器预算（当前 numRegs=",
                attributes.at("num_regs"), "）");
}

}  // namespace

/// \brief 读取 decode core kernel 的资源属性（两个 dt_bias dtype 实例取更差一侧）。
/// \return threads_per_block / num_regs / local_size_bytes / shared_size_bytes / max_threads_per_block。
///
/// 供 benchmark 与测试记录寄存器预算并断言零 spill；生产 launch 首次调用时用同一组属性做门禁。
std::map<std::string, int64_t> gdn_decode_core_kernel_attributes() {
    cudaFuncAttributes with_bias{};
    cudaFuncAttributes without_bias{};
    C10_CUDA_CHECK(cudaFuncGetAttributes(&with_bias, gdn_decode_core_kernel<true>));
    C10_CUDA_CHECK(cudaFuncGetAttributes(&without_bias, gdn_decode_core_kernel<false>));
    const cudaFuncAttributes worst = worst_of(with_bias, without_bias);
    return {
        {"threads_per_block", kThreads},
        {"num_regs", worst.numRegs},
        {"local_size_bytes", static_cast<int64_t>(worst.localSizeBytes)},
        {"shared_size_bytes", static_cast<int64_t>(worst.sharedSizeBytes)},
        {"max_threads_per_block", worst.maxThreadsPerBlock},
    };
}

namespace {

// 校验与 launch：a / b 指针已按 packed 布局解析，gate_stride 为它们的行步长（元素）。
at::Tensor launch_gdn_decode_core(const at::Tensor &mixed_qkv, const at::Tensor &gate_owner,
                                  const __nv_bfloat16 *a, const __nv_bfloat16 *b, int64_t gate_stride,
                                  const at::Tensor &A_log, const at::Tensor &dt_bias,
                                  const at::Tensor &recurrent_state, const at::Tensor &state_slots,
                                  int64_t num_key_heads, int64_t head_dim, double scale, double eps) {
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
                "gdn_decode_core requires mixed_qkv.stride(0) >= C, got stride ", mixed_qkv.stride(0), " for C=",
                mixed_qkv.size(1));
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
    TORCH_CHECK(state_slots.size(0) == batch, "state_slots must hold one slot per sequence, got ",
                state_slots.size(0), " for batch ", batch);
    TORCH_CHECK(capacity <= std::numeric_limits<int>::max(), "capacity exceeds the CUDA kernel index range");
    TORCH_CHECK(gate_stride <= std::numeric_limits<int>::max(), "gate stride exceeds the CUDA kernel index range");
    // state 按 float4 读写；contiguous 不蕴含 16 字节对齐（任意 storage offset 的 view 也 contiguous）。
    TORCH_CHECK((reinterpret_cast<uintptr_t>(recurrent_state.data_ptr()) & 0xF) == 0,
                "recurrent_state must be 16-byte aligned for float4 access");

    const at::cuda::CUDAGuard guard(mixed_qkv.device());
    // 与 causal_conv_update_qkv 同一理由：首次调用核对 launch 配置并解析 function handle；这里还多守
    // 一条零 spill 门禁（见文件头）。
    static const bool launch_config_checked = [] {
        check_kernel_attributes(gdn_decode_core_kernel_attributes());
        return true;
    }();
    (void)launch_config_checked;

    auto out = at::empty({batch, num_value_heads, head_dim}, mixed_qkv.options());
    if (batch == 0) {
        return out;
    }
    const float resolved_scale =
        scale > 0.0 ? static_cast<float>(scale) : 1.0f / sqrtf(static_cast<float>(head_dim));
    const dim3 grid(static_cast<unsigned int>(num_value_heads), static_cast<unsigned int>(batch));
    auto stream = at::cuda::getCurrentCUDAStream();
    auto launch = [&](auto kernel) {
        kernel<<<grid, kThreads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16 *>(mixed_qkv.data_ptr<at::BFloat16>()), a, b, A_log.data_ptr<float>(),
            dt_bias.data_ptr(), recurrent_state.data_ptr<float>(), state_slots.data_ptr<int64_t>(),
            reinterpret_cast<__nv_bfloat16 *>(out.data_ptr<at::BFloat16>()), static_cast<int>(num_key_heads),
            static_cast<int>(num_value_heads), qkv_stride, static_cast<int>(capacity), static_cast<int>(gate_stride),
            resolved_scale, static_cast<float>(eps));
    };
    if (dt_bias.scalar_type() == at::kBFloat16) {
        launch(gdn_decode_core_kernel<true>);
    } else {
        launch(gdn_decode_core_kernel<false>);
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
    TORCH_CHECK(ba.is_cuda() && ba.device() == mixed_qkv.device(),
                "gdn_decode_core requires all tensors on the same CUDA device");
    TORCH_CHECK(ba.is_contiguous(), "gdn_decode_core requires contiguous inputs");
    TORCH_CHECK(ba.scalar_type() == at::kBFloat16, "gdn_decode_core_packed only supports bfloat16 ba, got ",
                ba.scalar_type());
    TORCH_CHECK(ba.dim() == 2, "gdn_decode_core_packed: ba must be [B, 2*HV]");
    const int64_t num_value_heads = recurrent_state.dim() == 4 ? recurrent_state.size(1) : -1;
    TORCH_CHECK(ba.size(0) == mixed_qkv.size(0) && ba.size(1) == 2 * num_value_heads,
                "ba must be [B, 2*HV] with HV=", num_value_heads, ", got ", ba.sizes());
    if (mixed_qkv.size(0) == 0) {
        return launch_gdn_decode_core(mixed_qkv, ba, nullptr, nullptr, 2 * num_value_heads, A_log, dt_bias,
                                      recurrent_state, state_slots, num_key_heads, head_dim, scale, eps);
    }
    const auto *base = reinterpret_cast<const __nv_bfloat16 *>(ba.data_ptr<at::BFloat16>());
    return launch_gdn_decode_core(mixed_qkv, ba, base + num_value_heads, base, 2 * num_value_heads, A_log, dt_bias,
                                  recurrent_state, state_slots, num_key_heads, head_dim, scale, eps);
}

}  // namespace nano_gdn
