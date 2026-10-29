// Qwen3.5 GDN BF16 causal conv + SiLU：单 token decode、逐位置 verify 和 packed prefill。

#include "decode_support.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>
#include <torch/types.h>

#include <cassert>
#include <cstdint>
#include <functional>
#include <limits>
#include <vector>

namespace nano_gdn {

namespace {

// 每 CTA 128 线程；decode 沿 channel 切分以覆盖小 batch。
constexpr int kThreads = 128;
using conv_update::BF16x4;
using conv_update::conv_update_channel;
using conv_update::kConvWidth;

// 拆分输出：projected -> slot history + conv/SiLU -> 连续 Q/K/V。
// grid.y 对应序列，每线程独占一个 channel，无跨 CTA 写冲突。
// Q/K 各占 key_dim 个 channel，其余为 V；边界按 CTA 对齐。
__global__ void causal_conv_update_qkv_kernel(
    const __nv_bfloat16 *__restrict__ projected,  // [B, C]，行步长 projected_row_stride
    __nv_bfloat16 *__restrict__ conv_state,       // [capacity, C, 4]，原地更新
    const __nv_bfloat16 *__restrict__ weight,     // [C, 4]
    const int64_t *__restrict__ state_slots,      // [B]
    __nv_bfloat16 *__restrict__ query,            // [B, key_dim]
    __nv_bfloat16 *__restrict__ key,              // [B, key_dim]
    __nv_bfloat16 *__restrict__ value,            // [B, value_dim]
    int conv_dim, int64_t projected_row_stride, int key_dim, int capacity) {
    const int channel = blockIdx.x * kThreads + threadIdx.x;
    if (channel >= conv_dim) {
        return;  // 尾块：conv_dim 不必是 kThreads 的倍数。
    }
    const int64_t sequence = blockIdx.y;
    const int64_t slot = state_slots[sequence];
    // slot 不是 padding；越界必须失败，-UNDEBUG 保留断言，防止写坏其它请求的状态。
    assert(slot >= 0 && slot < capacity && "GDN state slot 越界");

    // 阶段 1: helper 完成 history 读、卷积、移位写回与 SiLU。
    BF16x4 *const state_row = reinterpret_cast<BF16x4 *>(conv_state) + slot * static_cast<int64_t>(conv_dim) + channel;
    const BF16x4 taps = *(reinterpret_cast<const BF16x4 *>(weight) + channel);
    const __nv_bfloat16 output =
        conv_update_channel(state_row, taps, projected[sequence * projected_row_stride + channel]);

    // 阶段 2: 按 channel 区间落到三块独立连续 buffer，下游无需再做 split 后的 contiguous copy。
    if (channel < key_dim) {
        query[sequence * static_cast<int64_t>(key_dim) + channel] = output;
    } else if (channel < 2 * key_dim) {
        key[sequence * static_cast<int64_t>(key_dim) + (channel - key_dim)] = output;
    } else {
        const int value_dim = conv_dim - 2 * key_dim;
        value[sequence * static_cast<int64_t>(value_dim) + (channel - 2 * key_dim)] = output;
    }
}

// packed：同一线程先读后写，安全地原地覆盖 projected [B,C]。
// PDL：读权重 -> wait(前驱) -> 放行 core -> conv/SiLU；core 可提前预取状态。
__global__ void causal_conv_update_packed_kernel(
    __nv_bfloat16 *__restrict__ projected,     // [B, C]，原地，行步长 projected_row_stride
    __nv_bfloat16 *__restrict__ conv_state,    // [capacity, C, 4]，原地
    const __nv_bfloat16 *__restrict__ weight,  // [C, 4]
    const int64_t *__restrict__ state_slots,   // [B]
    int conv_dim, int64_t projected_row_stride, int capacity) {
    const int channel = blockIdx.x * kThreads + threadIdx.x;
    if (channel >= conv_dim) {
        return;
    }
    const BF16x4 taps = *(reinterpret_cast<const BF16x4 *>(weight) + channel);
    programmatic_launch::wait_for_prerequisite_grids();  // projected 由前驱 GEMM 写出
    programmatic_launch::allow_dependent_grids();
    const int64_t sequence = blockIdx.y;
    const int64_t slot = state_slots[sequence];
    assert(slot >= 0 && slot < capacity && "GDN state slot 越界");
    BF16x4 *const state_row = reinterpret_cast<BF16x4 *>(conv_state) + slot * static_cast<int64_t>(conv_dim) + channel;
    __nv_bfloat16 *const element = projected + sequence * projected_row_stride + channel;
    *element = conv_update_channel(state_row, taps, *element);
}

// packed_multi：读初始槽 -> 按时间推进寄存器 history -> 逐 token 写 out_slots[b,t]。
// 初始槽只读，除非也被选为输出槽；共用单 token helper，保持相同舍入。
// PDL 同 packed：wait 前只读权重。
__global__ void causal_conv_update_packed_multi_kernel(
    __nv_bfloat16 *__restrict__ projected,     // [N, C]，原地，行步长 projected_row_stride
    __nv_bfloat16 *__restrict__ conv_state,    // [capacity, C, 4]
    const __nv_bfloat16 *__restrict__ weight,  // [C, 4]
    const int64_t *__restrict__ state_slots,   // [B]
    const int64_t *__restrict__ out_slots,     // [B, T_max]
    const int64_t *__restrict__ verify_cu,     // [B+1]
    int max_tokens, int conv_dim, int64_t projected_row_stride, int capacity) {
    const int channel = blockIdx.x * kThreads + threadIdx.x;
    if (channel >= conv_dim) {
        return;
    }
    const BF16x4 taps = *(reinterpret_cast<const BF16x4 *>(weight) + channel);
    programmatic_launch::wait_for_prerequisite_grids();  // projected 由前驱 GEMM 写出
    programmatic_launch::allow_dependent_grids();
    const int64_t sequence = blockIdx.y;
    const int64_t slot = state_slots[sequence];
    assert(slot >= 0 && slot < capacity && "GDN state slot 越界");
    const int64_t row_begin = verify_cu[sequence];
    const int num_tokens = static_cast<int>(verify_cu[sequence + 1] - row_begin);
    assert(num_tokens >= 1 && num_tokens <= max_tokens && "投机验证行数越界");
    BF16x4 history = *(reinterpret_cast<const BF16x4 *>(conv_state) + slot * static_cast<int64_t>(conv_dim) + channel);
    for (int t = 0; t < num_tokens; ++t) {
        const int64_t row = row_begin + t;
        const int64_t out_slot = out_slots[sequence * max_tokens + t];
        assert(out_slot >= 0 && out_slot < capacity && "GDN 投机状态槽越界");
        __nv_bfloat16 *const element = projected + row * projected_row_stride + channel;
        *element = conv_update_channel(&history, taps, *element);
        *(reinterpret_cast<BF16x4 *>(conv_state) + out_slot * static_cast<int64_t>(conv_dim) + channel) = history;
    }
}

// qkvz 的前 C 列是带行步长的视图，不必 contiguous；末维必须连续。
// B<=1 不使用行步长，按 C 取。
int64_t projected_row_stride(const char *name, const at::Tensor &projected_qkv) {
    const int64_t conv_dim = projected_qkv.size(1);
    TORCH_CHECK(projected_qkv.size(1) == 0 || projected_qkv.stride(1) == 1, name,
                " requires projected_qkv with a contiguous last dim, got strides ", projected_qkv.strides());
    if (projected_qkv.size(0) <= 1) {
        return conv_dim;
    }
    TORCH_CHECK(projected_qkv.stride(0) >= conv_dim, name, " requires projected_qkv.stride(0) >= C, got stride ",
                projected_qkv.stride(0), " for C=", conv_dim);
    return projected_qkv.stride(0);
}

// 共用布局校验：projected_qkv 末维连续，其余张量 contiguous；history/taps 须 8 字节对齐。
// 拆分输出额外校验 head 几何。
void check_conv_update_contract(const char *name, const at::Tensor &projected_qkv, const at::Tensor &conv_state,
                                const at::Tensor &weight, const at::Tensor &state_slots) {
    TORCH_CHECK(projected_qkv.is_cuda() && conv_state.is_cuda() && weight.is_cuda() && state_slots.is_cuda(), name,
                " requires all tensors on CUDA");
    TORCH_CHECK(projected_qkv.device() == conv_state.device() && projected_qkv.device() == weight.device() &&
                    projected_qkv.device() == state_slots.device(),
                name, " requires all tensors on the same CUDA device");
    TORCH_CHECK(projected_qkv.scalar_type() == at::kBFloat16 && conv_state.scalar_type() == at::kBFloat16 &&
                    weight.scalar_type() == at::kBFloat16,
                name, " only supports bfloat16 activations and conv state, got ", projected_qkv.scalar_type());
    TORCH_CHECK(state_slots.scalar_type() == at::kLong, "state_slots must be int64, got ", state_slots.scalar_type());
    TORCH_CHECK(projected_qkv.dim() == 2, "projected_qkv must have shape [B, C]");
    TORCH_CHECK(conv_state.dim() == 3, "conv_state must have shape [capacity, C, W]");
    TORCH_CHECK(weight.dim() == 2, "weight must have shape [C, W]");
    TORCH_CHECK(state_slots.dim() == 1, "state_slots must have shape [B]");
    TORCH_CHECK(conv_state.is_contiguous() && weight.is_contiguous() && state_slots.is_contiguous(), name,
                " requires contiguous conv_state / weight / state_slots");
    projected_row_stride(name, projected_qkv);

    const int64_t batch = projected_qkv.size(0);
    const int64_t conv_dim = projected_qkv.size(1);
    const int64_t capacity = conv_state.size(0);
    TORCH_CHECK(state_slots.size(0) == batch, "state_slots must hold one slot per sequence, got ", state_slots.size(0),
                " for batch ", batch);
    TORCH_CHECK(conv_state.size(1) == conv_dim && weight.size(0) == conv_dim,
                "conv channel counts disagree: projected_qkv=", conv_dim, ", conv_state=", conv_state.size(1),
                ", weight=", weight.size(0));
    TORCH_CHECK(conv_state.size(2) == kConvWidth && weight.size(1) == kConvWidth, name,
                " only supports conv kernel width ", kConvWidth, ", got conv_state=", conv_state.size(2),
                ", weight=", weight.size(1));
    TORCH_CHECK(conv_dim <= std::numeric_limits<int>::max() && capacity <= std::numeric_limits<int>::max(),
                "conv_dim/capacity exceed the CUDA kernel index range");
    // contiguous 视图仍可能带 storage offset；向量读写须单独检查首地址对齐。
    for (const auto &tensor : {std::cref(conv_state), std::cref(weight)}) {
        TORCH_CHECK((reinterpret_cast<uintptr_t>(tensor.get().data_ptr()) & 0x7) == 0,
                    "conv_state and weight must be 8-byte aligned for vectorized history access");
    }
}

}  // namespace

/// \brief Qwen3.5 GDN decode frontend：原地更新 conv state 并直接产出连续 grouped Q/K/V。
/// \param projected_qkv [B, C] BF16 CUDA，本轮 raw projection；最后维连续，行步长可大于 C
///        （in_proj_qkvz 输出的前 C 列视图）。
/// \param conv_state [capacity, C, 4] BF16 CUDA，当前层的 conv state pool slice，contiguous；
///        **原地**改写 state_slots 指向的行，其余行逐位不变。不触碰 recurrent state。
/// \param weight [C, 4] BF16 CUDA contiguous，即 conv1d.weight.squeeze(1)。
/// \param state_slots [B] int64 CUDA contiguous，互异且在 [0, capacity)。调用方保证唯一性，
///        避免同步去重；越界由 device assert 拒绝。
/// \param num_key_heads Q/K 的 head 数；value heads 由 (C - 2*num_key_heads*head_dim)/head_dim 得到。
/// \param head_dim 每个 head 的维度，Q/K/V 相同。
/// \return {query, key, value}：Q/K 为 [1, B, num_key_heads, head_dim]，V 为
///         [1, B, num_value_heads, head_dim]，均 BF16 且各自连续，不与输入 alias。
///
/// 在调用方的当前 CUDA stream 上异步执行，无 host 同步，可被 CUDA graph 捕获。B=0 时不 launch、
/// 不写 state，直接返回空张量。只接受 BF16 与 kernel 宽度 4；其它 dtype、宽度或不满足布局契约
/// 的输入显式报错，不提供精度或 backend fallback。
std::vector<at::Tensor> causal_conv_update_qkv_cuda(const at::Tensor &projected_qkv, const at::Tensor &conv_state,
                                                    const at::Tensor &weight, const at::Tensor &state_slots,
                                                    int64_t num_key_heads, int64_t head_dim) {
    check_conv_update_contract("causal_conv_update_qkv", projected_qkv, conv_state, weight, state_slots);
    const int64_t batch = projected_qkv.size(0);
    const int64_t conv_dim = projected_qkv.size(1);
    const int64_t capacity = conv_state.size(0);
    TORCH_CHECK(head_dim > 0 && num_key_heads > 0, "num_key_heads and head_dim must be positive");

    const int64_t key_dim = num_key_heads * head_dim;
    const int64_t value_dim = conv_dim - 2 * key_dim;
    TORCH_CHECK(value_dim > 0 && value_dim % head_dim == 0, "conv_dim ", conv_dim, " cannot be split into 2x", key_dim,
                " key channels plus whole value heads");
    // channel 区间边界必须落在 CTA 边界上，kernel 才不会在一个 CTA 里跨两块 buffer。
    TORCH_CHECK(key_dim % kThreads == 0, "key_dim ", key_dim, " must be a multiple of the channel tile ", kThreads);

    const at::cuda::CUDAGuard guard(projected_qkv.device());

    // 首次调用检查线程上限，并提前解析函数句柄，避免惰性解析触发 sanitizer 的 INVALID_HANDLE。
    // 静态检查只覆盖首次调用的设备，不适用于异构多卡。
    static const bool launch_config_checked = [] {
        cudaFuncAttributes attributes{};
        C10_CUDA_CHECK(cudaFuncGetAttributes(&attributes, causal_conv_update_qkv_kernel));
        TORCH_CHECK(attributes.maxThreadsPerBlock >= kThreads, "causal_conv_update_qkv 的 CTA 需要 ", kThreads,
                    " 线程，但本设备上该 kernel 只允许 ", attributes.maxThreadsPerBlock);
        return true;
    }();
    (void)launch_config_checked;

    const auto options = projected_qkv.options();
    auto query = at::empty({1, batch, num_key_heads, head_dim}, options);
    auto key = at::empty({1, batch, num_key_heads, head_dim}, options);
    auto value = at::empty({1, batch, value_dim / head_dim, head_dim}, options);
    if (batch == 0) {
        return {query, key, value};
    }

    const dim3 grid(static_cast<unsigned int>((conv_dim + kThreads - 1) / kThreads), static_cast<unsigned int>(batch));
    auto stream = at::cuda::getCurrentCUDAStream();
    causal_conv_update_qkv_kernel<<<grid, kThreads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(projected_qkv.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16 *>(conv_state.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16 *>(weight.data_ptr<at::BFloat16>()), state_slots.data_ptr<int64_t>(),
        reinterpret_cast<__nv_bfloat16 *>(query.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16 *>(key.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16 *>(value.data_ptr<at::BFloat16>()), static_cast<int>(conv_dim),
        projected_row_stride("causal_conv_update_qkv", projected_qkv), static_cast<int>(key_dim),
        static_cast<int>(capacity));
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {query, key, value};
}

/// \brief `causal_conv_update_qkv` 的 packed / 原地变体：SiLU 结果写回 projected_qkv 自身。
/// \param projected_qkv [B, C] BF16 CUDA，最后维连续、行步长可大于 C；**原地**覆盖为 conv+SiLU
///        输出并原样返回（strided 视图时即写回 qkvz 的前 C 列）。
/// \param conv_state, weight, state_slots 与 `causal_conv_update_qkv` 相同契约。
/// \param programmatic 以 PDL 发射（decode_support.cuh）；调用方须满足其中的前驱契约，cc < 9.0 时忽略。
/// \return projected_qkv 本身（同一 storage、同一 data_ptr）。
///
/// 共用拆分变体的数值与状态更新；保留 packed [B,C] 供 core 直接读取。B=0 不 launch、不写 state。
at::Tensor causal_conv_update_packed_cuda(const at::Tensor &projected_qkv, const at::Tensor &conv_state,
                                          const at::Tensor &weight, const at::Tensor &state_slots, bool programmatic) {
    check_conv_update_contract("causal_conv_update_packed", projected_qkv, conv_state, weight, state_slots);
    const int64_t batch = projected_qkv.size(0);
    const int64_t conv_dim = projected_qkv.size(1);
    const int64_t capacity = conv_state.size(0);

    const at::cuda::CUDAGuard guard(projected_qkv.device());
    static const bool launch_config_checked = [] {
        cudaFuncAttributes attributes{};
        C10_CUDA_CHECK(cudaFuncGetAttributes(&attributes, causal_conv_update_packed_kernel));
        TORCH_CHECK(attributes.maxThreadsPerBlock >= kThreads, "causal_conv_update_packed 的 CTA 需要 ", kThreads,
                    " 线程，但本设备上该 kernel 只允许 ", attributes.maxThreadsPerBlock);
        return true;
    }();
    (void)launch_config_checked;

    if (batch == 0) {
        return projected_qkv;
    }
    const dim3 grid(static_cast<unsigned int>((conv_dim + kThreads - 1) / kThreads), static_cast<unsigned int>(batch));
    auto stream = at::cuda::getCurrentCUDAStream();
    programmatic_launch::launch(
        causal_conv_update_packed_kernel, grid, dim3(kThreads), stream, programmatic, 1,
        reinterpret_cast<__nv_bfloat16 *>(projected_qkv.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16 *>(conv_state.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16 *>(weight.data_ptr<at::BFloat16>()), state_slots.data_ptr<int64_t>(),
        static_cast<int>(conv_dim), projected_row_stride("causal_conv_update_packed", projected_qkv),
        static_cast<int>(capacity));
    return projected_qkv;
}

/// \brief 投机验证的逐位置 conv 更新：每条序列 T_b 个 token 顺序推进，逐位置写 conv 槽。
/// \param projected_qkv [N, C] BF16，序列 b 占行 [verify_cu[b], verify_cu[b+1])；原地覆盖为
///        conv+SiLU 输出，最后维连续、行步长可大于 C。
/// \param state_slots [B] int64，初始 history 所在槽，只读。
/// \param out_slots [B, T_max] int64 contiguous，第 t 个 token 之后的 history 写到 out_slots[b, t]。
/// \param verify_cu [B+1] int64 device，行区间前缀和，1 <= T_b <= T_max。
/// \param programmatic 同 causal_conv_update_packed_cuda。
/// \return projected_qkv 本身。
at::Tensor causal_conv_update_packed_multi_cuda(const at::Tensor &projected_qkv, const at::Tensor &conv_state,
                                                const at::Tensor &weight, const at::Tensor &state_slots,
                                                const at::Tensor &out_slots, const at::Tensor &verify_cu,
                                                bool programmatic) {
    TORCH_CHECK(out_slots.is_cuda() && out_slots.scalar_type() == at::kLong && out_slots.dim() == 2 &&
                    out_slots.is_contiguous(),
                "out_slots must be contiguous int64 [B, T] on CUDA");
    TORCH_CHECK(state_slots.dim() == 1 && state_slots.is_contiguous() && state_slots.scalar_type() == at::kLong &&
                    state_slots.size(0) == out_slots.size(0),
                "state_slots must be int64 [B] matching out_slots [B, T]");
    TORCH_CHECK(verify_cu.is_cuda() && verify_cu.scalar_type() == at::kLong && verify_cu.dim() == 1 &&
                    verify_cu.is_contiguous() && verify_cu.size(0) == out_slots.size(0) + 1,
                "verify_cu must be contiguous int64 [B+1] matching out_slots [B, T_max]");
    // dtype / 布局 / 对齐契约借单 token 入口校验：用与行数等长的 slot 视图满足它的 [rows] 约束。
    const int64_t rows = projected_qkv.size(0);
    const int64_t batch = out_slots.size(0);
    const int64_t tokens = out_slots.size(1);
    TORCH_CHECK(rows >= batch && rows <= batch * tokens, "projected_qkv rows ", rows,
                " must lie in [B, B*T_max] for out_slots ", out_slots.sizes());
    check_conv_update_contract("causal_conv_update_packed_multi", projected_qkv, conv_state, weight,
                               out_slots.view({-1}).narrow(0, 0, rows));
    const int64_t conv_dim = projected_qkv.size(1);
    if (batch == 0 || tokens == 0) {
        return projected_qkv;
    }
    const at::cuda::CUDAGuard guard(projected_qkv.device());
    const dim3 grid(static_cast<unsigned int>((conv_dim + kThreads - 1) / kThreads), static_cast<unsigned int>(batch));
    auto stream = at::cuda::getCurrentCUDAStream();
    programmatic_launch::launch(
        causal_conv_update_packed_multi_kernel, grid, dim3(kThreads), stream, programmatic, 1,
        reinterpret_cast<__nv_bfloat16 *>(projected_qkv.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16 *>(conv_state.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16 *>(weight.data_ptr<at::BFloat16>()), state_slots.data_ptr<int64_t>(),
        out_slots.data_ptr<int64_t>(), verify_cu.data_ptr<int64_t>(), static_cast<int>(tokens),
        static_cast<int>(conv_dim),
        projected_row_stride("causal_conv_update_packed_multi", projected_qkv), static_cast<int>(conv_state.size(0)));
    return projected_qkv;
}

// GDN 变长 prefill：复用 decode 的 W=4 卷积定义。
//
//   packed BF16 + 旧 history -> conv + SiLU -> packed / 连续 Q/K/V
//                                                    |
//                                            可选 Q/K L2 norm
//   全部输出完成 -> 第二个 kernel 写回 history
//
// 两个 kernel 必须同 stream，避免旧 history 读完前被覆盖。
// 输入末维连续、行步长可变；边界为 int32/int64，slot 为 int64。

namespace {
constexpr int kTimeTile = 16;
constexpr int kChannelVector = 4;

template <int Vector>
struct alignas(2 * Vector) BF16Channels {
    __nv_bfloat16 v[Vector];
};

/// Q/K/V 拆分输出：channel 区间 [0,Dk) / [Dk,2Dk) / [2Dk,C) 分别写到三个连续张量。
struct QkvSplit {
    __nv_bfloat16* q;
    __nv_bfloat16* k;
    __nv_bfloat16* v;
    int key_dim;
    int value_dim;
    bool normalize;
};

// 对齐 FlashInfer 0.7.3 normalize_qk 的 BF16 舍入与求和顺序：
//   偶 lane 的 4 项 -> 奇 lane 续加 4 项 -> 奇 lane 间 16/8/4/2 蝶形归约
//   -> BF16(x * rsqrt(sum + 1e-6))
// 一个满 warp 处理一个 Q/K head（D=128），等价于上游 16 lane 各累加 8 项。
__device__ __forceinline__ BF16Channels<4> l2norm_head128(BF16Channels<4> y) {
    constexpr unsigned kFull = 0xffffffffu;
    const int lane = threadIdx.x & 31;
    float r[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) r[c] = __bfloat162float(y.v[c]);
    float own = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) own = fmaf(r[c], r[c], own);
    const float previous = __shfl_up_sync(kFull, own, 1);
    float ss = own;
    if (lane & 1) {
        ss = previous;
        #pragma unroll
        for (int c = 0; c < 4; ++c) ss = fmaf(r[c], r[c], ss);
    }
    #pragma unroll
    for (int offset = 16; offset >= 2; offset /= 2) ss = ss + __shfl_xor_sync(kFull, ss, offset);
    const float total = __shfl_sync(kFull, ss, lane | 1);
    const float inv = rsqrtf(total + 1e-6f);
    #pragma unroll
    for (int c = 0; c < 4; ++c) y.v[c] = __float2bfloat16(r[c] * inv);
    return y;
}

// CTA 独占时间 tile 和 channel 段，tile 间无依赖。
// 对齐路径：每 CTA 一个 token，每线程 4 个 channel（8 B）。
// 标量路径：每 CTA 16-token 滑窗；两条路径均由后续 kernel 写回 pool。
template <typename Index, int Vector, bool Split = false>
__global__ void causal_conv_prefill_output_kernel(
    const __nv_bfloat16* x, const BF16x4* weight, const Index* cu,
    const BF16x4* pool, const int64_t* slots, __nv_bfloat16* output,
    int64_t total, int channels, int sequences, int capacity, int64_t row_stride, QkvSplit split = {}) {
    static_assert(!Split || Vector == 4, "Q/K/V 拆分只走 4-channel 向量路径");
    const int channel = (blockIdx.x * kThreads + threadIdx.x) * Vector;
    if (channel >= channels) return;
    assert(cu[0] == 0 && cu[sequences] == total && "cu_seqlens must cover packed input");
    BF16x4 taps[Vector];
    #pragma unroll
    for (int c = 0; c < Vector; ++c) taps[c] = weight[channel + c];
    constexpr int tokens_per_tile = Vector == 1 ? kTimeTile : 1;
    const int64_t tile_begin = (static_cast<int64_t>(blockIdx.y) +
                                static_cast<int64_t>(blockIdx.z) * gridDim.y) * tokens_per_tile;
    if (tile_begin >= total) return;
    int seq = 0, hi = sequences;
    while (seq < hi) {
        const int mid = (seq + hi) / 2;
        if (cu[mid + 1] <= tile_begin) seq = mid + 1;
        else hi = mid;
    }
    int64_t end = tile_begin;
    BF16x4 history[Vector]{};
    for (int offset = 0; offset < tokens_per_tile; ++offset) {
        const int64_t token = tile_begin + offset;
        if (token >= total) return;
        if (token >= end) {
            while (seq < sequences && cu[seq + 1] <= token) ++seq;
            assert(seq < sequences && cu[seq] <= token && "invalid cu_seqlens");
            const int64_t begin = cu[seq];
            end = cu[seq + 1];
            assert(end > token && end <= total && "invalid cu_seqlens");
            int64_t slot = 0;
            if (pool) {
                slot = slots[seq];
                assert(slot >= 0 && slot < capacity && "GDN conv state slot out of range");
            }
            // conv_step 不读取 history[0]；前三个 tap 对应当前 token 前 3 个原始输入。
            #pragma unroll
            for (int j = 1; j < 4; ++j) {
                const int64_t previous = token - begin + j - 4;
                if (previous >= 0) {
                    const auto previous_x = *reinterpret_cast<const BF16Channels<Vector>*>(
                        x + (begin + previous) * row_stride + channel);
                    #pragma unroll
                    for (int c = 0; c < Vector; ++c) history[c].v[j] = previous_x.v[c];
                } else {
                    #pragma unroll
                    for (int c = 0; c < Vector; ++c) {
                        history[c].v[j] = pool ? pool[slot * channels + channel + c].v[4 + previous]
                                              : __float2bfloat16(0.0f);
                    }
                }
            }
        }
        const auto current = *reinterpret_cast<const BF16Channels<Vector>*>(x + token * row_stride + channel);
        BF16Channels<Vector> result;
        #pragma unroll
        for (int c = 0; c < Vector; ++c) {
            BF16x4 next;
            result.v[c] = conv_update::conv_step(history[c], taps[c], current.v[c], next);
            history[c] = next;
        }
        if constexpr (Split) {
            // 区间边界是 128 的倍数，一个 warp 恰好覆盖一个 head，分支在 warp 内一致。
            if (channel < 2 * split.key_dim) {
                const bool is_q = channel < split.key_dim;
                const auto stored = split.normalize ? l2norm_head128(result) : result;
                __nv_bfloat16* base = is_q ? split.q : split.k;
                *reinterpret_cast<BF16Channels<Vector>*>(
                    base + token * split.key_dim + (is_q ? channel : channel - split.key_dim)) = stored;
            } else {
                *reinterpret_cast<BF16Channels<Vector>*>(
                    split.v + token * split.value_dim + channel - 2 * split.key_dim) = result;
            }
        } else {
            *reinterpret_cast<BF16Channels<Vector>*>(output + token * channels + channel) = result;
        }
    }
}

// 每线程独占一个 (slot, channel)；短序列先把旧 history 读完整，再写后 W 列。
// 同一批次的 slot 必须互异，由请求所有权保证；空序列直接返回，pool 逐位不变。
template <typename Index>
__global__ void causal_conv_prefill_state_kernel(
    const __nv_bfloat16* x, const Index* cu, BF16x4* pool, const int64_t* slots,
    int64_t total, int channels, int capacity, int64_t row_stride) {
    const int channel = blockIdx.x * kThreads + threadIdx.x;
    if (channel >= channels) return;
    const int seq = blockIdx.y;
    const int64_t begin = cu[seq], end = cu[seq + 1];
    assert(begin >= 0 && begin <= end && end <= total && "invalid cu_seqlens");
    const int64_t slot = slots[seq];
    assert(slot >= 0 && slot < capacity && "GDN conv state slot out of range");
    if (begin == end) return;
    BF16x4* row = pool + static_cast<int64_t>(slot) * channels + channel;
    const BF16x4 old = *row;
    BF16x4 next;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int64_t token = end - 4 + j;
        next.v[j] = token >= begin ? x[token * row_stride + channel] : old.v[4 + token - begin];
    }
    *row = next;
}
}  // namespace

namespace {
/// 两个入口共用的已校验参数；pool 为空时 slot/capacity 不被读取。
struct PrefillArgs {
    const __nv_bfloat16* input;
    const BF16x4* taps;
    BF16x4* pool;
    const int64_t* slots;
    int64_t total, channels, sequences, row_stride;
    int capacity;
    bool vectorized;
};

PrefillArgs check_prefill_args(const at::Tensor& x, const at::Tensor& weight, const at::Tensor& cu,
                               const c10::optional<at::Tensor>& state, const c10::optional<at::Tensor>& slots) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2,
                "x must be CUDA BF16 [T,C]");
    TORCH_CHECK(weight.device() == x.device() && weight.scalar_type() == at::kBFloat16 &&
                weight.dim() == 2 && weight.size(0) == x.size(1) && weight.size(1) == 4 && weight.is_contiguous(),
                "weight must be contiguous BF16 [C,4] on x device");
    TORCH_CHECK(cu.device() == x.device() && cu.dim() == 1 && cu.numel() >= 1 && cu.is_contiguous() &&
                (cu.scalar_type() == at::kInt || cu.scalar_type() == at::kLong),
                "cu_seqlens must be contiguous int32/int64 [N+1] on x device");
    PrefillArgs args{};
    args.total = x.size(0);
    args.channels = x.size(1);
    args.sequences = cu.numel() - 1;
    TORCH_CHECK(args.channels > 0 && args.channels <= std::numeric_limits<int>::max() && args.sequences <= 65535,
                "C must be positive int32 and N <= 65535");
    TORCH_CHECK((args.total <= 1 || x.stride(0) >= args.channels) && x.stride(1) == 1,
                "x must have contiguous channels and row stride >= C");
    TORCH_CHECK(args.sequences > 0 || args.total == 0, "nonempty x requires at least one sequence");
    TORCH_CHECK(state.has_value() == slots.has_value(), "conv_state and state_slots must be given together");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(weight.data_ptr()) % 8 == 0, "weight must be 8-byte aligned");
    if (state.has_value()) {
        const auto& p = *state;
        const auto& s = *slots;
        TORCH_CHECK(p.device() == x.device() && p.scalar_type() == at::kBFloat16 && p.dim() == 3 &&
                    p.size(1) == args.channels && p.size(2) == 4 && p.is_contiguous(),
                    "conv_state must be contiguous BF16 [S,C,4] on x device");
        TORCH_CHECK((p.size(0) > 0 || args.sequences == 0) && p.size(0) <= std::numeric_limits<int>::max() &&
                    reinterpret_cast<uintptr_t>(p.data_ptr()) % 8 == 0, "invalid conv_state capacity/alignment");
        TORCH_CHECK(s.device() == x.device() && s.scalar_type() == at::kLong && s.dim() == 1 &&
                    s.numel() == args.sequences && s.is_contiguous(),
                    "state_slots must be contiguous int64 [N] on x device");
        args.pool = reinterpret_cast<BF16x4*>(p.data_ptr<at::BFloat16>());
        args.slots = s.data_ptr<int64_t>();
        args.capacity = static_cast<int>(p.size(0));
    }
    args.input = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
    args.taps = reinterpret_cast<const BF16x4*>(weight.data_ptr<at::BFloat16>());
    args.row_stride = args.total <= 1 ? args.channels : x.stride(0);
    args.vectorized = args.channels % 8 == 0 && args.row_stride % 8 == 0 &&
                      reinterpret_cast<uintptr_t>(args.input) % 16 == 0;
    return args;
}

/// 输出 kernel 之后接 pool 写回 kernel；两者同 stream，写回不会早于任何读取旧 history 的 CTA。
template <typename Index, typename LaunchOutput>
void launch_prefill(const PrefillArgs& a, const Index* cu, cudaStream_t stream, LaunchOutput launch_output) {
    if (a.total) {
        const int64_t time_tiles = a.vectorized ? a.total : (a.total + kTimeTile - 1) / kTimeTile;
        const int64_t grid_y = time_tiles < 65535 ? time_tiles : 65535;
        const int64_t lanes = a.vectorized ? kThreads * kChannelVector : kThreads;
        const dim3 grid((a.channels + lanes - 1) / lanes, grid_y, (time_tiles + grid_y - 1) / grid_y);
        launch_output(grid);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if (a.pool) {
        const dim3 grid((a.channels + kThreads - 1) / kThreads, a.sequences);
        causal_conv_prefill_state_kernel<Index><<<grid, kThreads, 0, stream>>>(
            a.input, cu, a.pool, a.slots, a.total, a.channels, a.capacity, a.row_stride);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}
}  // namespace

/// packed x [T,C] BF16 CUDA -> SiLU(BF16(FP32 conv)) 的 [T,C] BF16 连续输出。
/// weight [C,4] 连续且 8 字节对齐；cu_seqlens [N+1] int32/int64 连续，同设备、单调且覆盖 [0,T]。
/// 可选 pool [S,C,4] 连续 BF16、8 字节对齐，slots [N] 连续 int64，槽互异且在 [0,S)。
/// pool 与 slots 必须同时给出或同时为空；x 最后维连续且行步长 >= C，其余张量连续。
/// 当前 stream 上异步执行、可捕获 CUDA graph；仅 pool 中指定行被原地改写，不修改 x。
/// dtype/shape/device/layout 不合法在 host 报错，边界值与 slot 越界由 device assert 拦截。
at::Tensor causal_conv1d_prefill_varlen_cuda(
    const at::Tensor& x, const at::Tensor& weight, const at::Tensor& cu,
    const c10::optional<at::Tensor>& state, const c10::optional<at::Tensor>& slots) {
    const PrefillArgs a = check_prefill_args(x, weight, cu, state, slots);
    const at::cuda::CUDAGuard guard(x.device());
    auto output = at::empty({a.total, a.channels}, x.options());
    if (a.sequences == 0) return output;
    auto* out = reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>());
    const auto stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_INTEGRAL_TYPES(cu.scalar_type(), "causal_conv1d_prefill_varlen", [&] {
        const auto* bounds = cu.data_ptr<scalar_t>();
        launch_prefill(a, bounds, stream, [&](dim3 grid) {
            const int channels = static_cast<int>(a.channels), sequences = static_cast<int>(a.sequences);
            if (a.vectorized) {
                causal_conv_prefill_output_kernel<scalar_t, kChannelVector><<<grid, kThreads, 0, stream>>>(
                    a.input, a.taps, bounds, a.pool, a.slots, out, a.total, channels, sequences, a.capacity,
                    a.row_stride);
            } else {
                causal_conv_prefill_output_kernel<scalar_t, 1><<<grid, kThreads, 0, stream>>>(
                    a.input, a.taps, bounds, a.pool, a.slots, out, a.total, channels, sequences, a.capacity,
                    a.row_stride);
            }
        });
    });
    return output;
}

/// 同 causal_conv1d_prefill_varlen_cuda 的卷积与 pool 写回，但输出直接拆成连续
/// Q [T,Dk/128,128]、K [T,Dk/128,128]、V [T,(C-2Dk)/128,128]；normalize_qk 时 Q/K 按 head 做
/// FlashInfer normalize_qk 同口径的 L2 归一化（逐位一致，见 l2norm_head128）。
/// 要求 head_dim == 128、key_dim 与 C 是 128 的倍数且 C > 2*key_dim，并满足 4-channel 向量化
/// 条件（C、行步长为 8 的倍数，x 首地址 16 字节对齐）；不满足时 host 报错，不回退标量路径。
std::vector<at::Tensor> causal_conv1d_prefill_varlen_qkv_cuda(
    const at::Tensor& x, const at::Tensor& weight, const at::Tensor& cu,
    const c10::optional<at::Tensor>& state, const c10::optional<at::Tensor>& slots,
    int64_t key_dim, int64_t head_dim, bool normalize_qk) {
    const PrefillArgs a = check_prefill_args(x, weight, cu, state, slots);
    TORCH_CHECK(head_dim == 128, "Q/K/V split prefill conv requires head_dim=128, got ", head_dim);
    TORCH_CHECK(key_dim > 0 && key_dim % 128 == 0 && a.channels % 128 == 0 && a.channels > 2 * key_dim,
                "Q/K/V split requires key_dim and C to be positive multiples of 128 with C > 2*key_dim");
    TORCH_CHECK(a.vectorized || a.total == 0,
                "Q/K/V split requires C and row stride divisible by 8 and a 16-byte aligned x");
    const int64_t value_dim = a.channels - 2 * key_dim;
    const at::cuda::CUDAGuard guard(x.device());
    auto q = at::empty({a.total, key_dim / head_dim, head_dim}, x.options());
    auto k = at::empty({a.total, key_dim / head_dim, head_dim}, x.options());
    auto v = at::empty({a.total, value_dim / head_dim, head_dim}, x.options());
    if (a.sequences == 0) return {q, k, v};
    const QkvSplit split{reinterpret_cast<__nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
                         reinterpret_cast<__nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
                         reinterpret_cast<__nv_bfloat16*>(v.data_ptr<at::BFloat16>()),
                         static_cast<int>(key_dim), static_cast<int>(value_dim), normalize_qk};
    const auto stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_INTEGRAL_TYPES(cu.scalar_type(), "causal_conv1d_prefill_varlen_qkv", [&] {
        const auto* bounds = cu.data_ptr<scalar_t>();
        launch_prefill(a, bounds, stream, [&](dim3 grid) {
            causal_conv_prefill_output_kernel<scalar_t, kChannelVector, true><<<grid, kThreads, 0, stream>>>(
                a.input, a.taps, bounds, a.pool, a.slots, nullptr, a.total, static_cast<int>(a.channels),
                static_cast<int>(a.sequences), a.capacity, a.row_stride, split);
        });
    });
    return {q, k, v};
}
}  // namespace nano_gdn
