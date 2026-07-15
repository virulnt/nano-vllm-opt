// Qwen3.5 GDN decode frontend: slot-aware causal conv state update + SiLU + 连续 grouped QKV。
//
// 替代「pool gather -> 逐序列 cat/conv1d/SiLU -> stack/scatter -> Q/K repeat_interleave」这条
// 链：一个 kernel 直接按 slot 寻址 persistent conv state，原地完成 W=4 的移位与 depthwise
// 卷积，并把结果按 channel 区间写进三块独立连续的 Q/K/V buffer，供 FLA 的 grouped-head
// recurrence 直接消费。FLA recurrence、Q/K L2Norm、beta/decay 与 recurrent state 都不属于本
// 算子；它只更新 conv state，绝不触碰 recurrent state。
//
// 只接受 BF16 与 W=4：这是本条工作线冻结的工作点（计划 §0），其它 dtype/kernel 宽度显式
// 报错，不降精度也不转交 PyTorch 或 Triton 实现。
//
// 数值口径（计划 §3.2），与独立 oracle 和现生产 conv1d 一致：
//   u32    = s1*w0 + s2*w1 + s3*w2 + x*w3   （FP32，左到右）
//   u_bf16 = BF16(u32)                       中间舍入必须保留
//   y_bf16 = BF16(SiLU(float(u_bf16)))
//   next   = [s1, s2, s3, x]                 纯移位，逐位一致
// BF16 乘积在 FP32 内精确，因此这里的 fmaf 链与 oracle 的「先乘后加」只在单个乘积溢出
// FP32（|x*w| > 3.4e38，超出 BF16 activation 的动态范围）时才会分歧。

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

// 每 CTA 128 线程、每线程一个 channel。channel tile 取 128 而不是 256，是为了在 B=1 时仍能
// 铺开足够多的 CTA（C=8192 -> 64 个）；本 kernel 访存量小，tile 再大只会减少并行度。
constexpr int kThreads = 128;
constexpr int kConvWidth = 4;

/// 8 字节对齐的 4 个 BF16，用于把一个 channel 的整条 history 一次读入寄存器再整条写回。
/// conv state 的 (slot, channel) 行在 [capacity, C, 4] 里正好是 8 字节，且首地址按 torch 的
/// 分配粒度对齐，因此该向量化不需要改动 pool layout。
struct alignas(8) BF16x4 {
    __nv_bfloat16 v[kConvWidth];
};



static_assert(sizeof(BF16x4) == 8, "BF16x4 必须正好覆盖一个 channel 的 W=4 history");

// slot-aware conv/SiLU/QKV producer。
// 线程映射：blockIdx.y = 序列，blockIdx.x * kThreads + threadIdx.x = channel；每线程独占一个
// channel，因此不同 CTA 的写区间互不重叠，不需要 atomics 或跨 CTA 同步。channel 区间
// [0, key_dim) / [key_dim, 2*key_dim) / [2*key_dim, C) 分别落到 Q/K/V；三个边界都是
// kThreads 的整数倍（wrapper 已校验），所以同一个 CTA 只写一块 buffer，没有分支发散。
__global__ void causal_conv_update_qkv_kernel(
    const __nv_bfloat16 *__restrict__ projected,  // [B, C]
    __nv_bfloat16 *__restrict__ conv_state,       // [capacity, C, 4]，原地更新
    const __nv_bfloat16 *__restrict__ weight,     // [C, 4]
    const int64_t *__restrict__ state_slots,      // [B]
    __nv_bfloat16 *__restrict__ query,            // [B, key_dim]
    __nv_bfloat16 *__restrict__ key,              // [B, key_dim]
    __nv_bfloat16 *__restrict__ value,            // [B, value_dim]
    int conv_dim, int key_dim, int capacity) {
    const int channel = blockIdx.x * kThreads + threadIdx.x;
    if (channel >= conv_dim) {
        return;  // 尾块：conv_dim 不必是 kThreads 的倍数。
    }
    const int64_t sequence = blockIdx.y;
    const int64_t slot = state_slots[sequence];
    // 非法 slot 必须显式失败：把它当成可忽略的 padding 会静默改写别的请求的 state。
    // 构建时传入 -UNDEBUG，保证该断言不会被优化掉（越界用例在独立进程中运行）。
    assert(slot >= 0 && slot < capacity && "GDN state slot 越界");

    // 阶段 1: 整条 history 与 taps 一次性进寄存器；后续只在寄存器上算，state 只读写一次。
    BF16x4 *const state_row =
        reinterpret_cast<BF16x4 *>(conv_state) + slot * static_cast<int64_t>(conv_dim) + channel;
    const BF16x4 history = *state_row;
    const BF16x4 taps = *(reinterpret_cast<const BF16x4 *>(weight) + channel);
    const __nv_bfloat16 current = projected[sequence * static_cast<int64_t>(conv_dim) + channel];

    // 阶段 2: valid depthwise 卷积只覆盖 [s1, s2, s3, x]——s0 属于上一个 token 的窗口。
    float accumulator = __bfloat162float(history.v[1]) * __bfloat162float(taps.v[0]);
    accumulator = fmaf(__bfloat162float(history.v[2]), __bfloat162float(taps.v[1]), accumulator);
    accumulator = fmaf(__bfloat162float(history.v[3]), __bfloat162float(taps.v[2]), accumulator);
    accumulator = fmaf(__bfloat162float(current), __bfloat162float(taps.v[3]), accumulator);

    // 阶段 3: 移位后的 history 写回同一行。读已在阶段 1 完成，同一线程独占该行，无需同步。
    BF16x4 next;
    next.v[0] = history.v[1];
    next.v[1] = history.v[2];
    next.v[2] = history.v[3];
    next.v[3] = current;
    *state_row = next;

    // 阶段 4: 先舍回 BF16 再做 SiLU——生产链路的 conv1d 输出正是先落到 BF16 才进激活，
    // 直接把未舍入的 FP32 交给 SiLU 会系统性偏离 oracle。SiLU 写成「乘 sigmoid 的倒数」，
    // 与 PyTorch 的 opmath 形式一致。
    const float convolved = __bfloat162float(__float2bfloat16(accumulator));
    const float activated = convolved * (1.0f / (1.0f + expf(-convolved)));
    const __nv_bfloat16 output = __float2bfloat16(activated);

    // 阶段 5: 按 channel 区间落到三块独立连续 buffer，FLA 入口因此不再需要 contiguous copy。
    if (channel < key_dim) {
        query[sequence * static_cast<int64_t>(key_dim) + channel] = output;
    } else if (channel < 2 * key_dim) {
        key[sequence * static_cast<int64_t>(key_dim) + (channel - key_dim)] = output;
    } else {
        const int value_dim = conv_dim - 2 * key_dim;
        value[sequence * static_cast<int64_t>(value_dim) + (channel - 2 * key_dim)] = output;
    }
}

}  // namespace

/// \brief Qwen3.5 GDN decode frontend：原地更新 conv state 并直接产出连续 grouped Q/K/V。
/// \param projected_qkv [B, C] BF16 CUDA，本轮 raw projection，contiguous。
/// \param conv_state [capacity, C, 4] BF16 CUDA，当前层的 conv state pool slice，contiguous；
///        **原地**改写 state_slots 指向的行，其余行逐位不变。不触碰 recurrent state。
/// \param weight [C, 4] BF16 CUDA contiguous，即 conv1d.weight.squeeze(1)。
/// \param state_slots [B] int64 CUDA contiguous，必须互异且落在 [0, capacity)。唯一性由请求
///        所有权与批次构建保证（见 ModelRunner._hybrid_state_slots），此处不做 GPU 侧去重
///        检测——那需要 host 同步；越界由 device assert 拦截。
/// \param num_key_heads Q/K 的 head 数；value heads 由 (C - 2*num_key_heads*head_dim)/head_dim 得到。
/// \param head_dim 每个 head 的维度，Q/K/V 相同。
/// \return {query, key, value}：Q/K 为 [1, B, num_key_heads, head_dim]，V 为
///         [1, B, num_value_heads, head_dim]，均 BF16 且各自连续，不与输入 alias。
///
/// 在调用方的当前 CUDA stream 上异步执行，无 host 同步，可被 CUDA graph 捕获。B=0 时不 launch、
/// 不写 state，直接返回空张量。只接受 BF16 与 kernel 宽度 4；其它 dtype、宽度或不连续布局
/// 显式报错，不提供精度或 backend fallback。
std::vector<at::Tensor> causal_conv_update_qkv_cuda(const at::Tensor &projected_qkv,
                                                    const at::Tensor &conv_state, const at::Tensor &weight,
                                                    const at::Tensor &state_slots, int64_t num_key_heads,
                                                    int64_t head_dim) {
    TORCH_CHECK(projected_qkv.is_cuda() && conv_state.is_cuda() && weight.is_cuda() && state_slots.is_cuda(),
                "causal_conv_update_qkv requires all tensors on CUDA");
    TORCH_CHECK(projected_qkv.device() == conv_state.device() && projected_qkv.device() == weight.device() &&
                    projected_qkv.device() == state_slots.device(),
                "causal_conv_update_qkv requires all tensors on the same CUDA device");
    TORCH_CHECK(projected_qkv.scalar_type() == at::kBFloat16 && conv_state.scalar_type() == at::kBFloat16 &&
                    weight.scalar_type() == at::kBFloat16,
                "causal_conv_update_qkv only supports bfloat16 activations and conv state, got ",
                projected_qkv.scalar_type());
    TORCH_CHECK(state_slots.scalar_type() == at::kLong, "state_slots must be int64, got ",
                state_slots.scalar_type());
    TORCH_CHECK(projected_qkv.dim() == 2, "projected_qkv must have shape [B, C]");
    TORCH_CHECK(conv_state.dim() == 3, "conv_state must have shape [capacity, C, W]");
    TORCH_CHECK(weight.dim() == 2, "weight must have shape [C, W]");
    TORCH_CHECK(state_slots.dim() == 1, "state_slots must have shape [B]");
    TORCH_CHECK(projected_qkv.is_contiguous() && conv_state.is_contiguous() && weight.is_contiguous() &&
                    state_slots.is_contiguous(),
                "causal_conv_update_qkv requires contiguous inputs");

    const int64_t batch = projected_qkv.size(0);
    const int64_t conv_dim = projected_qkv.size(1);
    const int64_t capacity = conv_state.size(0);
    TORCH_CHECK(state_slots.size(0) == batch, "state_slots must hold one slot per sequence, got ",
                state_slots.size(0), " for batch ", batch);
    TORCH_CHECK(conv_state.size(1) == conv_dim && weight.size(0) == conv_dim,
                "conv channel counts disagree: projected_qkv=", conv_dim, ", conv_state=", conv_state.size(1),
                ", weight=", weight.size(0));
    TORCH_CHECK(conv_state.size(2) == kConvWidth && weight.size(1) == kConvWidth,
                "causal_conv_update_qkv only supports conv kernel width ", kConvWidth, ", got conv_state=",
                conv_state.size(2), ", weight=", weight.size(1));
    TORCH_CHECK(head_dim > 0 && num_key_heads > 0, "num_key_heads and head_dim must be positive");

    const int64_t key_dim = num_key_heads * head_dim;
    const int64_t value_dim = conv_dim - 2 * key_dim;
    TORCH_CHECK(value_dim > 0 && value_dim % head_dim == 0,
                "conv_dim ", conv_dim, " cannot be split into 2x", key_dim, " key channels plus whole value heads");
    // channel 区间边界必须落在 CTA 边界上，kernel 才不会在一个 CTA 里跨两块 buffer。
    TORCH_CHECK(key_dim % kThreads == 0,
                "key_dim ", key_dim, " must be a multiple of the channel tile ", kThreads);
    TORCH_CHECK(conv_dim <= std::numeric_limits<int>::max() && capacity <= std::numeric_limits<int>::max(),
                "conv_dim/capacity exceed the CUDA kernel index range");
    // history 与 taps 按 8 字节向量读写。contiguous 不蕴含 8 字节对齐：任意 storage
    // offset 的 view 也是 contiguous，所以这里按地址显式校验，而不是靠分配器的惯例。
    for (const auto &tensor : {std::cref(conv_state), std::cref(weight)}) {
        TORCH_CHECK((reinterpret_cast<uintptr_t>(tensor.get().data_ptr()) & 0x7) == 0,
                    "conv_state and weight must be 8-byte aligned for vectorized history access");
    }

    const at::cuda::CUDAGuard guard(projected_qkv.device());

    // 首次调用时核对编译产物在**首次调用所在设备**上真的接受 kThreads：架构不匹配或
    // 寄存器压力会把 maxThreadsPerBlock 压到 128 以下，直接 launch 只会得到一条没有
    // 上下文的 invalid configuration。顺带让 runtime 在这里就解析出 function handle——
    // 否则首次 `<<<>>>` 会走惰性路径，compute-sanitizer 会记一条 cuKernelGetFunction
    // CUDA_ERROR_INVALID_HANDLE（runtime 自行回退，访存与竞争检查均无告警）。
    // 函数内静态只初始化一次，异构多卡时第二张卡不会被复查；冻结工作点是 TP=1 + sm_89，
    // 且 extension 本身按 device 0 的 capability 编译，这里不额外做 per-device 缓存。
    static const bool launch_config_checked = [] {
        cudaFuncAttributes attributes{};
        C10_CUDA_CHECK(cudaFuncGetAttributes(&attributes, causal_conv_update_qkv_kernel));
        TORCH_CHECK(attributes.maxThreadsPerBlock >= kThreads,
                    "causal_conv_update_qkv 的 CTA 需要 ", kThreads, " 线程，但本设备上该 kernel 只允许 ",
                    attributes.maxThreadsPerBlock);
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

    const dim3 grid(static_cast<unsigned int>((conv_dim + kThreads - 1) / kThreads),
                    static_cast<unsigned int>(batch));
    auto stream = at::cuda::getCurrentCUDAStream();
    causal_conv_update_qkv_kernel<<<grid, kThreads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(projected_qkv.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16 *>(conv_state.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16 *>(weight.data_ptr<at::BFloat16>()),
        state_slots.data_ptr<int64_t>(), reinterpret_cast<__nv_bfloat16 *>(query.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16 *>(key.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16 *>(value.data_ptr<at::BFloat16>()), static_cast<int>(conv_dim),
        static_cast<int>(key_dim), static_cast<int>(capacity));
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {query, key, value};
}

}  // namespace nano_gdn
