// Qwen3.5 GDN packed decode frontend：
//
//   projected [q|k|v]
//          |
//          v
//   state slot + W=4 conv
//          |
//      conv + SiLU
//          |
//          v
//   原地写回 projected
//          |
//          v
//      decode core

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

// 一个 channel 的 conv/移位/SiLU：阶段 1 kernel 与 packed 变体共用同一段代码，逐位一致由此保证，
// 不靠两份手抄。state_row 读后写回；调用方保证同一线程独占该行。
__device__ __forceinline__ __nv_bfloat16 conv_update_channel(BF16x4 *state_row, const BF16x4 &taps,
                                                             __nv_bfloat16 current) {
    // history 与 taps 一次性进寄存器；后续只在寄存器上算，state 只读写一次。
    const BF16x4 history = *state_row;
    // valid depthwise 卷积只覆盖 [s1, s2, s3, x]——s0 属于上一个 token 的窗口。
    float accumulator = __bfloat162float(history.v[1]) * __bfloat162float(taps.v[0]);
    accumulator = fmaf(__bfloat162float(history.v[2]), __bfloat162float(taps.v[1]), accumulator);
    accumulator = fmaf(__bfloat162float(history.v[3]), __bfloat162float(taps.v[2]), accumulator);
    accumulator = fmaf(__bfloat162float(current), __bfloat162float(taps.v[3]), accumulator);
    // 移位后的 history 写回同一行。读已完成，同一线程独占该行，无需同步。
    BF16x4 next;
    next.v[0] = history.v[1];
    next.v[1] = history.v[2];
    next.v[2] = history.v[3];
    next.v[3] = current;
    *state_row = next;
    // 先舍回 BF16 再做 SiLU——生产链路的 conv1d 输出正是先落到 BF16 才进激活，
    // 直接把未舍入的 FP32 交给 SiLU 会系统性偏离 oracle。SiLU 写成「乘 sigmoid 的倒数」，
    // 与 PyTorch 的 opmath 形式一致。
    const float convolved = __bfloat162float(__float2bfloat16(accumulator));
    return __float2bfloat16(convolved * (1.0f / (1.0f + expf(-convolved))));
}

// slot-aware conv/SiLU/QKV producer。
// 线程映射：blockIdx.y = 序列，blockIdx.x * kThreads + threadIdx.x = channel；每线程独占一个
// channel，因此不同 CTA 的写区间互不重叠，不需要 atomics 或跨 CTA 同步。channel 区间
// [0, key_dim) / [key_dim, 2*key_dim) / [2*key_dim, C) 分别落到 Q/K/V；key_dim 是 kThreads 的
// 整数倍（wrapper 已校验），所以同一个 CTA 只写一块 buffer，没有分支发散。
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
    // 非法 slot 必须显式失败：把它当成可忽略的 padding 会静默改写别的请求的 state。
    // 构建时传入 -UNDEBUG，保证该断言不会被优化掉（越界用例在独立进程中运行）。
    assert(slot >= 0 && slot < capacity && "GDN state slot 越界");

    // 阶段 1: helper 完成 history 读、卷积、移位写回与 SiLU。
    BF16x4 *const state_row = reinterpret_cast<BF16x4 *>(conv_state) + slot * static_cast<int64_t>(conv_dim) + channel;
    const BF16x4 taps = *(reinterpret_cast<const BF16x4 *>(weight) + channel);
    const __nv_bfloat16 output =
        conv_update_channel(state_row, taps, projected[sequence * projected_row_stride + channel]);

    // 阶段 2: 按 channel 区间落到三块独立连续 buffer，FLA 入口因此不需要 contiguous copy。
    if (channel < key_dim) {
        query[sequence * static_cast<int64_t>(key_dim) + channel] = output;
    } else if (channel < 2 * key_dim) {
        key[sequence * static_cast<int64_t>(key_dim) + (channel - key_dim)] = output;
    } else {
        const int value_dim = conv_dim - 2 * key_dim;
        value[sequence * static_cast<int64_t>(value_dim) + (channel - 2 * key_dim)] = output;
    }
}

// packed 变体：SiLU 结果原地覆盖 projected 的同一元素。每线程先把 current 读进寄存器再写，
// channel 间无依赖，原地安全；输出布局与输入相同 [B, C]，供 decode core 按 stride 直接寻址。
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
    const int64_t sequence = blockIdx.y;
    const int64_t slot = state_slots[sequence];
    assert(slot >= 0 && slot < capacity && "GDN state slot 越界");
    BF16x4 *const state_row = reinterpret_cast<BF16x4 *>(conv_state) + slot * static_cast<int64_t>(conv_dim) + channel;
    const BF16x4 taps = *(reinterpret_cast<const BF16x4 *>(weight) + channel);
    __nv_bfloat16 *const element = projected + sequence * projected_row_stride + channel;
    *element = conv_update_channel(state_row, taps, *element);
}

// 投机验证的逐位置变体：一条序列的 T_b 个 token（行 [cu[b], cu[b+1])）按时间顺序推进同一段寄存器 history，
// 第 t 个 token 之后的 history 写进 out_slots[b, t] 的行；初始 history 从 state_slots[b] 读，
// 只读不写（除非它恰好也是某个 out_slots）。逐 token 调用同一个 conv_update_channel，
// 所以与「T 次单 token packed 调用」逐位一致。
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
    const int64_t sequence = blockIdx.y;
    const int64_t slot = state_slots[sequence];
    assert(slot >= 0 && slot < capacity && "GDN state slot 越界");
    BF16x4 history = *(reinterpret_cast<const BF16x4 *>(conv_state) + slot * static_cast<int64_t>(conv_dim) + channel);
    const BF16x4 taps = *(reinterpret_cast<const BF16x4 *>(weight) + channel);
    const int64_t row_begin = verify_cu[sequence];
    const int num_tokens = static_cast<int>(verify_cu[sequence + 1] - row_begin);
    assert(num_tokens >= 1 && num_tokens <= max_tokens && "投机验证行数越界");
    for (int t = 0; t < num_tokens; ++t) {
        const int64_t row = row_begin + t;
        const int64_t out_slot = out_slots[sequence * max_tokens + t];
        assert(out_slot >= 0 && out_slot < capacity && "GDN 投机状态槽越界");
        __nv_bfloat16 *const element = projected + row * projected_row_stride + channel;
        *element = conv_update_channel(&history, taps, *element);
        *(reinterpret_cast<BF16x4 *>(conv_state) + out_slot * static_cast<int64_t>(conv_dim) + channel) = history;
    }
}

// projected_qkv 的行步长：最后维必须连续，行步长可以大于 C——它通常是 in_proj_qkvz 输出
// [B, C + value_dim] 的前 C 列视图（qkvz 合并 GEMM 的输出，不为 conv 单独 contiguous）。B<=1 时
// stride(0) 不参与寻址，按 C 取。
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

// 两个 wrapper 共用的契约校验：dtype、维度、连续性、channel 计数、conv 宽度、索引范围与
// 8 字节对齐。projected_qkv 只要求最后维连续（行步长见 projected_row_stride），其余张量
// contiguous。head 几何只有拆分变体需要，留在各自 wrapper。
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
    // history 与 taps 按 8 字节向量读写。contiguous 不蕴含 8 字节对齐：任意 storage
    // offset 的 view 也是 contiguous，所以这里按地址显式校验，而不是靠分配器的惯例。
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
/// \param state_slots [B] int64 CUDA contiguous，必须互异且落在 [0, capacity)。唯一性由请求
///        所有权与批次构建保证（见 ModelRunner._hybrid_state_slots），此处不做 GPU 侧去重
///        检测——那需要 host 同步；越界由 device assert 拦截。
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
/// \return projected_qkv 本身（同一 storage、同一 data_ptr）。
///
/// 数值、conv state 更新与 slot 契约和拆分变体逐位一致（同一 device helper）；区别只是输出保持
/// packed [B, C]，供 gdn_decode_core 按 stride 直接寻址。B=0 不 launch、不写 state。
at::Tensor causal_conv_update_packed_cuda(const at::Tensor &projected_qkv, const at::Tensor &conv_state,
                                          const at::Tensor &weight, const at::Tensor &state_slots) {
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
    causal_conv_update_packed_kernel<<<grid, kThreads, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16 *>(projected_qkv.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16 *>(conv_state.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16 *>(weight.data_ptr<at::BFloat16>()), state_slots.data_ptr<int64_t>(),
        static_cast<int>(conv_dim), projected_row_stride("causal_conv_update_packed", projected_qkv),
        static_cast<int>(capacity));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return projected_qkv;
}

/// \brief 投机验证的逐位置 conv 更新：每条序列 T_b 个 token 顺序推进，逐位置写 conv 槽。
/// \param projected_qkv [N, C] BF16，序列 b 占行 [verify_cu[b], verify_cu[b+1])；原地覆盖为
///        conv+SiLU 输出，最后维连续、行步长可大于 C。
/// \param state_slots [B] int64，初始 history 所在槽，只读。
/// \param out_slots [B, T_max] int64 contiguous，第 t 个 token 之后的 history 写到 out_slots[b, t]。
/// \param verify_cu [B+1] int64 device，行区间前缀和，1 <= T_b <= T_max。
/// \return projected_qkv 本身。
at::Tensor causal_conv_update_packed_multi_cuda(const at::Tensor &projected_qkv, const at::Tensor &conv_state,
                                                const at::Tensor &weight, const at::Tensor &state_slots,
                                                const at::Tensor &out_slots, const at::Tensor &verify_cu) {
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
    causal_conv_update_packed_multi_kernel<<<grid, kThreads, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16 *>(projected_qkv.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16 *>(conv_state.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16 *>(weight.data_ptr<at::BFloat16>()), state_slots.data_ptr<int64_t>(),
        out_slots.data_ptr<int64_t>(), verify_cu.data_ptr<int64_t>(), static_cast<int>(tokens),
        static_cast<int>(conv_dim),
        projected_row_stride("causal_conv_update_packed_multi", projected_qkv), static_cast<int>(conv_state.size(0)));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return projected_qkv;
}

}  // namespace nano_gdn
