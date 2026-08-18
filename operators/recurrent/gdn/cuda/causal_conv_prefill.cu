// GDN packed 变长预填充卷积：只复用 decode 的 W=4 数值定义，不经过 FLA。
// 输出与 pool 写回分成两个同 stream 的 kernel，避免末尾 CTA 写回 history 时首部 CTA 仍在读取旧值。
// 支持 BF16、最后维连续的输入（允许投影的行步长）、int32/int64 边界与 int64 slot。
// _qkv 入口把输出直接拆成连续 Q/K/V，并可在写出前做 Q/K 的 L2 归一化：FlashInfer 预填充要求
// 连续 Q/K/V 且自带独立 normalize_qk，融合后省掉三次 .contiguous() 拷贝与一次 Q/K 读写。

#include "conv_update.cuh"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>
#include <cassert>
#include <cstdint>
#include <limits>

namespace nano_gdn {
namespace {
constexpr int kThreads = 128;
constexpr int kTimeTile = 16;
constexpr int kChannelVector = 4;
using conv_update::BF16x4;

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

// 复刻 FlashInfer 0.7.3 normalize_qk（D=128、BF16）的归约次序，使融合结果与独立 kernel 逐位一致：
// 它用 16 个 lane 各顺序累加 8 个元素（ss = ss + r*r），再按 8/4/2/1 蝶形归约，最后
// BF16(r * rsqrt(ss + 1e-6))。这里一个 warp 覆盖一个 head，lane j 持 4 个元素；奇 lane 接着
// 偶 lane 的部分和继续累加，即得到对方 lane j/2 的同序部分和，再在奇 lane 间按 16/8/4/2 蝶形归约。
// 浮点加法可交换，所以对称蝶形的每对加数与对方一致。调用方保证整个 warp 同在 Q 或 K 区间。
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

// CTA 独占时间 tile 与连续 channel；对齐输入每线程 4 个 channel，以 8 字节访问 x/y。
// 向量路径每 CTA 一个 token，避免串行时间循环限制小 batch 的并行度；非对齐输入走
// Vector=1 的 16-token 滑窗路径，摊薄 metadata 与历史读取。channel 放在 grid.x，
// 相邻 CTA 覆盖相邻地址。tile 间不共享结果；pool 写回仍由后续 kernel 执行。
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
