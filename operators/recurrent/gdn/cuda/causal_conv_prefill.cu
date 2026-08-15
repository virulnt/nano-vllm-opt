// GDN packed 变长预填充卷积：只复用 decode 的 W=4 数值定义，不经过 FLA。
// 输出与 pool 写回分成两个同 stream 的 kernel，避免末尾 CTA 写回 history 时首部 CTA 仍在读取旧值。
// 支持 BF16、最后维连续的输入（允许投影的行步长）、int32/int64 边界与 int64 slot。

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

// CTA 独占时间 tile 与连续 channel；对齐输入每线程 4 个 channel，以 8 字节访问 x/y。
// 向量路径每 CTA 一个 token，避免串行时间循环限制小 batch 的并行度；非对齐输入走
// Vector=1 的 16-token 滑窗路径，摊薄 metadata 与历史读取。channel 放在 grid.x，
// 相邻 CTA 覆盖相邻地址。tile 间不共享结果；pool 写回仍由后续 kernel 执行。
template <typename Index, int Vector>
__global__ void causal_conv_prefill_output_kernel(
    const __nv_bfloat16* x, const BF16x4* weight, const Index* cu,
    const BF16x4* pool, const int64_t* slots, __nv_bfloat16* output,
    int64_t total, int channels, int sequences, int capacity, int64_t row_stride) {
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
        *reinterpret_cast<BF16Channels<Vector>*>(output + token * channels + channel) = result;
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

/// packed x [T,C] BF16 CUDA -> SiLU(BF16(FP32 conv)) 的 [T,C] BF16 连续输出。
/// weight [C,4] 连续且 8 字节对齐；cu_seqlens [N+1] int32/int64 连续，同设备、单调且覆盖 [0,T]。
/// 可选 pool [S,C,4] 连续 BF16、8 字节对齐，slots [N] 连续 int64，槽互异且在 [0,S)。
/// pool 与 slots 必须同时给出或同时为空；x 最后维连续且行步长 >= C，其余张量连续。
/// 当前 stream 上异步执行、可捕获 CUDA graph；仅 pool 中指定行被原地改写，不修改 x。
/// dtype/shape/device/layout 不合法在 host 报错，边界值与 slot 越界由 device assert 拦截。
at::Tensor causal_conv1d_prefill_varlen_cuda(
    const at::Tensor& x, const at::Tensor& weight, const at::Tensor& cu,
    const c10::optional<at::Tensor>& state, const c10::optional<at::Tensor>& slots) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2,
                "x must be CUDA BF16 [T,C]");
    TORCH_CHECK(weight.device() == x.device() && weight.scalar_type() == at::kBFloat16 &&
                weight.dim() == 2 && weight.size(0) == x.size(1) && weight.size(1) == 4 && weight.is_contiguous(),
                "weight must be contiguous BF16 [C,4] on x device");
    TORCH_CHECK(cu.device() == x.device() && cu.dim() == 1 && cu.numel() >= 1 && cu.is_contiguous() &&
                (cu.scalar_type() == at::kInt || cu.scalar_type() == at::kLong),
                "cu_seqlens must be contiguous int32/int64 [N+1] on x device");
    const int64_t total = x.size(0), channels = x.size(1), sequences = cu.numel() - 1;
    TORCH_CHECK(channels > 0 && channels <= std::numeric_limits<int>::max() && sequences <= 65535,
                "C must be positive int32 and N <= 65535");
    TORCH_CHECK((total <= 1 || x.stride(0) >= channels) && x.stride(1) == 1,
                "x must have contiguous channels and row stride >= C");
    TORCH_CHECK(sequences > 0 || total == 0, "nonempty x requires at least one sequence");
    TORCH_CHECK(state.has_value() == slots.has_value(), "conv_state and state_slots must be given together");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(weight.data_ptr()) % 8 == 0, "weight must be 8-byte aligned");
    BF16x4* pool = nullptr;
    const int64_t* slot_ptr = nullptr;
    int capacity = 0;
    if (state.has_value()) {
        const auto& p = *state;
        const auto& s = *slots;
        TORCH_CHECK(p.device() == x.device() && p.scalar_type() == at::kBFloat16 && p.dim() == 3 &&
                    p.size(1) == channels && p.size(2) == 4 && p.is_contiguous(),
                    "conv_state must be contiguous BF16 [S,C,4] on x device");
        TORCH_CHECK((p.size(0) > 0 || sequences == 0) && p.size(0) <= std::numeric_limits<int>::max() &&
                    reinterpret_cast<uintptr_t>(p.data_ptr()) % 8 == 0, "invalid conv_state capacity/alignment");
        TORCH_CHECK(s.device() == x.device() && s.scalar_type() == at::kLong && s.dim() == 1 &&
                    s.numel() == sequences && s.is_contiguous(), "state_slots must be contiguous int64 [N] on x device");
        pool = reinterpret_cast<BF16x4*>(p.data_ptr<at::BFloat16>());
        slot_ptr = s.data_ptr<int64_t>();
        capacity = static_cast<int>(p.size(0));
    }
    const at::cuda::CUDAGuard guard(x.device());
    auto output = at::empty({total, channels}, x.options());
    if (sequences == 0) return output;
    const auto* input = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
    const auto* taps = reinterpret_cast<const BF16x4*>(weight.data_ptr<at::BFloat16>());
    auto* out = reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>());
    const int64_t row_stride = total <= 1 ? channels : x.stride(0);
    const auto stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_INTEGRAL_TYPES(cu.scalar_type(), "causal_conv1d_prefill_varlen", [&] {
        if (total) {
            const bool vectorized = channels % 8 == 0 && row_stride % 8 == 0 &&
                                    reinterpret_cast<uintptr_t>(input) % 16 == 0;
            const int64_t time_tiles = vectorized ? total : (total + kTimeTile - 1) / kTimeTile;
            const int64_t grid_y = time_tiles < 65535 ? time_tiles : 65535;
            if (vectorized) {
                const dim3 grid((channels + kThreads * kChannelVector - 1) / (kThreads * kChannelVector),
                                grid_y, (time_tiles + grid_y - 1) / grid_y);
                causal_conv_prefill_output_kernel<scalar_t, kChannelVector><<<grid, kThreads, 0, stream>>>(
                    input, taps, cu.data_ptr<scalar_t>(), pool, slot_ptr, out,
                    total, channels, sequences, capacity, row_stride);
            } else {
                const dim3 grid((channels + kThreads - 1) / kThreads, grid_y,
                                (time_tiles + grid_y - 1) / grid_y);
                causal_conv_prefill_output_kernel<scalar_t, 1><<<grid, kThreads, 0, stream>>>(
                    input, taps, cu.data_ptr<scalar_t>(), pool, slot_ptr, out,
                    total, channels, sequences, capacity, row_stride);
            }
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        if (pool) {
            const dim3 grid((channels + kThreads - 1) / kThreads, sequences);
            causal_conv_prefill_state_kernel<scalar_t><<<grid, kThreads, 0, stream>>>(
                input, cu.data_ptr<scalar_t>(), pool, slot_ptr, total, channels, capacity, row_stride);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
    });
    return output;
}
}  // namespace nano_gdn
