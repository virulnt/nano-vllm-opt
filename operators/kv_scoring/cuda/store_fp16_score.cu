// 原精度 FP16/BF16 K/V 的 PagedEviction 驱逐分数归约：‖V‖₂/(‖K‖₂+ε)，按 (token, kv_head) 写入 FP32 分数页。
// 每 CTA 归约一个 (token, kv_head)，与 kv/cuda 的 payload scatter 共用 slot/head 索引，但读的是写入前的 K/V，
// 因此与 scatter 的先后顺序无关；layer 0 覆盖、后续层饱和累加，slot=-1 不写。
// 量化路径（INT8/FP8/fused QK）的分数在各自 store kernel 内融合归约，不经过本文件。

// block_reduce / score_ratio / atomic_add_score 与 kv/cuda 的量化 store kernel 共用同一实现（include path 指向 operators/kv/cuda）。
#include "kv_quant_policy.cuh"
#include "reduce.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>
#include <torch/types.h>

namespace nano_kv_scoring {
namespace {

using nano_kv_cache::absmax_with_nonfinite;
using nano_kv_cache::atomic_add_score;
using nano_kv_cache::block_reduce;
using nano_kv_cache::kMaxWarps;
using nano_kv_cache::MaxOp;
using nano_kv_cache::score_ratio;
using nano_kv_cache::SumOp;

constexpr int kThreads = 256;

// score 归约：每个 CTA 负责一个 (token, KV head)，所有线程共同到达 block_reduce 的同步点。
// FP32 absmax 归一避免有限 BF16 极值在范数比中溢出；非有限向量贡献 0，与量化写核同口径。
template <typename scalar_t, bool IsFirstLayer>
__global__ void store_fp16_score_kernel(const scalar_t *__restrict__ key, const scalar_t *__restrict__ value,
                                        const int32_t *__restrict__ slot_mapping, float *__restrict__ score_sum,
                                        int num_kv_heads, int head_dim, int64_t key_stride_t, int64_t key_stride_h,
                                        int64_t value_stride_t, int64_t value_stride_h, float score_eps) {
    __shared__ float scratch[kMaxWarps];
    const int token = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int32_t slot = slot_mapping[token];
    if (slot == -1) return;

    // 阶段 1: 读取一个 KV head，并以 +Inf 哨兵使 NaN/Inf 不能被 fmaxf 忽略。
    const scalar_t *key_row =
        key + static_cast<int64_t>(token) * key_stride_t + static_cast<int64_t>(kv_head) * key_stride_h;
    const scalar_t *value_row =
        value + static_cast<int64_t>(token) * value_stride_t + static_cast<int64_t>(kv_head) * value_stride_h;
    float key_absmax = 0.0f;
    float value_absmax = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        const float key_value = static_cast<float>(key_row[d]);
        const float value_value = static_cast<float>(value_row[d]);
        key_absmax = absmax_with_nonfinite(key_absmax, key_value);
        value_absmax = absmax_with_nonfinite(value_absmax, value_value);
    }
    // 阶段 2: block_reduce 内部同步，保证各 warp 的 absmax 对全 CTA 可见。
    key_absmax = block_reduce(key_absmax, 0.0f, scratch, MaxOp{});
    value_absmax = block_reduce(value_absmax, 0.0f, scratch, MaxOp{});

    float key_sumsq = 0.0f;
    float value_sumsq = 0.0f;
    const bool valid = isfinite(key_absmax) && isfinite(value_absmax);
    if (valid) {
        const float key_divisor = key_absmax > 0.0f ? key_absmax : 1.0f;
        const float value_divisor = value_absmax > 0.0f ? value_absmax : 1.0f;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            const float key_scaled = static_cast<float>(key_row[d]) / key_divisor;
            const float value_scaled = static_cast<float>(value_row[d]) / value_divisor;
            key_sumsq += key_scaled * key_scaled;
            value_sumsq += value_scaled * value_scaled;
        }
    }
    // 阶段 3: 同一 shared scratch 复用为平方和归约；内部同步已隔开上一次读写。
    key_sumsq = block_reduce(key_sumsq, 0.0f, scratch, SumOp{});
    value_sumsq = block_reduce(value_sumsq, 0.0f, scratch, SumOp{});
    if (threadIdx.x == 0) {
        const float score =
            valid ? score_ratio(key_absmax, value_absmax, sqrtf(key_sumsq), sqrtf(value_sumsq), score_eps) : 0.0f;
        const int64_t score_index = static_cast<int64_t>(slot) * num_kv_heads + kv_head;
        if constexpr (IsFirstLayer) {
            score_sum[score_index] = score;
        } else {
            atomic_add_score(&score_sum[score_index], score);
        }
    }
}

void check_score_inputs(const at::Tensor &key, const at::Tensor &value, const at::Tensor &slot_mapping,
                        const at::Tensor &score_sum) {
    TORCH_CHECK(key.is_cuda() && value.is_cuda() && slot_mapping.is_cuda() && score_sum.is_cuda(),
                "operators.kv_scoring.cuda.store_fp16_score requires CUDA tensors");
    TORCH_CHECK(key.device() == value.device() && key.device() == slot_mapping.device() &&
                    key.device() == score_sum.device(),
                "operators.kv_scoring.cuda.store_fp16_score requires all tensors on one CUDA device");
    TORCH_CHECK(key.scalar_type() == at::kHalf || key.scalar_type() == at::kBFloat16,
                "operators.kv_scoring.cuda.store_fp16_score only supports fp16/bf16 key/value");
    TORCH_CHECK(value.scalar_type() == key.scalar_type(), "key/value must share dtype");
    TORCH_CHECK(key.dim() == 3 && value.sizes() == key.sizes(),
                "key/value must share [tokens, kv_heads, head_dim] shape");
    TORCH_CHECK(key.stride(2) == 1 && value.stride(2) == 1, "key/value head_dim must be contiguous");
    // kernel 按元素序索引 slot_mapping（不接受 stride），非连续视图会取到相邻 token 的槽位。
    TORCH_CHECK(slot_mapping.scalar_type() == at::kInt && slot_mapping.dim() == 1 &&
                    slot_mapping.numel() == key.size(0) && slot_mapping.is_contiguous(),
                "slot_mapping must be contiguous int32 [tokens]");
    TORCH_CHECK(score_sum.scalar_type() == at::kFloat && score_sum.is_contiguous() && score_sum.dim() == 3 &&
                    score_sum.size(2) == key.size(1),
                "score_sum must be contiguous float32 [blocks, block_size, kv_heads]");
}

}  // namespace

/// \brief 在当前 CUDA stream 按 (token, kv_head) 归约写入前 K/V 的驱逐分数到 FP32 分数页。
/// \param key/value 同卡 CUDA [tokens, kv_heads, head_dim] FP16/BF16，head_dim 连续。
/// \param slot_mapping 同卡 CUDA int32 [tokens]，-1 不写。
/// \param score_sum 同卡连续 FP32 [blocks, block_size, kv_heads]，layer 0 覆盖、其余层累加。
/// \throws 输入的 device、dtype、shape、stride 或 score layout 不合法时 TORCH_CHECK。
void store_fp16_score_cuda(const at::Tensor &key, const at::Tensor &value, const at::Tensor &slot_mapping,
                           at::Tensor &score_sum, double score_eps, bool is_first_layer) {
    const at::cuda::CUDAGuard guard(key.device());
    check_score_inputs(key, value, slot_mapping, score_sum);
    if (key.size(0) == 0) return;
    const dim3 grid(key.size(0), key.size(1));
    const auto stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_SWITCH(
        key.scalar_type(), "store_fp16_score_cuda", AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES([&] {
            if (is_first_layer) {
                store_fp16_score_kernel<scalar_t, true><<<grid, kThreads, 0, stream>>>(
                    key.data_ptr<scalar_t>(), value.data_ptr<scalar_t>(), slot_mapping.data_ptr<int32_t>(),
                    score_sum.data_ptr<float>(), key.size(1), key.size(2), key.stride(0), key.stride(1),
                    value.stride(0), value.stride(1), static_cast<float>(score_eps));
            } else {
                store_fp16_score_kernel<scalar_t, false><<<grid, kThreads, 0, stream>>>(
                    key.data_ptr<scalar_t>(), value.data_ptr<scalar_t>(), slot_mapping.data_ptr<int32_t>(),
                    score_sum.data_ptr<float>(), key.size(1), key.size(2), key.stride(0), key.stride(1),
                    value.stride(0), value.stride(1), static_cast<float>(score_eps));
            }
        }));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace nano_kv_scoring

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "nano-vllm-opt PagedEviction score reduction for full-precision KV";
    m.def("store_fp16_score", &nano_kv_scoring::store_fp16_score_cuda, py::arg("key"), py::arg("value"),
          py::arg("slot_mapping"), py::arg("score_sum"), py::arg("score_eps"), py::arg("is_first_layer") = true);
}
