// 将原精度 FP16/BF16 K/V scatter 到分页 payload，并可更新 PagedEviction FP32 分数页。
// payload grid 每 CTA 写一个 token 的连续 [kv_heads, head_dim] 行；score grid 每 CTA 归约一个 (token, kv_head)，共用 slot/head 索引。
// 分数以 FP32 归约，layer 0 覆盖、后续层饱和累加，slot=-1 不写任何页。
// 仅接受同卡 FP16/BF16、指定连续 payload/score layout 与 INT32 slot mapping；不支持的输入显式拒绝。

#include "reduce.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>

namespace nano_kv_cache {
namespace {

constexpr int kThreads = 256;

// 标量 scatter：每个 CTA 负责一个 token 的连续 [kv_heads, head_dim] 行；不量化也不归约，
// 因而沿用原精度 payload 的 layout 与当前 stream 语义。
template <typename scalar_t>
__global__ void store_fp16_kernel(const scalar_t *__restrict__ key, const scalar_t *__restrict__ value,
                                  const int32_t *__restrict__ slot_mapping, scalar_t *__restrict__ k_cache,
                                  scalar_t *__restrict__ v_cache, int64_t key_stride_t, int64_t value_stride_t,
                                  int row_width) {
    // 阶段 1: padding 不得修改 payload 或其同生命周期的分数页。
    const int token = blockIdx.x;
    const int32_t slot = slot_mapping[token];
    if (slot == -1) return;
    // 阶段 2: 保留输入 token stride，写入物理 slot 的连续行。
    const int64_t src_k = static_cast<int64_t>(token) * key_stride_t;
    const int64_t src_v = static_cast<int64_t>(token) * value_stride_t;
    const int64_t dst = static_cast<int64_t>(slot) * row_width;
    for (int offset = threadIdx.x; offset < row_width; offset += blockDim.x) {
        k_cache[dst + offset] = key[src_k + offset];
        v_cache[dst + offset] = value[src_v + offset];
    }
}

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
        key_absmax = isfinite(key_value) ? fmaxf(key_absmax, fabsf(key_value)) : HUGE_VALF;
        value_absmax = isfinite(value_value) ? fmaxf(value_absmax, fabsf(value_value)) : HUGE_VALF;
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

void check_store_fp16_inputs(const at::Tensor &key, const at::Tensor &value, const at::Tensor &slot_mapping,
                             const at::Tensor &k_cache, const at::Tensor &v_cache,
                             const c10::optional<at::Tensor> &score_sum) {
    TORCH_CHECK(key.is_cuda() && value.is_cuda() && slot_mapping.is_cuda() && k_cache.is_cuda() && v_cache.is_cuda(),
                "operators.kv_cache.cuda.store_fp16 requires CUDA tensors");
    TORCH_CHECK(key.device() == value.device() && key.device() == slot_mapping.device() &&
                    key.device() == k_cache.device() && key.device() == v_cache.device(),
                "operators.kv_cache.cuda.store_fp16 requires all tensors on one CUDA device");
    TORCH_CHECK(key.scalar_type() == at::kHalf || key.scalar_type() == at::kBFloat16,
                "operators.kv_cache.cuda.store_fp16 only supports fp16/bf16 key/value");
    TORCH_CHECK(value.scalar_type() == key.scalar_type() && k_cache.scalar_type() == key.scalar_type() &&
                    v_cache.scalar_type() == key.scalar_type(),
                "operators.kv_cache.cuda.store_fp16 requires key/value/cache to share dtype");
    TORCH_CHECK(key.dim() == 3 && value.sizes() == key.sizes(),
                "key/value must share [tokens, kv_heads, head_dim] shape");
    TORCH_CHECK(k_cache.dim() == 4 && v_cache.sizes() == k_cache.sizes(),
                "k_cache/v_cache must share [blocks, block_size, kv_heads, head_dim] shape");
    TORCH_CHECK(k_cache.size(2) == key.size(1) && k_cache.size(3) == key.size(2),
                "cache kv_heads/head_dim must match key/value");
    TORCH_CHECK(
        key.stride(2) == 1 && key.stride(1) == key.size(2) && value.stride(2) == 1 && value.stride(1) == value.size(2),
        "key/value token rows must have contiguous [kv_heads, head_dim] layout");
    TORCH_CHECK(k_cache.is_contiguous() && v_cache.is_contiguous(),
                "operators.kv_cache.cuda.store_fp16 requires contiguous caches");
    // kernel 按元素序索引 slot_mapping（不接受 stride），非连续视图会取到相邻 token 的槽位。
    TORCH_CHECK(slot_mapping.scalar_type() == at::kInt && slot_mapping.dim() == 1 &&
                    slot_mapping.numel() == key.size(0) && slot_mapping.is_contiguous(),
                "slot_mapping must be contiguous int32 [tokens]");
    if (score_sum.has_value()) {
        const auto &score = score_sum.value();
        TORCH_CHECK(score.is_cuda() && score.device() == key.device() && score.scalar_type() == at::kFloat &&
                        score.is_contiguous() && score.dim() == 3 && score.size(0) == k_cache.size(0) &&
                        score.size(1) == k_cache.size(1) && score.size(2) == k_cache.size(2),
                    "score_sum must be contiguous float32 [blocks, block_size, kv_heads] on key.device");
    }
}

}  // namespace

/// \brief 在当前 CUDA stream 将 FP16/BF16 K/V scatter 到连续分页 payload，并可原地更新 FP32 分数页。
/// \param key/value 同卡 CUDA [tokens, kv_heads, head_dim] FP16/BF16，head_dim 连续。
/// \param slot_mapping 同卡 CUDA int32 [tokens]，-1 不写 payload 或 score。
/// \param k_cache/v_cache 同卡连续 [blocks, block_size, kv_heads, head_dim]，原地修改。
/// \param score_sum 可选同卡连续 FP32 [blocks, block_size, kv_heads]，layer 0 覆盖、其余层累加。
/// \throws 输入的 device、dtype、shape、stride 或 score layout 不合法时 TORCH_CHECK；不切换 backend。
void store_fp16_cuda(const at::Tensor &key, const at::Tensor &value, const at::Tensor &slot_mapping,
                     at::Tensor &k_cache, at::Tensor &v_cache, const c10::optional<at::Tensor> &score_sum,
                     double score_eps, bool is_first_layer) {
    const at::cuda::CUDAGuard guard(key.device());
    check_store_fp16_inputs(key, value, slot_mapping, k_cache, v_cache, score_sum);
    if (key.size(0) == 0) return;
    const int row_width = static_cast<int>(key.size(1) * key.size(2));
    const auto stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_SWITCH(
        key.scalar_type(), "store_fp16_cuda", AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES([&] {
            store_fp16_kernel<scalar_t><<<key.size(0), kThreads, 0, stream>>>(
                key.data_ptr<scalar_t>(), value.data_ptr<scalar_t>(), slot_mapping.data_ptr<int32_t>(),
                k_cache.data_ptr<scalar_t>(), v_cache.data_ptr<scalar_t>(), key.stride(0), value.stride(0), row_width);
            if (score_sum.has_value()) {
                const dim3 grid(key.size(0), key.size(1));
                if (is_first_layer) {
                    store_fp16_score_kernel<scalar_t, true><<<grid, kThreads, 0, stream>>>(
                        key.data_ptr<scalar_t>(), value.data_ptr<scalar_t>(), slot_mapping.data_ptr<int32_t>(),
                        score_sum.value().data_ptr<float>(), key.size(1), key.size(2), key.stride(0), key.stride(1),
                        value.stride(0), value.stride(1), static_cast<float>(score_eps));
                } else {
                    store_fp16_score_kernel<scalar_t, false><<<grid, kThreads, 0, stream>>>(
                        key.data_ptr<scalar_t>(), value.data_ptr<scalar_t>(), slot_mapping.data_ptr<int32_t>(),
                        score_sum.value().data_ptr<float>(), key.size(1), key.size(2), key.stride(0), key.stride(1),
                        value.stride(0), value.stride(1), static_cast<float>(score_eps));
                }
            }
        }));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace nano_kv_cache
