// 将原精度 FP16/BF16 K/V scatter 到分页 payload。
// 每 CTA 写一个 token 的连续 [kv_heads, head_dim] 行，slot=-1 不写。
// 仅接受同卡 FP16/BF16、连续 payload layout 与 INT32 slot mapping；不支持的输入显式拒绝。
// 驱逐分数页由 operators/kv_scoring/cuda/store_fp16_score.cu 独立归约，本文件不再携带 score 参数。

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
    // 阶段 1: padding 不得修改 payload。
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

void check_store_fp16_inputs(const at::Tensor &key, const at::Tensor &value, const at::Tensor &slot_mapping,
                             const at::Tensor &k_cache, const at::Tensor &v_cache) {
    TORCH_CHECK(key.is_cuda() && value.is_cuda() && slot_mapping.is_cuda() && k_cache.is_cuda() && v_cache.is_cuda(),
                "operators.kv.cuda.store_fp16 requires CUDA tensors");
    TORCH_CHECK(key.device() == value.device() && key.device() == slot_mapping.device() &&
                    key.device() == k_cache.device() && key.device() == v_cache.device(),
                "operators.kv.cuda.store_fp16 requires all tensors on one CUDA device");
    TORCH_CHECK(key.scalar_type() == at::kHalf || key.scalar_type() == at::kBFloat16,
                "operators.kv.cuda.store_fp16 only supports fp16/bf16 key/value");
    TORCH_CHECK(value.scalar_type() == key.scalar_type() && k_cache.scalar_type() == key.scalar_type() &&
                    v_cache.scalar_type() == key.scalar_type(),
                "operators.kv.cuda.store_fp16 requires key/value/cache to share dtype");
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
                "operators.kv.cuda.store_fp16 requires contiguous caches");
    // kernel 按元素序索引 slot_mapping（不接受 stride），非连续视图会取到相邻 token 的槽位。
    TORCH_CHECK(slot_mapping.scalar_type() == at::kInt && slot_mapping.dim() == 1 &&
                    slot_mapping.numel() == key.size(0) && slot_mapping.is_contiguous(),
                "slot_mapping must be contiguous int32 [tokens]");
}

}  // namespace

/// \brief 在当前 CUDA stream 将 FP16/BF16 K/V scatter 到连续分页 payload。
/// \param key/value 同卡 CUDA [tokens, kv_heads, head_dim] FP16/BF16，head_dim 连续。
/// \param slot_mapping 同卡 CUDA int32 [tokens]，-1 不写。
/// \param k_cache/v_cache 同卡连续 [blocks, block_size, kv_heads, head_dim]，原地修改。
/// \throws 输入的 device、dtype、shape 或 stride 不合法时 TORCH_CHECK；不切换 backend。
void store_fp16_cuda(const at::Tensor &key, const at::Tensor &value, const at::Tensor &slot_mapping,
                     at::Tensor &k_cache, at::Tensor &v_cache) {
    const at::cuda::CUDAGuard guard(key.device());
    check_store_fp16_inputs(key, value, slot_mapping, k_cache, v_cache);
    if (key.size(0) == 0) return;
    const int row_width = static_cast<int>(key.size(1) * key.size(2));
    const auto stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_SWITCH(
        key.scalar_type(), "store_fp16_cuda", AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES([&] {
            store_fp16_kernel<scalar_t><<<key.size(0), kThreads, 0, stream>>>(
                key.data_ptr<scalar_t>(), value.data_ptr<scalar_t>(), slot_mapping.data_ptr<int32_t>(),
                k_cache.data_ptr<scalar_t>(), v_cache.data_ptr<scalar_t>(), key.stride(0), value.stride(0), row_width);
        }));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace nano_kv_cache
