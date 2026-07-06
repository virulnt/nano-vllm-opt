// FP16/BF16 分页 KV scatter 的 CUDA baseline.
//
// cache[slot[token],head,dim] = key/value[token,head,dim]. grid=(tokens,), 一个 CTA
// 用 grid-stride 搬运一个连续 head row. -1 padding 在读写前退出. 它不量化也不归约,
// 是 INT8/FP8 写核共用 slot 语义的 V1, 当前 stream 上异步执行.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>

namespace nano_kv_cache {
namespace {

constexpr int kThreads = 256;

// V1: 一个 CTA scatter 一个 token 的完整 KV 行, 不需要跨线程归约或同步.
// 它是量化写核共享的 slot 映射基线.
template <typename scalar_t>
__global__ void store_fp16_kernel(
    const scalar_t* __restrict__ key,       // [tokens, kv_heads, head_dim], token stride supplied
    const scalar_t* __restrict__ value,     // [tokens, kv_heads, head_dim], token stride supplied
    const int32_t* __restrict__ slot_mapping,  // [tokens]
    scalar_t* __restrict__ k_cache,         // contiguous [blocks, block_size, kv_heads, head_dim]
    scalar_t* __restrict__ v_cache,         // same layout
    int64_t key_stride_t,
    int64_t value_stride_t,
    int row_width) {
    // 阶段 1: 一个 CTA 拥有一个 token, padding 在修改 cache 前退出.
    const int token = blockIdx.x;
    const int32_t slot = slot_mapping[token];
    if (slot == -1) {
        return;
    }
    // 阶段 2: 保留独立输入 stride, 写入连续的目标分页行.
    const int64_t src_k = static_cast<int64_t>(token) * key_stride_t;
    const int64_t src_v = static_cast<int64_t>(token) * value_stride_t;
    const int64_t dst = static_cast<int64_t>(slot) * row_width;
    for (int offset = threadIdx.x; offset < row_width; offset += blockDim.x) {
        k_cache[dst + offset] = key[src_k + offset];
        v_cache[dst + offset] = value[src_v + offset];
    }
}

void check_store_fp16_inputs(const at::Tensor& key, const at::Tensor& value,
                             const at::Tensor& slot_mapping, const at::Tensor& k_cache,
                             const at::Tensor& v_cache) {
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
    TORCH_CHECK(key.stride(2) == 1 && key.stride(1) == key.size(2) &&
                    value.stride(2) == 1 && value.stride(1) == value.size(2),
                "key/value token rows must have contiguous [kv_heads, head_dim] layout");
    TORCH_CHECK(k_cache.is_contiguous() && v_cache.is_contiguous(),
                "operators.kv_cache.cuda.store_fp16 requires contiguous caches");
    TORCH_CHECK(slot_mapping.scalar_type() == at::kInt && slot_mapping.dim() == 1 &&
                    slot_mapping.numel() == key.size(0),
                "slot_mapping must be int32 [tokens]");
}

}  // namespace

/// \brief Scatter FP16/BF16 K/V [tokens,kv_heads,head_dim] to contiguous paged caches by slot.
/// \param key/value CUDA FP16/BF16 with contiguous per-token [kv_heads,head_dim] rows.
/// \param slot_mapping CUDA int32 [tokens]; -1 is padding and leaves cache untouched.
/// \param k_cache/v_cache contiguous [blocks,block_size,kv_heads,head_dim], mutated in place.
/// \throws Input device, dtype, shape, layout, or slot mapping violations.
void store_fp16_cuda(const at::Tensor& key, const at::Tensor& value, const at::Tensor& slot_mapping,
                     at::Tensor& k_cache, at::Tensor& v_cache) {
    const at::cuda::CUDAGuard guard(key.device());
    check_store_fp16_inputs(key, value, slot_mapping, k_cache, v_cache);
    if (key.size(0) == 0) {
        return;
    }
    const int row_width = static_cast<int>(key.size(1) * key.size(2));
    const auto stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_SWITCH(key.scalar_type(), "store_fp16_cuda", AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES([&] {
        store_fp16_kernel<scalar_t><<<key.size(0), kThreads, 0, stream>>>(
            key.data_ptr<scalar_t>(), value.data_ptr<scalar_t>(), slot_mapping.data_ptr<int32_t>(),
            k_cache.data_ptr<scalar_t>(), v_cache.data_ptr<scalar_t>(), key.stride(0), value.stride(0), row_width);
    }));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace nano_kv_cache
