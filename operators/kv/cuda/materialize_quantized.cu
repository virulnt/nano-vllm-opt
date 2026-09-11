// 将 scale-only 量化分页 KV 物化为连续 FP16/BF16 K/V：flash-attn 分页 prefill 的输入，也用于独立检查 block-table 回读。
// 一维 grid 每线程处理一个输出 [row, token, kv_head, head_dim] 元素；payload 与 FP32 scale 按同一物理页索引，-1 映射页 0。
// 在寄存器以 FP32 反量化；仅接受同卡连续 INT8/E4M3FN payload、FP32 scale、INT32 table 与 FP16/BF16 输出，其余输入显式拒绝。

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp8.h>
#include <torch/types.h>

#include <tuple>
#include <vector>

namespace nano_kv_cache {
namespace {
constexpr int kMaterializeThreads = 256;

static_assert(sizeof(c10::Float8_e4m3fn) == sizeof(__nv_fp8_e4m3), "E4M3FN ABI must be one byte");

// 每线程反量化一个分页 KV 元素，用同一物理页读取 payload 与 scale。
// 该基线不缓存 scale，用于独立检查 block_table 回读语义。
template <typename payload_t, typename out_t>
__global__ void materialize_kernel(const payload_t *__restrict__ k_src, const payload_t *__restrict__ v_src,
                                   const float *__restrict__ ks, const float *__restrict__ vs,
                                   const int32_t *__restrict__ table, out_t *__restrict__ k_dst,
                                   out_t *__restrict__ v_dst, int64_t total, int block_size, int kv_heads,
                                   int head_dim) {
    const int64_t payload_block = int64_t(block_size) * kv_heads * head_dim;
    const int64_t scale_block = int64_t(block_size) * kv_heads;
    for (int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; index < total;
         index += int64_t(blockDim.x) * gridDim.x) {
        // 阶段 1: 从线性输出索引还原逻辑表行和页内位置.
        const int64_t row = index / payload_block;
        const int64_t in_block = index - row * payload_block;
        const int64_t token_head = in_block / head_dim;
        // 阶段 2: payload 与 scale 必须索引同一物理页, -1 padding 映射页 0.
        const int32_t src_block = max(table[row], 0);
        const int64_t scale_index = int64_t(src_block) * scale_block + token_head;
        const float k = static_cast<float>(k_src[int64_t(src_block) * payload_block + in_block]) * ks[scale_index];
        const float v = static_cast<float>(v_src[int64_t(src_block) * payload_block + in_block]) * vs[scale_index];
        // 阶段 3: 仅反量化当前元素, 不暂存整页 dense KV.
        k_dst[index] = static_cast<out_t>(k);
        v_dst[index] = static_cast<out_t>(v);
    }
}

template <typename out_t>
void launch_materialize_payload(const at::Tensor &k_cache, const at::Tensor &v_cache, const at::Tensor &ks,
                                const at::Tensor &vs, const at::Tensor &table, at::Tensor &k_out, at::Tensor &v_out,
                                cudaStream_t stream) {
    const int block_size = k_cache.size(1), heads = k_cache.size(2), dim = k_cache.size(3);
    const int64_t total = k_out.numel();
    const int blocks = static_cast<int>((total + kMaterializeThreads - 1) / kMaterializeThreads);
    if (k_cache.scalar_type() == at::kChar) {
        materialize_kernel<int8_t, out_t><<<blocks, kMaterializeThreads, 0, stream>>>(
            k_cache.data_ptr<int8_t>(), v_cache.data_ptr<int8_t>(), ks.data_ptr<float>(), vs.data_ptr<float>(),
            table.data_ptr<int32_t>(), k_out.data_ptr<out_t>(), v_out.data_ptr<out_t>(), total, block_size, heads, dim);
    } else {
        materialize_kernel<__nv_fp8_e4m3, out_t><<<blocks, kMaterializeThreads, 0, stream>>>(
            reinterpret_cast<const __nv_fp8_e4m3 *>(k_cache.data_ptr<c10::Float8_e4m3fn>()),
            reinterpret_cast<const __nv_fp8_e4m3 *>(v_cache.data_ptr<c10::Float8_e4m3fn>()), ks.data_ptr<float>(),
            vs.data_ptr<float>(), table.data_ptr<int32_t>(), k_out.data_ptr<out_t>(), v_out.data_ptr<out_t>(), total,
            block_size, heads, dim);
    }
}
}  // namespace

/// \brief 将 int8/E4M3FN 分页 payload 与 FP32 scale 物化为连续的 fp16/bf16 block。
std::tuple<at::Tensor, at::Tensor> materialize_quantized_cuda(const at::Tensor &k_cache, const at::Tensor &v_cache,
                                                              const at::Tensor &ks, const at::Tensor &vs,
                                                              const at::Tensor &table, at::ScalarType out_dtype) {
    const at::cuda::CUDAGuard guard(k_cache.device());
    TORCH_CHECK(k_cache.is_cuda() && v_cache.is_cuda() && ks.is_cuda() && vs.is_cuda() && table.is_cuda(),
                "materialize requires CUDA tensors");
    TORCH_CHECK(k_cache.device() == v_cache.device() && k_cache.device() == ks.device() &&
                    k_cache.device() == vs.device() && k_cache.device() == table.device(),
                "materialize requires one CUDA device");
    TORCH_CHECK((k_cache.scalar_type() == at::kChar || k_cache.scalar_type() == c10::ScalarType::Float8_e4m3fn) &&
                    k_cache.scalar_type() == v_cache.scalar_type(),
                "payload must be matching int8 or E4M3FN");
    TORCH_CHECK(
        k_cache.dim() == 4 && k_cache.sizes() == v_cache.sizes() && k_cache.is_contiguous() && v_cache.is_contiguous(),
        "payload must be contiguous matching [blocks,block,heads,dim]");
    TORCH_CHECK(ks.scalar_type() == at::kFloat && vs.scalar_type() == at::kFloat &&
                    ks.sizes() == k_cache.sizes().slice(0, 3) && vs.sizes() == k_cache.sizes().slice(0, 3) &&
                    ks.is_contiguous() && vs.is_contiguous(),
                "scales must be contiguous float32 payload.shape[:-1]");
    TORCH_CHECK(table.scalar_type() == at::kInt && table.dim() == 2 && table.is_contiguous(),
                "block_table must be contiguous int32 [sequences,max_blocks]");
    TORCH_CHECK(out_dtype == at::kHalf || out_dtype == at::kBFloat16, "materialize output must be fp16/bf16");
    const int64_t rows = table.numel();
    auto shape = std::vector<int64_t>{rows, k_cache.size(1), k_cache.size(2), k_cache.size(3)};
    auto k_out = at::empty(shape, k_cache.options().dtype(out_dtype));
    auto v_out = at::empty_like(k_out);
    if (rows == 0) return {k_out, v_out};
    const auto stream = at::cuda::getCurrentCUDAStream();
    if (out_dtype == at::kHalf)
        launch_materialize_payload<at::Half>(k_cache, v_cache, ks, vs, table, k_out, v_out, stream);
    else
        launch_materialize_payload<at::BFloat16>(k_cache, v_cache, ks, vs, table, k_out, v_out, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {k_out, v_out};
}
}  // namespace nano_kv_cache
