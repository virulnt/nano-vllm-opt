// 原生 CUDA split-K 部分结果的 LSE 归并，数学口径与 Triton paged_decode_quantized_merge.py 一致。
// grid=(batch,num_q_heads)，每个 block 以 head_dim 线程分别归并一个输出元素的各 split 状态。
// 输入仅限 split-K 第一阶段生成的 partial_out/partial_lse；非 split decode 不得路由到此处。

#include "paged_decode_quantized.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>

namespace mfa_quant {

namespace {

template <typename scalar_t>
__global__ void paged_decode_quantized_merge_kernel(const scalar_t *__restrict__ partial_out,
                                                    const float *__restrict__ partial_lse, scalar_t *__restrict__ out,
                                                    int64_t po_batch_stride, int64_t po_split_stride,
                                                    int64_t po_head_stride, int64_t pl_batch_stride,
                                                    int64_t pl_split_stride, int64_t o_batch_stride,
                                                    int64_t o_head_stride, int num_q_heads, int num_splits) {
    const int batch_idx = blockIdx.x;
    const int q_head_idx = blockIdx.y;
    const int d = static_cast<int>(threadIdx.x);

    const int64_t pl_base = static_cast<int64_t>(batch_idx) * pl_batch_stride + q_head_idx;
    const int64_t po_base =
        static_cast<int64_t>(batch_idx) * po_batch_stride + static_cast<int64_t>(q_head_idx) * po_head_stride + d;

    float m = -1e38f;
    for (int s = 0; s < num_splits; ++s) {
        m = fmaxf(m, partial_lse[pl_base + static_cast<int64_t>(s) * pl_split_stride]);
    }

    float numerator = 0.0f;
    float denom = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float lse = partial_lse[pl_base + static_cast<int64_t>(s) * pl_split_stride];
        const float w = __expf(lse - m);
        denom += w;
        const float value = static_cast<float>(partial_out[po_base + static_cast<int64_t>(s) * po_split_stride]);
        numerator += w * value;
    }

    const float safe_denom = denom > 0.0f ? denom : 1.0f;
    out[static_cast<int64_t>(batch_idx) * o_batch_stride + static_cast<int64_t>(q_head_idx) * o_head_stride + d] =
        static_cast<scalar_t>(numerator / safe_denom);
}

template <typename scalar_t>
void launch_paged_decode_quantized_merge(PagedDecodeQuantizedMergeParams &params, cudaStream_t stream) {
    const dim3 grid(params.batch, params.num_q_heads);
    const dim3 block(params.head_dim);
    paged_decode_quantized_merge_kernel<scalar_t><<<grid, block, 0, stream>>>(
        static_cast<const scalar_t *>(params.partial_out_ptr), params.partial_lse_ptr,
        static_cast<scalar_t *>(params.out_ptr), params.po_batch_stride, params.po_split_stride, params.po_head_stride,
        params.pl_batch_stride, params.pl_split_stride, params.o_batch_stride, params.o_head_stride, params.num_q_heads,
        params.num_splits);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

void run_paged_decode_quantized_merge(PagedDecodeQuantizedMergeParams &params, cudaStream_t stream) {
    if (params.is_bf16) {
        launch_paged_decode_quantized_merge<at::BFloat16>(params, stream);
    } else {
        launch_paged_decode_quantized_merge<at::Half>(params, stream);
    }
}

}  // namespace mfa_quant
