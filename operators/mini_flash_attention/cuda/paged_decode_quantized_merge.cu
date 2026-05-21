// 原生 CUDA split-K 部分结果的 LSE 归并（T11，迁移 spec §3.6.4）。
//
// 数学与 paged_decode_quantized_merge.py（Triton 版，T6）逐式一致：
//   m = max_s L_s
//   w_s = exp(L_s - m)
//   O = sum_s w_s O_s / sum_s w_s
//
// 空 split 的哨兵沿用 paged_decode_quantized_splitk.cu 写出的有限值 -1e38
// （不是 -inf）：全空 batch 行时 m=-1e38，各权重 exp(0)=1，输出收敛到 0，不产生
// NaN——与 T6 的 v2 修正结论一致（回归保护，不是新增语义）。
//
// 线程映射：grid=(batch, num_q_heads)，block=head_dim 线程，一线程一个输出元素；
// splits 数量很小（<= MAX_SPLITS，通常 <=8），每线程独立、冗余地读取全部 split
// 的 lse 与它自己那个 head_dim 位置的 partial_out，不需要共享内存或跨线程归约。



namespace mfa_quant {

namespace {

// split-K 第二阶段：一个 CTA 处理一个 (batch, q_head)，每线程固定负责 head_dim 的一个输出元素。
// 所有线程独立读取全部 split 的 LSE；先取最大 LSE，再以 exp(LSE-max) 重标定 partial_out。
// split 数量很小，避免 shared-memory 归约可保持每线程访存与数值公式一一对应。
// 有限空哨兵参与同一公式，全空行的 partial_out 均为零，结果保持零而不产生 NaN。
template <typename scalar_t>
__global__ void paged_decode_quantized_merge_kernel(
    const scalar_t* __restrict__ partial_out,
    const float* __restrict__ partial_lse,
    scalar_t* __restrict__ out,
    int64_t po_batch_stride, int64_t po_split_stride, int64_t po_head_stride,
    int64_t pl_batch_stride, int64_t pl_split_stride,
    int64_t o_batch_stride, int64_t o_head_stride,
    int num_q_heads, int num_splits) {
    const int batch_idx = blockIdx.x;
    const int q_head_idx = blockIdx.y;
    const int d = static_cast<int>(threadIdx.x);

    const int64_t pl_base = static_cast<int64_t>(batch_idx) * pl_batch_stride + q_head_idx;
    const int64_t po_base =
        static_cast<int64_t>(batch_idx) * po_batch_stride + static_cast<int64_t>(q_head_idx) * po_head_stride + d;

    // 阶段 1: 先找到跨 split 的稳定指数基准。
    float m = -1e38f;
    for (int s = 0; s < num_splits; ++s) {
        m = fmaxf(m, partial_lse[pl_base + static_cast<int64_t>(s) * pl_split_stride]);
    }

    // 阶段 2: 用公共基准重标定每个 partial，再完成该输出维度的加权归并。
    float numerator = 0.0f;
    float denom = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float lse = partial_lse[pl_base + static_cast<int64_t>(s) * pl_split_stride];
        const float w = __expf(lse - m);
        denom += w;
        const float value = static_cast<float>(partial_out[po_base + static_cast<int64_t>(s) * po_split_stride]);
        numerator += w * value;
    }

    // 阶段 3: 空输入以 1 钳位分母，保持零输出且避免非法除法。
    const float safe_denom = denom > 0.0f ? denom : 1.0f;
    out[static_cast<int64_t>(batch_idx) * o_batch_stride + static_cast<int64_t>(q_head_idx) * o_head_stride + d] =
        static_cast<scalar_t>(numerator / safe_denom);
}

template <typename scalar_t>
void launch_paged_decode_quantized_merge(PagedDecodeQuantizedMergeParams& params, cudaStream_t stream) {
    const dim3 grid(params.batch, params.num_q_heads);
    const dim3 block(params.head_dim);
    paged_decode_quantized_merge_kernel<scalar_t><<<grid, block, 0, stream>>>(
        static_cast<const scalar_t*>(params.partial_out_ptr), params.partial_lse_ptr,
        static_cast<scalar_t*>(params.out_ptr), params.po_batch_stride, params.po_split_stride,
        params.po_head_stride, params.pl_batch_stride, params.pl_split_stride, params.o_batch_stride,
        params.o_head_stride, params.num_q_heads, params.num_splits);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

void run_paged_decode_quantized_merge(PagedDecodeQuantizedMergeParams& params, cudaStream_t stream) {
    if (params.is_bf16) {
        launch_paged_decode_quantized_merge<at::BFloat16>(params, stream);
    } else {
        launch_paged_decode_quantized_merge<at::Half>(params, stream);
    }
}

}  // namespace mfa_quant
