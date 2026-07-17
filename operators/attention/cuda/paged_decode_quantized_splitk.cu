// 原生 CUDA INT8/FP8 paged decode 的 split-K 第一阶段，复用单核路径的 token 组映射
// （kLanesPerToken 个 lane 一组、一个 CTA 一步一页，见 paged_decode_quantized.cu 文件头）。
// 每个 CTA 处理一个 (batch,q_head,split) 区间并写出 partial_out/partial_lse，跨 split 归并由专属 TU 完成。
// kv_per_split 必须按 block_size 对齐，避免单个 split 的 tile 跨物理页。
// 该路径不直接生成最终输出，也不为未对齐分页布局提供替代执行。

#include "paged_decode_quantized.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>

#include <cstdint>

namespace mfa_quant {

namespace {

template <typename scalar_t, typename payload_t, int kHeadDim>
__global__ void paged_decode_quantized_splitk_kernel(
    const scalar_t *__restrict__ q, const payload_t *__restrict__ k_cache, const payload_t *__restrict__ v_cache,
    const float *__restrict__ k_scales, const float *__restrict__ v_scales, scalar_t *__restrict__ partial_out,
    float *__restrict__ partial_lse, const int32_t *__restrict__ block_table, const int32_t *__restrict__ context_lens,
    int64_t q_batch_stride, int64_t q_head_stride, int64_t k_block_stride, int64_t k_token_stride,
    int64_t k_head_stride, int64_t v_block_stride, int64_t v_token_stride, int64_t v_head_stride,
    int64_t ks_block_stride, int64_t ks_token_stride, int64_t ks_head_stride, int64_t vs_block_stride,
    int64_t vs_token_stride, int64_t vs_head_stride, int64_t po_batch_stride, int64_t po_split_stride,
    int64_t po_head_stride, int64_t pl_batch_stride, int64_t pl_split_stride, int64_t block_table_batch_stride,
    int num_q_heads, int num_kv_heads, int kv_per_split, float softmax_scale) {
    using HD = DecodeHeadDim<kHeadDim>;
    constexpr int kElemsPerThread = HD::kElemsPerThread;
    const int batch_idx = blockIdx.x;
    const int q_head_idx = blockIdx.y;
    const int split_idx = blockIdx.z;
    const int kv_head_idx = q_head_idx * num_kv_heads / num_q_heads;

    const int tid = static_cast<int>(threadIdx.x);
    const int token_slot = tid / kLanesPerToken;  // 页内 token 下标，[0, kBlockSize)
    const int dim_slot = tid % kLanesPerToken;    // 负责 head_dim 的第几段
    const int warp_id = tid / kThreadsPerWarp;
    const int lane_id = tid % kThreadsPerWarp;

    const int context_len = context_lens[batch_idx];
    const int split_start = split_idx * kv_per_split;
    const int split_end = min(split_start + kv_per_split, context_len);

    // Q 的段编号与 payload 向量一致（见 DecodeHeadDim::lane_dim_offset）。
    const scalar_t *q_row =
        q + static_cast<int64_t>(batch_idx) * q_batch_stride + static_cast<int64_t>(q_head_idx) * q_head_stride;
    float q_reg[kElemsPerThread];
#pragma unroll
    for (int vec = 0; vec < HD::kVecsPerThread; ++vec) {
#pragma unroll
        for (int i = 0; i < kPayloadVecElems; ++i)
            q_reg[vec * kPayloadVecElems + i] = static_cast<float>(q_row[HD::lane_dim_offset(vec, dim_slot) + i]);
    }

    float m = -1e38f;
    float l = 0.0f;
    float acc[kElemsPerThread];
#pragma unroll
    for (int i = 0; i < kElemsPerThread; ++i)
        acc[i] = 0.0f;

    const int32_t *table_row = block_table + static_cast<int64_t>(batch_idx) * block_table_batch_stride;

    // 页内寻址常量：与单核路径同一处理。
    const int64_t dim_offset = HD::lane_dim_offset(0, dim_slot);
    const PagedDecodeQuantizedPageOffsets offsets{
        k_block_stride,
        static_cast<int64_t>(kv_head_idx) * k_head_stride + static_cast<int64_t>(token_slot) * k_token_stride +
            dim_offset,
        v_block_stride,
        static_cast<int64_t>(kv_head_idx) * v_head_stride + static_cast<int64_t>(token_slot) * v_token_stride +
            dim_offset,
        ks_block_stride,
        static_cast<int64_t>(kv_head_idx) * ks_head_stride + static_cast<int64_t>(token_slot) * ks_token_stride,
        vs_block_stride,
        static_cast<int64_t>(kv_head_idx) * vs_head_stride + static_cast<int64_t>(token_slot) * vs_token_stride,
    };

    // kv_per_split 由主机侧按 kBlockSize 对齐，故 split_start 落在页边界上，本 split 见到的
    // token 序列与单核路径的同一子集逐个相同。整页有效的部分走无谓词主循环，尾页单独剥出来
    // （理由见 accumulate_quantized_page）。split_start >= split_end 的空 split 下 first_page
    // 会越过 full_end_page，两段都不执行。
    const int first_page = split_start / kBlockSize;
    const int full_end_page = split_end / kBlockSize;
    const bool has_tail = full_end_page >= first_page && split_end > full_end_page * kBlockSize;
    for (int page = first_page; page < full_end_page; ++page) {
        accumulate_quantized_page<HD, payload_t, /*kPredicated=*/false>(
            offsets, k_cache, v_cache, k_scales, v_scales, static_cast<int64_t>(table_row[page]), /*active=*/true,
            q_reg, softmax_scale, m, l, acc);
    }
    if (has_tail) {
        accumulate_quantized_page<HD, payload_t, /*kPredicated=*/true>(
            offsets, k_cache, v_cache, k_scales, v_scales, static_cast<int64_t>(table_row[full_end_page]),
            token_slot < split_end - full_end_page * kBlockSize, q_reg, softmax_scale, m, l, acc);
    }

    // warp 内先把 4 个 token 组 butterfly 成一路，理由与写法同单核路径。
#pragma unroll
    for (int offset = kLanesPerToken; offset < kThreadsPerWarp; offset <<= 1) {
        const float other_m = __shfl_xor_sync(0xffffffffu, m, offset);
        const float other_l = __shfl_xor_sync(0xffffffffu, l, offset);
        const float merged_m = fmaxf(m, other_m);
        const float r_self = __expf(m - merged_m);
        const float r_other = __expf(other_m - merged_m);
        l = l * r_self + other_l * r_other;
#pragma unroll
        for (int i = 0; i < kElemsPerThread; ++i) {
            const float other_acc = __shfl_xor_sync(0xffffffffu, acc[i], offset);
            acc[i] = acc[i] * r_self + other_acc * r_other;
        }
        m = merged_m;
    }

    // CTA 内四路合并成本 split 自己的 (m, l, acc)；数学同单核路径，只是不是最终输出。
    __shared__ float smem_m[kNumWarps];
    __shared__ float smem_l[kNumWarps];
    __shared__ float smem_acc[kNumWarps][kHeadDim];

    if (lane_id == 0) {
        smem_m[warp_id] = m;
        smem_l[warp_id] = l;
    }
    // butterfly 之后 warp 内 4 个 token 组持有同一份状态，只让第一组写出。
    if (lane_id < kLanesPerToken) {
#pragma unroll
        for (int vec = 0; vec < HD::kVecsPerThread; ++vec) {
#pragma unroll
            for (int i = 0; i < kPayloadVecElems; ++i)
                smem_acc[warp_id][HD::lane_dim_offset(vec, dim_slot) + i] = acc[vec * kPayloadVecElems + i];
        }
    }
    __syncthreads();

    if (warp_id == 0 && lane_id < kLanesPerToken) {
        float final_m = -1e38f;
#pragma unroll
        for (int w = 0; w < kNumWarps; ++w)
            final_m = fmaxf(final_m, smem_m[w]);

        float final_l = 0.0f;
        float final_acc[kElemsPerThread];
#pragma unroll
        for (int i = 0; i < kElemsPerThread; ++i)
            final_acc[i] = 0.0f;

#pragma unroll
        for (int w = 0; w < kNumWarps; ++w) {
            const float r = __expf(smem_m[w] - final_m);
            final_l += smem_l[w] * r;
#pragma unroll
            for (int vec = 0; vec < HD::kVecsPerThread; ++vec) {
#pragma unroll
                for (int i = 0; i < kPayloadVecElems; ++i)
                    final_acc[vec * kPayloadVecElems + i] += smem_acc[w][HD::lane_dim_offset(vec, dim_slot) + i] * r;
            }
        }

        // 空 split（split_start >= context_len）：final_l==0，partial_out 写 0，
        // lse 写 -1e38 有限哨兵（不是 -inf）——与 Triton 版 paged_decode_quantized_
        // splitk.py 的空 split 约定完全一致，第二阶段归并按同一数学处理它。
        const bool split_empty = final_l <= 0.0f;
        const float safe_l = split_empty ? 1.0f : final_l;
        scalar_t *po_row = partial_out + static_cast<int64_t>(batch_idx) * po_batch_stride +
                           static_cast<int64_t>(split_idx) * po_split_stride +
                           static_cast<int64_t>(q_head_idx) * po_head_stride;
#pragma unroll
        for (int vec = 0; vec < HD::kVecsPerThread; ++vec) {
#pragma unroll
            for (int i = 0; i < kPayloadVecElems; ++i)
                po_row[HD::lane_dim_offset(vec, dim_slot) + i] =
                    static_cast<scalar_t>(final_acc[vec * kPayloadVecElems + i] / safe_l);
        }
        if (lane_id == 0) {
            const int64_t pl_offset = static_cast<int64_t>(batch_idx) * pl_batch_stride +
                                      static_cast<int64_t>(split_idx) * pl_split_stride +
                                      static_cast<int64_t>(q_head_idx);
            partial_lse[pl_offset] = split_empty ? -1e38f : (final_m + logf(final_l));
        }
    }
}

template <typename scalar_t, typename payload_t, int kHeadDim>
void launch_paged_decode_quantized_splitk(PagedDecodeQuantizedSplitKParams &params, cudaStream_t stream) {
    const dim3 grid(params.batch, params.num_q_heads, params.num_splits);
    const dim3 block(kThreadsPerBlock);
    paged_decode_quantized_splitk_kernel<scalar_t, payload_t, kHeadDim><<<grid, block, 0, stream>>>(
        static_cast<const scalar_t *>(params.q_ptr), static_cast<const payload_t *>(params.k_cache_ptr),
        static_cast<const payload_t *>(params.v_cache_ptr), params.k_scales_ptr, params.v_scales_ptr,
        static_cast<scalar_t *>(params.partial_out_ptr), params.partial_lse_ptr, params.block_table_ptr,
        params.context_lens_ptr, params.q_batch_stride, params.q_head_stride, params.k_block_stride,
        params.k_token_stride, params.k_head_stride, params.v_block_stride, params.v_token_stride, params.v_head_stride,
        params.ks_block_stride, params.ks_token_stride, params.ks_head_stride, params.vs_block_stride,
        params.vs_token_stride, params.vs_head_stride, params.po_batch_stride, params.po_split_stride,
        params.po_head_stride, params.pl_batch_stride, params.pl_split_stride, params.block_table_batch_stride,
        params.num_q_heads, params.num_kv_heads, params.kv_per_split, params.softmax_scale);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename scalar_t, typename payload_t>
void dispatch_head_dim(PagedDecodeQuantizedSplitKParams &params, cudaStream_t stream) {
    if (params.head_dim == 128) {
        launch_paged_decode_quantized_splitk<scalar_t, payload_t, 128>(params, stream);
    } else if (params.head_dim == 256) {
        launch_paged_decode_quantized_splitk<scalar_t, payload_t, 256>(params, stream);
    } else {
        TORCH_CHECK(false, "paged_decode_quantized_splitk: head_dim must be 128 or 256, got ", params.head_dim);
    }
}

}  // namespace

void run_paged_decode_quantized_splitk(PagedDecodeQuantizedSplitKParams &params, cudaStream_t stream) {
    if (params.is_bf16) {
        if (params.is_fp8) {
            dispatch_head_dim<at::BFloat16, __nv_fp8_e4m3>(params, stream);
        } else {
            dispatch_head_dim<at::BFloat16, int8_t>(params, stream);
        }
    } else if (params.is_fp8) {
        dispatch_head_dim<at::Half, __nv_fp8_e4m3>(params, stream);
    } else {
        dispatch_head_dim<at::Half, int8_t>(params, stream);
    }
}

}  // namespace mfa_quant
