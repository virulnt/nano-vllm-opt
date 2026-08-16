// INT8/FP8 scale-only paged decode 的原生 CUDA 融合实现，独立于上游 CuTe decode 模板。
// grid=(batch,q_head)；kLanesPerToken=8 个 lane 一组算一个 token，一个 CTA 一步吃掉一整页，
// 每 lane 一条 LDG.E.128 取 16 字节 payload，QK 归约只在组内做 3 步 XOR-shuffle。
// INT8/FP8 仅在 payload widening 分化，分页寻址、scale folding 与 online softmax 共用。
// 只支持 FP16/BF16 Q、D=128、GQA 32:8 与 page=16；其他组合必须由入口显式拒绝。

#include "paged_decode_quantized.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>

#include <cstdint>

namespace mfa_quant {

namespace {

// 一个 block 处理一个 (batch, q_head)。token 组 g（= threadIdx.x / kLanesPerToken）负责
// 每一物理页的第 g 个 token，组内 8 个 lane 各持 head_dim 的一段；页内没有 token 循环。
// 之前是「一个 warp 一个 token」：32 lane 各读 4 字节、做 5 步全 warp 归约，访存指令和
// 归约步数都按 token 线性增长。现在一条 LDG.E.128 喂满 4 个 token，归约降到 3 步。
template <typename scalar_t, typename payload_t>
__global__ void paged_decode_quantized_kernel(
    const scalar_t *__restrict__ q, const payload_t *__restrict__ k_cache, const payload_t *__restrict__ v_cache,
    const float *__restrict__ k_scales, const float *__restrict__ v_scales, scalar_t *__restrict__ out,
    const int32_t *__restrict__ block_table, const int32_t *__restrict__ context_lens, int64_t q_batch_stride,
    int64_t q_head_stride, int64_t k_block_stride, int64_t k_token_stride, int64_t k_head_stride,
    int64_t v_block_stride, int64_t v_token_stride, int64_t v_head_stride, int64_t ks_block_stride,
    int64_t ks_token_stride, int64_t ks_head_stride, int64_t vs_block_stride, int64_t vs_token_stride,
    int64_t vs_head_stride, int64_t o_batch_stride, int64_t o_head_stride, int64_t block_table_batch_stride,
    int num_q_heads, int num_kv_heads, float softmax_scale) {
    const int batch_idx = blockIdx.x;
    const int q_head_idx = blockIdx.y;
    const int kv_head_idx = q_head_idx * num_kv_heads / num_q_heads;

    const int tid = static_cast<int>(threadIdx.x);
    const int token_slot = tid / kLanesPerToken;  // 页内 token 下标，[0, kBlockSize)
    const int dim_slot = tid % kLanesPerToken;    // 负责 head_dim 的第几段，[0, kLanesPerToken)
    const int warp_id = tid / kThreadsPerWarp;
    const int lane_id = tid % kThreadsPerWarp;

    const int context_len = context_lens[batch_idx];

    // 阶段 1: 载入本线程负责的那一段 Q，全程驻留寄存器。
    const scalar_t *q_row = q + static_cast<int64_t>(batch_idx) * q_batch_stride +
                            static_cast<int64_t>(q_head_idx) * q_head_stride + dim_slot * kElemsPerThread;
    float q_reg[kElemsPerThread];
#pragma unroll
    for (int i = 0; i < kElemsPerThread; ++i)
        q_reg[i] = static_cast<float>(q_row[i]);

    float m = -1e38f;
    float l = 0.0f;
    float acc[kElemsPerThread];
#pragma unroll
    for (int i = 0; i < kElemsPerThread; ++i)
        acc[i] = 0.0f;

    const int32_t *table_row = block_table + static_cast<int64_t>(batch_idx) * block_table_batch_stride;

    // 页内寻址常量：token 下标与段偏移由 threadIdx 固定，页循环里只剩 physical_block 在变。
    const int64_t dim_offset = static_cast<int64_t>(dim_slot) * kElemsPerThread;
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

    // 阶段 2: 逐物理页扫描，每页一步。整页有效的部分走无谓词主循环，尾页单独剥出来——
    // 两段的数学、页序与 scale folding 完全相同，差别只在 active 谓词（理由见
    // accumulate_quantized_page）。
    const int full_pages = context_len / kBlockSize;
    const int tail_tokens = context_len - full_pages * kBlockSize;
    for (int page = 0; page < full_pages; ++page) {
        accumulate_quantized_page<payload_t, /*kPredicated=*/false>(
            offsets, k_cache, v_cache, k_scales, v_scales, static_cast<int64_t>(table_row[page]), /*active=*/true,
            q_reg, softmax_scale, m, l, acc);
    }
    if (tail_tokens > 0) {
        accumulate_quantized_page<payload_t, /*kPredicated=*/true>(
            offsets, k_cache, v_cache, k_scales, v_scales, static_cast<int64_t>(table_row[full_pages]),
            token_slot < tail_tokens, q_reg, softmax_scale, m, l, acc);
    }

    // 阶段 3: kTokensPerBlock 路 LSE 归并，分两级。先在 warp 内把 4 个 token 组 butterfly
    // 成一路——XOR offset 只翻 lane 的高位，dim_slot 不变，所以每个 lane 始终在合并自己
    // 那一段 head_dim，不需要 shared memory。数学与 paged_decode_quantized_merge.py 一致：
    // m=max m_i；r_i=exp(m_i-m)；l=Σ l_i r_i；acc=Σ acc_i r_i。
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

    // 再把 kNumWarps 路过 shared memory 合成最终结果。
    __shared__ float smem_m[kNumWarps];
    __shared__ float smem_l[kNumWarps];
    __shared__ float smem_acc[kNumWarps][kHeadDim];

    if (lane_id == 0) {
        smem_m[warp_id] = m;
        smem_l[warp_id] = l;
    }
    // butterfly 之后 warp 内 4 个 token 组持有同一份状态，只让第一组写出，避免四重冗余写。
    if (lane_id < kLanesPerToken) {
#pragma unroll
        for (int i = 0; i < kElemsPerThread; ++i)
            smem_acc[warp_id][dim_slot * kElemsPerThread + i] = acc[i];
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
            for (int i = 0; i < kElemsPerThread; ++i)
                final_acc[i] += smem_acc[w][dim_slot * kElemsPerThread + i] * r;
        }

        // context_len==0（所有 token 组皆空）：final_l==0，用 1.0 钳位分母，
        // 与 Triton 版本 "context_len=0 输出全零" 的既有行为一致，不产生 NaN。
        const float safe_l = final_l > 0.0f ? final_l : 1.0f;
        scalar_t *out_row = out + static_cast<int64_t>(batch_idx) * o_batch_stride +
                            static_cast<int64_t>(q_head_idx) * o_head_stride + dim_slot * kElemsPerThread;
#pragma unroll
        for (int i = 0; i < kElemsPerThread; ++i)
            out_row[i] = static_cast<scalar_t>(final_acc[i] / safe_l);
    }
}

template <typename scalar_t, typename payload_t>
void launch_paged_decode_quantized(PagedDecodeQuantizedParams &params, cudaStream_t stream) {
    const dim3 grid(params.batch, params.num_q_heads);
    const dim3 block(kThreadsPerBlock);
    paged_decode_quantized_kernel<scalar_t, payload_t><<<grid, block, 0, stream>>>(
        static_cast<const scalar_t *>(params.q_ptr), static_cast<const payload_t *>(params.k_cache_ptr),
        static_cast<const payload_t *>(params.v_cache_ptr), params.k_scales_ptr, params.v_scales_ptr,
        static_cast<scalar_t *>(params.out_ptr), params.block_table_ptr, params.context_lens_ptr, params.q_batch_stride,
        params.q_head_stride, params.k_block_stride, params.k_token_stride, params.k_head_stride, params.v_block_stride,
        params.v_token_stride, params.v_head_stride, params.ks_block_stride, params.ks_token_stride,
        params.ks_head_stride, params.vs_block_stride, params.vs_token_stride, params.vs_head_stride,
        params.o_batch_stride, params.o_head_stride, params.block_table_batch_stride, params.num_q_heads,
        params.num_kv_heads, params.softmax_scale);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

void run_paged_decode_quantized(PagedDecodeQuantizedParams &params, cudaStream_t stream) {
    if (params.is_bf16) {
        if (params.is_fp8) {
            launch_paged_decode_quantized<at::BFloat16, __nv_fp8_e4m3>(params, stream);
        } else {
            launch_paged_decode_quantized<at::BFloat16, int8_t>(params, stream);
        }
    } else if (params.is_fp8) {
        launch_paged_decode_quantized<at::Half, __nv_fp8_e4m3>(params, stream);
    } else {
        launch_paged_decode_quantized<at::Half, int8_t>(params, stream);
    }
}

}  // namespace mfa_quant
