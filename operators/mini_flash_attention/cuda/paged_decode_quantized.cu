// INT8/FP8 scale-only paged decode 的原生 CUDA 融合实现，独立于上游 CuTe decode 模板。
// grid=(batch,q_head)；kLanesPerToken=8 个 lane 一组算一个 token，一个 CTA 一步吃掉一整页，
// 每 lane 一条 LDG.E.128 取 16 字节 payload，QK 归约只在组内做 3 步 XOR-shuffle。
// INT8/FP8 仅在 payload widening 分化，分页寻址、scale folding 与 online softmax 共用。
// 只支持 FP16/BF16 Q、D∈{128,256}、page=16 与 num_q_heads 整除 num_kv_heads 的 GQA；
// 其他组合必须由入口显式拒绝。

#include "paged_decode_quantized.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>

#include <cstdint>

namespace mfa_quant {

namespace {

// 一个 block 处理一个 (batch, q_head)。token 组 g（= threadIdx.x / kLanesPerToken）负责
// 每一物理页的第 g 个 token，组内 8 个 lane 各持 head_dim 的一段；页内没有 token 循环。
// 每 lane 用一条 LDG.E.128 载入 16 字节 payload，归约只在 token 组内进行。
template <typename scalar_t, typename payload_t, int kHeadDim>
__global__ void paged_decode_quantized_kernel(
    const scalar_t *__restrict__ q, const payload_t *__restrict__ k_cache, const payload_t *__restrict__ v_cache,
    const float *__restrict__ k_scales, const float *__restrict__ v_scales, scalar_t *__restrict__ out,
    const int32_t *__restrict__ block_table, const int32_t *__restrict__ context_lens, int64_t q_batch_stride,
    int64_t q_head_stride, int64_t k_block_stride, int64_t k_token_stride, int64_t k_head_stride,
    int64_t v_block_stride, int64_t v_token_stride, int64_t v_head_stride, int64_t ks_block_stride,
    int64_t ks_token_stride, int64_t ks_head_stride, int64_t vs_block_stride, int64_t vs_token_stride,
    int64_t vs_head_stride, int64_t o_batch_stride, int64_t o_head_stride, int64_t block_table_batch_stride,
    int num_q_heads, int num_kv_heads, float softmax_scale) {
    using HD = DecodeHeadDim<kHeadDim>;
    constexpr int kElemsPerThread = HD::kElemsPerThread;
    const int batch_idx = blockIdx.x;
    const int q_head_idx = blockIdx.y;
    const int kv_head_idx = q_head_idx * num_kv_heads / num_q_heads;

    const int tid = static_cast<int>(threadIdx.x);
    const int token_slot = tid / kLanesPerToken;  // 页内 token 下标，[0, kBlockSize)
    const int dim_slot = tid % kLanesPerToken;    // 负责 head_dim 的第几段，[0, kLanesPerToken)
    const int warp_id = tid / kThreadsPerWarp;
    const int lane_id = tid % kThreadsPerWarp;

    const int context_len = context_lens[batch_idx];

    // 阶段 1: 载入本线程负责的那几段 Q，全程驻留寄存器；编号与 payload 向量一致
    // （见 DecodeHeadDim::lane_dim_offset）。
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

    // 页内寻址常量：token 下标与段偏移由 threadIdx 固定，页循环里只剩 physical_block 在变。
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

    // 阶段 2: 逐物理页扫描，每页一步。整页有效的部分走无谓词主循环，尾页单独剥出来——
    // 两段的数学、页序与 scale folding 完全相同，差别只在 active 谓词（理由见
    // accumulate_quantized_page）。
    const int full_pages = context_len / kBlockSize;
    const int tail_tokens = context_len - full_pages * kBlockSize;
    for (int page = 0; page < full_pages; ++page) {
        accumulate_quantized_page<HD, payload_t, /*kPredicated=*/false>(
            offsets, k_cache, v_cache, k_scales, v_scales, static_cast<int64_t>(table_row[page]), /*active=*/true,
            q_reg, softmax_scale, m, l, acc);
    }
    if (tail_tokens > 0) {
        accumulate_quantized_page<HD, payload_t, /*kPredicated=*/true>(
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
    // smem_acc 按真实 head_dim 下标存放，lane 的第 vec 个向量落在 lane_dim_offset(vec) 处。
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

        // context_len==0（所有 token 组皆空）：final_l==0，用 1.0 钳位分母，
        // 与 Triton 版本 "context_len=0 输出全零" 的既有行为一致，不产生 NaN。
        const float safe_l = final_l > 0.0f ? final_l : 1.0f;
        scalar_t *out_row = out + static_cast<int64_t>(batch_idx) * o_batch_stride +
                            static_cast<int64_t>(q_head_idx) * o_head_stride;
#pragma unroll
        for (int vec = 0; vec < HD::kVecsPerThread; ++vec) {
#pragma unroll
            for (int i = 0; i < kPayloadVecElems; ++i)
                out_row[HD::lane_dim_offset(vec, dim_slot) + i] =
                    static_cast<scalar_t>(final_acc[vec * kPayloadVecElems + i] / safe_l);
        }
    }
}

template <typename scalar_t, typename payload_t, int kHeadDim>
void launch_paged_decode_quantized(PagedDecodeQuantizedParams &params, cudaStream_t stream) {
    const dim3 grid(params.batch, params.num_q_heads);
    const dim3 block(kThreadsPerBlock);
    paged_decode_quantized_kernel<scalar_t, payload_t, kHeadDim><<<grid, block, 0, stream>>>(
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

template <typename scalar_t, typename payload_t>
void dispatch_head_dim(PagedDecodeQuantizedParams &params, cudaStream_t stream) {
    // host 入口已把 head_dim 收窄到这两档；这里再断言一次，避免新增档位时只改一处。
    if (params.head_dim == 128) {
        launch_paged_decode_quantized<scalar_t, payload_t, 128>(params, stream);
    } else if (params.head_dim == 256) {
        launch_paged_decode_quantized<scalar_t, payload_t, 256>(params, stream);
    } else {
        TORCH_CHECK(false, "paged_decode_quantized: head_dim must be 128 or 256, got ", params.head_dim);
    }
}

}  // namespace

void run_paged_decode_quantized(PagedDecodeQuantizedParams &params, cudaStream_t stream) {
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
