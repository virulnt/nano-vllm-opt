// INT8/FP8 scale-only paged decode 的 warp 协作实现。
//
// 固定 FP16/BF16 Q、D=128、GQA 32:8、page=16；其它组合显式拒绝。grid=(batch,q_head)，
// 四个 warp 交错扫描 token：每 lane 读取 4-byte payload，warp 内只做一次 QK 归约，
// 最后由 warp 0 合并四路 LSE。INT8/FP8 只在 widening 时分化，分页寻址、scale folding、
// online softmax 与 PV 累加完全共用，避免逐输出元素版本重复 128 次 QK。

#include "paged_decode_quantized.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>

#include <cstdint>

namespace mfa_quant {

namespace {

// 一个 block 处理一个 (batch, q_head)；每 warp 处理交错的 token 子集，见文件头。
template <typename scalar_t, typename payload_t>
__global__ void paged_decode_quantized_kernel(
    const scalar_t* __restrict__ q,
    const payload_t* __restrict__ k_cache,
    const payload_t* __restrict__ v_cache,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    scalar_t* __restrict__ out,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ context_lens,
    int64_t q_batch_stride, int64_t q_head_stride,
    int64_t k_block_stride, int64_t k_token_stride, int64_t k_head_stride,
    int64_t v_block_stride, int64_t v_token_stride, int64_t v_head_stride,
    int64_t ks_block_stride, int64_t ks_token_stride, int64_t ks_head_stride,
    int64_t vs_block_stride, int64_t vs_token_stride, int64_t vs_head_stride,
    int64_t o_batch_stride, int64_t o_head_stride,
    int64_t block_table_batch_stride,
    int num_q_heads, int num_kv_heads,
    float softmax_scale) {
    const int batch_idx = blockIdx.x;
    const int q_head_idx = blockIdx.y;
    const int kv_head_idx = q_head_idx * num_kv_heads / num_q_heads;

    const int warp_id = static_cast<int>(threadIdx.x) / kThreadsPerWarp;
    const int lane_id = static_cast<int>(threadIdx.x) % kThreadsPerWarp;

    const int context_len = context_lens[batch_idx];

    const scalar_t* q_row =
        q + static_cast<int64_t>(batch_idx) * q_batch_stride + static_cast<int64_t>(q_head_idx) * q_head_stride;
    float q_reg[kElemsPerThread];
#pragma unroll
    for (int i = 0; i < kElemsPerThread; ++i) {
        q_reg[i] = static_cast<float>(q_row[lane_id * kElemsPerThread + i]);
    }

    float m = -1e38f;
    float l = 0.0f;
    float acc[kElemsPerThread];
#pragma unroll
    for (int i = 0; i < kElemsPerThread; ++i) acc[i] = 0.0f;

    const int32_t* table_row = block_table + static_cast<int64_t>(batch_idx) * block_table_batch_stride;

    for (int token = warp_id; token < context_len; token += kNumWarps) {
        const int logical_block = token / 16;  // v1 冻结 block_size=16
        const int pos_in_block = token % 16;
        const int64_t physical_block = static_cast<int64_t>(table_row[logical_block]);

        // 连续 4-byte payload 由定长 memcpy 读入；生产 cache 天然对齐，测试构造的
        // 非零 storage_offset view 也保持定义良好，不依赖类型重解释或未对齐解引用。
        const payload_t* k_ptr = k_cache + physical_block * k_block_stride +
                                 static_cast<int64_t>(pos_in_block) * k_token_stride +
                                 static_cast<int64_t>(kv_head_idx) * k_head_stride + lane_id * kElemsPerThread;
        const float4 k_values = load_payload4(k_ptr);

        float partial = q_reg[0] * k_values.x + q_reg[1] * k_values.y +
                        q_reg[2] * k_values.z + q_reg[3] * k_values.w;
        // warp 内 XOR-shuffle 归约：5 步覆盖 32 个 lane，归约后全部 lane 持有同一个和。
#pragma unroll
        for (int offset = kThreadsPerWarp / 2; offset > 0; offset >>= 1) {
            partial += __shfl_xor_sync(0xffffffffu, partial, offset);
        }

        float k_scale = 0.0f;
        if (lane_id == 0) {
            const float* ks_ptr = k_scales + physical_block * ks_block_stride +
                                  static_cast<int64_t>(pos_in_block) * ks_token_stride +
                                  static_cast<int64_t>(kv_head_idx) * ks_head_stride;
            k_scale = *ks_ptr;
        }
        k_scale = __shfl_sync(0xffffffffu, k_scale, 0);

        // K 侧 scale folding：Q·(s_k K) = s_k (Q·K)，折叠到点积之后。
        const float score = partial * k_scale * softmax_scale;

        const float new_m = fmaxf(m, score);
        const float correction = __expf(m - new_m);
        const float p = __expf(score - new_m);
        l = l * correction + p;
#pragma unroll
        for (int i = 0; i < kElemsPerThread; ++i) acc[i] *= correction;

        const payload_t* v_ptr = v_cache + physical_block * v_block_stride +
                                 static_cast<int64_t>(pos_in_block) * v_token_stride +
                                 static_cast<int64_t>(kv_head_idx) * v_head_stride + lane_id * kElemsPerThread;
        const float4 v_values = load_payload4(v_ptr);

        float v_scale = 0.0f;
        if (lane_id == 0) {
            const float* vs_ptr = v_scales + physical_block * vs_block_stride +
                                  static_cast<int64_t>(pos_in_block) * vs_token_stride +
                                  static_cast<int64_t>(kv_head_idx) * vs_head_stride;
            v_scale = *vs_ptr;
        }
        v_scale = __shfl_sync(0xffffffffu, v_scale, 0);

        // V 侧 scale folding：P·(s_v V) = (P·s_v)·V，折叠进概率权重。
        const float weight = p * v_scale;
        acc[0] += weight * v_values.x;
        acc[1] += weight * v_values.y;
        acc[2] += weight * v_values.z;
        acc[3] += weight * v_values.w;

        m = new_m;
    }

    // CTA 内四路 LSE 归并：与 paged_decode_quantized_merge.py 同一数学
    // （m_final=max_w m_w；r_w=exp(m_w-m_final)；l_final=sum_w l_w*r_w；
    //  acc_final=sum_w acc_w*r_w；out=acc_final/l_final）。只有 warp 0 写出，
    // 避免 4 个 warp 对同一输出地址做冗余写。
    __shared__ float smem_m[kNumWarps];
    __shared__ float smem_l[kNumWarps];
    __shared__ float smem_acc[kNumWarps][kHeadDim];

    if (lane_id == 0) {
        smem_m[warp_id] = m;
        smem_l[warp_id] = l;
    }
#pragma unroll
    for (int i = 0; i < kElemsPerThread; ++i) {
        smem_acc[warp_id][lane_id * kElemsPerThread + i] = acc[i];
    }
    __syncthreads();

    if (warp_id == 0) {
        float final_m = -1e38f;
#pragma unroll
        for (int w = 0; w < kNumWarps; ++w) final_m = fmaxf(final_m, smem_m[w]);

        float final_l = 0.0f;
        float final_acc[kElemsPerThread];
#pragma unroll
        for (int i = 0; i < kElemsPerThread; ++i) final_acc[i] = 0.0f;

#pragma unroll
        for (int w = 0; w < kNumWarps; ++w) {
            const float r = __expf(smem_m[w] - final_m);
            final_l += smem_l[w] * r;
#pragma unroll
            for (int i = 0; i < kElemsPerThread; ++i) {
                final_acc[i] += smem_acc[w][lane_id * kElemsPerThread + i] * r;
            }
        }

        // context_len==0（全部 4 个 warp 皆空）：final_l==0，用 1.0 钳位分母，
        // 与 Triton 版本 "context_len=0 输出全零" 的既有行为一致，不产生 NaN。
        const float safe_l = final_l > 0.0f ? final_l : 1.0f;
        scalar_t* out_row =
            out + static_cast<int64_t>(batch_idx) * o_batch_stride + static_cast<int64_t>(q_head_idx) * o_head_stride;
#pragma unroll
        for (int i = 0; i < kElemsPerThread; ++i) {
            out_row[lane_id * kElemsPerThread + i] = static_cast<scalar_t>(final_acc[i] / safe_l);
        }
    }
}

template <typename scalar_t, typename payload_t>
void launch_paged_decode_quantized(PagedDecodeQuantizedParams& params, cudaStream_t stream) {
    const dim3 grid(params.batch, params.num_q_heads);
    const dim3 block(kThreadsPerBlock);
    paged_decode_quantized_kernel<scalar_t, payload_t><<<grid, block, 0, stream>>>(
        static_cast<const scalar_t*>(params.q_ptr), static_cast<const payload_t*>(params.k_cache_ptr),
        static_cast<const payload_t*>(params.v_cache_ptr), params.k_scales_ptr,
        params.v_scales_ptr, static_cast<scalar_t*>(params.out_ptr), params.block_table_ptr, params.context_lens_ptr,
        params.q_batch_stride, params.q_head_stride, params.k_block_stride, params.k_token_stride,
        params.k_head_stride, params.v_block_stride, params.v_token_stride, params.v_head_stride,
        params.ks_block_stride, params.ks_token_stride, params.ks_head_stride, params.vs_block_stride,
        params.vs_token_stride, params.vs_head_stride, params.o_batch_stride, params.o_head_stride,
        params.block_table_batch_stride, params.num_q_heads, params.num_kv_heads, params.softmax_scale);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

void run_paged_decode_quantized(PagedDecodeQuantizedParams& params, cudaStream_t stream) {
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
