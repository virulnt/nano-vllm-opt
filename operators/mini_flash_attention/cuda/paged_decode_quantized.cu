// 原生 CUDA 融合量化（INT8）paged decode attention —— v1（T9，迁移 spec §3.6）。
//
// v1 冻结的工作点（其余组合在 host 侧显式 TORCH_CHECK 拒绝，不做静默降级或近似档位）：
//   payload      int8（FP8 出本轮范围）
//   Q dtype      FP16 / BF16
//   head_dim     128
//   num_q_heads  32
//   num_kv_heads 8（GQA 4:1）
//   block_size   16
//
// 线程映射（grid=(batch, num_q_heads)，block=128 线程=4 warp）：
//   每线程持有 head_dim 的 4 个 lane（lane_id*4 .. lane_id*4+3），一次 int32 读入 4 个 int8；
//   每 warp 覆盖一个 token 的完整 head_dim（32 线程 × 4 元素 = 128）；
//   4 个 warp 各自沿交错的 token 子集独立跑在线 softmax（warp w 取 token w, w+4, w+8, ...），
//   循环体内没有 __syncthreads——warp 内的 q·k 归约用 __shfl_xor_sync（5 步 XOR），
//   PV 累加是 lane 并行、不需要跨 lane 归约。循环结束后做一次 CTA 内四路 LSE 归并
//   （数学与 paged_decode_quantized_merge.py 的 Triton 归并核一致，见该文件），
//   只由 warp 0 写出最终结果（其余 warp 只参与 shared memory 同步，避免 4 个 warp
//   对同一输出地址做冗余写）。
//
// 空哨兵与 T6/T3+T7 同款有限值 -1e38（不是 -inf）：某 warp 在其 token 子集为空时
// （context_len < 该 warp 的起始 token 序号）保持 m=-1e38, l=0, acc=0，归并时对
// 全空 batch 行正确收敛到输出 0，不产生 NaN。
//
// scale folding 沿用已验证的数学（前置 spec §2.6）：
//   Q·(s_k K_int8) = s_k (Q·K_int8)   —— K 侧折叠到点积之后
//   P·(s_v V_int8) = (P·s_v)·V_int8   —— V 侧折叠进概率权重
//
// v1 不追 Triton 的延迟，只要求数值正确、可 CUDA graph 捕获、访存效率可解释
// （global load efficiency / L2 命中率 / DRAM 吞吐 / 寄存器数 / 占用率 / warp
// stall 分布，由 benchmark 侧的 profile 采集，见迁移 spec §3.6.3 结尾）。

#include "paged_decode_quantized.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>

#include <cstdint>

namespace mfa_quant {

namespace {

// 一个 block 处理一个 (batch, q_head)；每 warp 处理交错的 token 子集，见文件头。
template <typename scalar_t>
__global__ void paged_decode_quantized_kernel(
    const scalar_t* __restrict__ q,
    const int8_t* __restrict__ k_cache,
    const int8_t* __restrict__ v_cache,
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

        // 4 个连续 int8 一次 int32 读入；k_cache 在 host 侧已校验连续，
        // physical_block/pos_in_block/kv_head_idx 的 stride 组合恒为 4 的倍数字节，对齐安全。
        const int8_t* k_ptr = k_cache + physical_block * k_block_stride +
                              static_cast<int64_t>(pos_in_block) * k_token_stride +
                              static_cast<int64_t>(kv_head_idx) * k_head_stride + lane_id * kElemsPerThread;
        int32_t k_packed = *reinterpret_cast<const int32_t*>(k_ptr);
        int8_t k_i8[kElemsPerThread];
        *reinterpret_cast<int32_t*>(k_i8) = k_packed;

        float partial = 0.0f;
#pragma unroll
        for (int i = 0; i < kElemsPerThread; ++i) {
            partial += q_reg[i] * static_cast<float>(k_i8[i]);
        }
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

        // K 侧 scale folding：Q·(s_k K) = s_k (Q·K)，折叠到点积之后（前置 spec §2.6）。
        const float score = partial * k_scale * softmax_scale;

        const float new_m = fmaxf(m, score);
        const float correction = __expf(m - new_m);
        const float p = __expf(score - new_m);
        l = l * correction + p;
#pragma unroll
        for (int i = 0; i < kElemsPerThread; ++i) acc[i] *= correction;

        const int8_t* v_ptr = v_cache + physical_block * v_block_stride +
                              static_cast<int64_t>(pos_in_block) * v_token_stride +
                              static_cast<int64_t>(kv_head_idx) * v_head_stride + lane_id * kElemsPerThread;
        int32_t v_packed = *reinterpret_cast<const int32_t*>(v_ptr);
        int8_t v_i8[kElemsPerThread];
        *reinterpret_cast<int32_t*>(v_i8) = v_packed;

        float v_scale = 0.0f;
        if (lane_id == 0) {
            const float* vs_ptr = v_scales + physical_block * vs_block_stride +
                                  static_cast<int64_t>(pos_in_block) * vs_token_stride +
                                  static_cast<int64_t>(kv_head_idx) * vs_head_stride;
            v_scale = *vs_ptr;
        }
        v_scale = __shfl_sync(0xffffffffu, v_scale, 0);

        // V 侧 scale folding：P·(s_v V) = (P·s_v)·V，折叠进概率权重（前置 spec §2.6）。
        const float weight = p * v_scale;
#pragma unroll
        for (int i = 0; i < kElemsPerThread; ++i) {
            acc[i] += weight * static_cast<float>(v_i8[i]);
        }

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

template <typename scalar_t>
void launch_paged_decode_quantized(PagedDecodeQuantizedParams& params, cudaStream_t stream) {
    const dim3 grid(params.batch, params.num_q_heads);
    const dim3 block(kThreadsPerBlock);
    paged_decode_quantized_kernel<scalar_t><<<grid, block, 0, stream>>>(
        static_cast<const scalar_t*>(params.q_ptr), params.k_cache_ptr, params.v_cache_ptr, params.k_scales_ptr,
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
        launch_paged_decode_quantized<at::BFloat16>(params, stream);
    } else {
        launch_paged_decode_quantized<at::Half>(params, stream);
    }
}

}  // namespace mfa_quant
