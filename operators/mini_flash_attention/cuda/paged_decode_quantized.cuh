#pragma once

// 原生 CUDA 融合量化（INT8/FP8）paged decode attention 的参数与入口声明。
//
// 与 decode.cuh（CuTe FlashAttention）完全独立：decode 的 M=1 不适合把分页寻址、
// per-token scale 与 online softmax 强行改写成 GEMM。INT8 与 FP8 payload 都是 1 byte，
// 因而共享同一套 warp 协作访存和归约；仅 4-byte payload 向量的 widening 不同。

#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>

namespace mfa_quant {

// 线程映射常量，paged_decode_quantized.cu 与 paged_decode_quantized_splitk.cu
// 共用（单核与 split-K 第一阶段用同一套 warp/lane 划分，见前者文件头）。
inline constexpr int kThreadsPerWarp = 32;
inline constexpr int kNumWarps = 4;
inline constexpr int kThreadsPerBlock = kThreadsPerWarp * kNumWarps;  // 128
inline constexpr int kHeadDim = 128;                                  // v1 冻结值
inline constexpr int kElemsPerThread = kHeadDim / kThreadsPerWarp;    // 4，一次 32-bit 读入

// 每 lane 读取连续 4-byte payload。FP8 用 CUDA 的 x4 widening，一次转换成 float4；
// INT8 保持同一访存粒度，确保两种格式只有转换指令不同，线程映射与 scale 数学相同。
template <typename payload_t>
__device__ __forceinline__ float4 load_payload4(const payload_t *ptr);

template <>
__device__ __forceinline__ float4 load_payload4<int8_t>(const int8_t *ptr) {
    char4 packed;
    memcpy(&packed, ptr, sizeof(packed));
    return make_float4(static_cast<float>(packed.x), static_cast<float>(packed.y), static_cast<float>(packed.z),
                       static_cast<float>(packed.w));
}

template <>
__device__ __forceinline__ float4 load_payload4<__nv_fp8_e4m3>(const __nv_fp8_e4m3 *ptr) {
    __nv_fp8x4_e4m3 packed;
    memcpy(&packed.__x, ptr, sizeof(packed.__x));
    return static_cast<float4>(packed);
}

struct PagedDecodeQuantizedParams {
    using index_t = int64_t;

    const void *__restrict__ q_ptr;                // (batch, num_q_heads, head_dim) fp16/bf16
    const void *__restrict__ k_cache_ptr;          // (num_blocks, block_size, num_kv_heads, head_dim) int8/E4M3FN
    const void *__restrict__ v_cache_ptr;          // 同 k_cache_ptr
    const float *__restrict__ k_scales_ptr;        // (num_blocks, block_size, num_kv_heads) fp32
    const float *__restrict__ v_scales_ptr;        // 同 k_scales_ptr
    void *__restrict__ out_ptr;                    // (batch, num_q_heads, head_dim)，与 q 同 dtype
    const int32_t *__restrict__ block_table_ptr;   // (batch, max_blocks) int32
    const int32_t *__restrict__ context_lens_ptr;  // (batch,) int32

    index_t q_batch_stride;
    index_t q_head_stride;
    index_t k_block_stride;
    index_t k_token_stride;
    index_t k_head_stride;
    index_t v_block_stride;
    index_t v_token_stride;
    index_t v_head_stride;
    index_t ks_block_stride;
    index_t ks_token_stride;
    index_t ks_head_stride;
    index_t vs_block_stride;
    index_t vs_token_stride;
    index_t vs_head_stride;
    index_t o_batch_stride;
    index_t o_head_stride;
    index_t block_table_batch_stride;

    int batch;
    int num_q_heads;
    int num_kv_heads;
    float softmax_scale;
    bool is_bf16;
    bool is_fp8;
};

// launch 用调用方当前 CUDA stream，内部不做任何主机同步，可被 CUDA graph 捕获。
void run_paged_decode_quantized(PagedDecodeQuantizedParams &params, cudaStream_t stream);

// Split-K 第一阶段：每个 (batch, q_head, split) 一个 CTA，只在
// [split*kv_per_split, min((split+1)*kv_per_split, context_len)) 范围内跑在线
// softmax，写出 partial_out/partial_lse（与线程映射同 paged_decode_quantized.cu
// 文件头一致：4 warp 交错 token 子集、CTA 内四路合并成该 split 自己的
// (m, l, acc)）。kv_per_split 必须由主机侧按 block_size 对齐，保证一个 tile
// 不跨两个物理页（与 paged_decode_quantized_splitk.py 同一约束）。
struct PagedDecodeQuantizedSplitKParams {
    using index_t = int64_t;

    const void *__restrict__ q_ptr;
    const void *__restrict__ k_cache_ptr;
    const void *__restrict__ v_cache_ptr;
    const float *__restrict__ k_scales_ptr;
    const float *__restrict__ v_scales_ptr;
    void *__restrict__ partial_out_ptr;   // (batch, splits, num_q_heads, head_dim)，与 q 同 dtype
    float *__restrict__ partial_lse_ptr;  // (batch, splits, num_q_heads) fp32
    const int32_t *__restrict__ block_table_ptr;
    const int32_t *__restrict__ context_lens_ptr;

    index_t q_batch_stride;
    index_t q_head_stride;
    index_t k_block_stride;
    index_t k_token_stride;
    index_t k_head_stride;
    index_t v_block_stride;
    index_t v_token_stride;
    index_t v_head_stride;
    index_t ks_block_stride;
    index_t ks_token_stride;
    index_t ks_head_stride;
    index_t vs_block_stride;
    index_t vs_token_stride;
    index_t vs_head_stride;
    index_t po_batch_stride;
    index_t po_split_stride;
    index_t po_head_stride;
    index_t pl_batch_stride;
    index_t pl_split_stride;
    index_t block_table_batch_stride;

    int batch;
    int num_q_heads;
    int num_kv_heads;
    int num_splits;
    int kv_per_split;
    float softmax_scale;
    bool is_bf16;
    bool is_fp8;
};

void run_paged_decode_quantized_splitk(PagedDecodeQuantizedSplitKParams &params, cudaStream_t stream);

// LSE 归并第二阶段：把 split-K 第一阶段的 partial_out/partial_lse 归并成
// 最终输出，数学与 paged_decode_quantized_merge.py（Triton 版）一致：
// m=max_s L_s；w_s=exp(L_s-m)；out=sum_s w_s O_s / sum_s w_s。
struct PagedDecodeQuantizedMergeParams {
    using index_t = int64_t;

    const void *__restrict__ partial_out_ptr;   // (batch, splits, num_q_heads, head_dim)
    const float *__restrict__ partial_lse_ptr;  // (batch, splits, num_q_heads)
    void *__restrict__ out_ptr;                 // (batch, num_q_heads, head_dim)

    index_t po_batch_stride;
    index_t po_split_stride;
    index_t po_head_stride;
    index_t pl_batch_stride;
    index_t pl_split_stride;
    index_t o_batch_stride;
    index_t o_head_stride;

    int batch;
    int num_q_heads;
    int num_splits;
    int head_dim;
    bool is_bf16;
};

void run_paged_decode_quantized_merge(PagedDecodeQuantizedMergeParams &params, cudaStream_t stream);

}  // namespace mfa_quant
