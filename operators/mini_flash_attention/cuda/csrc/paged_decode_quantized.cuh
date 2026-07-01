#pragma once

// 原生 CUDA 融合量化（INT8）paged decode attention 的参数与入口声明。
//
// 与 decode.cuh（CuTe FlashAttention）完全独立：本文件不依赖 CuTe，也不被
// decode.cuh 引用。选择另开一条 SIMT 路径而不是在 CuTe decode 里加 INT8 特化，
// 理由见迁移 spec §3.6.1——decode 的 M=1 下 MMA tile 利用率上限约 6%，且
// CuTe 的 cp.async 通道按 Element（half）类型走，INT8 payload 需要先反量化才能
// 进管线，会打断它赖以工作的流水线设计。

#include <cstdint>
#include <cuda_runtime.h>

namespace mfa_quant {

// 线程映射常量，paged_decode_quantized.cu 与 paged_decode_quantized_splitk.cu
// 共用（单核与 split-K 第一阶段用同一套 warp/lane 划分，见前者文件头）。
inline constexpr int kThreadsPerWarp = 32;
inline constexpr int kNumWarps = 4;
inline constexpr int kThreadsPerBlock = kThreadsPerWarp * kNumWarps;  // 128
inline constexpr int kHeadDim = 128;                                   // v1 冻结值
inline constexpr int kElemsPerThread = kHeadDim / kThreadsPerWarp;     // 4，一次 int32 读入

struct PagedDecodeQuantizedParams {
    using index_t = int64_t;

    const void* __restrict__ q_ptr;            // (batch, num_q_heads, head_dim) fp16/bf16
    const int8_t* __restrict__ k_cache_ptr;     // (num_blocks, block_size, num_kv_heads, head_dim) int8
    const int8_t* __restrict__ v_cache_ptr;     // 同 k_cache_ptr
    const float* __restrict__ k_scales_ptr;     // (num_blocks, block_size, num_kv_heads) fp32
    const float* __restrict__ v_scales_ptr;     // 同 k_scales_ptr
    void* __restrict__ out_ptr;                 // (batch, num_q_heads, head_dim)，与 q 同 dtype
    const int32_t* __restrict__ block_table_ptr;   // (batch, max_blocks) int32
    const int32_t* __restrict__ context_lens_ptr;  // (batch,) int32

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
};

// launch 用调用方当前 CUDA stream，内部不做任何主机同步，可被 CUDA graph 捕获。
void run_paged_decode_quantized(PagedDecodeQuantizedParams& params, cudaStream_t stream);

// Split-K 第一阶段（T10）：每个 (batch, q_head, split) 一个 CTA，只在
// [split*kv_per_split, min((split+1)*kv_per_split, context_len)) 范围内跑在线
// softmax，写出 partial_out/partial_lse（与线程映射同 paged_decode_quantized.cu
// 文件头一致：4 warp 交错 token 子集、CTA 内四路合并成该 split 自己的
// (m, l, acc)）。kv_per_split 必须由主机侧按 block_size 对齐，保证一个 tile
// 不跨两个物理页（与 paged_decode_quantized_splitk.py 同一约束）。
struct PagedDecodeQuantizedSplitKParams {
    using index_t = int64_t;

    const void* __restrict__ q_ptr;
    const int8_t* __restrict__ k_cache_ptr;
    const int8_t* __restrict__ v_cache_ptr;
    const float* __restrict__ k_scales_ptr;
    const float* __restrict__ v_scales_ptr;
    void* __restrict__ partial_out_ptr;         // (batch, splits, num_q_heads, head_dim)，与 q 同 dtype
    float* __restrict__ partial_lse_ptr;        // (batch, splits, num_q_heads) fp32
    const int32_t* __restrict__ block_table_ptr;
    const int32_t* __restrict__ context_lens_ptr;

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
};

void run_paged_decode_quantized_splitk(PagedDecodeQuantizedSplitKParams& params, cudaStream_t stream);

// LSE 归并第二阶段（T11）：把 split-K 第一阶段的 partial_out/partial_lse 归并成
// 最终输出，数学与 paged_decode_quantized_merge.py（Triton 版）一致：
// m=max_s L_s；w_s=exp(L_s-m)；out=sum_s w_s O_s / sum_s w_s。
struct PagedDecodeQuantizedMergeParams {
    using index_t = int64_t;

    const void* __restrict__ partial_out_ptr;   // (batch, splits, num_q_heads, head_dim)
    const float* __restrict__ partial_lse_ptr;  // (batch, splits, num_q_heads)
    void* __restrict__ out_ptr;                 // (batch, num_q_heads, head_dim)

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

void run_paged_decode_quantized_merge(PagedDecodeQuantizedMergeParams& params, cudaStream_t stream);

}  // namespace mfa_quant
