#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace mfa {

struct ForwardParams {
    using index_t = int64_t;

    void *__restrict__ q_ptr;
    void *__restrict__ k_ptr;
    void *__restrict__ v_ptr;
    void *__restrict__ o_ptr;

    // q_batch_stride 只在 dense（非 varlen）路径有意义：varlen 用 cu_seqlens_q 定位序列
    // 起点，此时该字段保持 0。上游工作树曾把它从结构体删掉，但 api.cpp / prefill.cuh /
    // decode.cuh 三处仍在读，源树因此无法编译；迁入本仓库时按三处调用点恢复该字段。
    index_t q_batch_stride;
    index_t q_head_stride;
    index_t q_row_stride;

    index_t k_batch_stride;
    index_t k_head_stride;
    index_t k_row_stride;

    index_t v_batch_stride;
    index_t v_head_stride;
    index_t v_row_stride;

    index_t o_batch_stride;
    index_t o_head_stride;
    index_t o_row_stride;

    bool is_causal;
    int window_size_left;
    int window_size_right;

    int heads;          // query head 数
    int kv_heads;       // key/value head 数
    int kv_group_size;  // heads / kv_heads

    int batch;  // batch 大小
    int seqlen_q;
    int seqlen_k;

    int head_dim;
    float softmax_scale;
    float softmax_scale_log2;

    bool is_bf16;

    // varlen/continuous batching 的 Q/K prefix sum, 形状均为 [batch+1].
    int *__restrict__ cu_seqlens_q;
    int *__restrict__ cu_seqlens_k;
    int max_seqlen_q;  // batch 内 Q 的最大序列长
    int max_seqlen_k;  // batch 内 K 的最大序列长

    void *__restrict__ block_table;  // 可选 paged-KV block table
    int block_table_batch_stride;
    int page_block_size;
    size_t k_cache_block_stride;  // KV cache 相邻物理块的 stride
    size_t v_cache_block_stride;

    int *__restrict__ seqlens_k;

    int num_splits;  // KV cache 的 split 数

    // softmax 累加状态的指针.
    void *__restrict__ softmax_lse_ptr;
    void *__restrict__ softmax_lseaccum_ptr;

    void *__restrict__ oaccum_ptr;
};

void run_flash_attention_forward(ForwardParams &params, cudaStream_t stream);
void run_flash_attention_with_kv_cache(ForwardParams &params, cudaStream_t stream);

}  // namespace mfa
