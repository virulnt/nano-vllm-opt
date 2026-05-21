// 原生 CUDA 融合量化（INT8）paged decode 的 split-K 第一阶段（T10，迁移 spec §3.6.4）。
//
// 与 paged_decode_quantized.cu 的单核路径共用同一线程映射（4 warp、交错 token
// 子集、warp 内 __shfl_xor_sync 归约、CTA 内四路 LSE 合并，见该文件文件头），
// 唯一差别是每个 CTA 只在 [split*kv_per_split, min((split+1)*kv_per_split,
// context_len)) 这个子区间内循环，并把结果写成 (partial_out, partial_lse) 而不是
// 直接除法得到最终输出——第二阶段的跨 split 归并见 paged_decode_quantized_merge.cu。
//
// kv_per_split 必须由主机侧按 block_size 对齐（ceil 到 block_size 的整数倍），
// 保证一个 warp 循环内的物理块查找不会让同一个 split 内的 tile 跨两个物理页；
// 这个约束与 Triton 版 paged_decode_quantized_splitk.py 完全一致。




namespace mfa_quant {

namespace {

// split-K 第一阶段：一个 CTA 负责一个 (batch, q_head, split)，四个 warp 交错扫描该 split 的 token。
// 每 lane 持有 D=128 中连续四维，warp 内完成 QK 归约和 online softmax；CTA 仅归并本 split。
// 输出为 [B, split, H, D] partial_out 和 [B, split, H] FP32 partial_lse，供第二阶段重标定归并。
// kv_per_split 已由 host 对齐到物理 page，故 token 区间内的 block_table 寻址不跨页。
template <typename scalar_t>
__global__ void paged_decode_quantized_splitk_kernel(
    const scalar_t* __restrict__ q,
    const int8_t* __restrict__ k_cache,
    const int8_t* __restrict__ v_cache,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    scalar_t* __restrict__ partial_out,
    float* __restrict__ partial_lse,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ context_lens,
    int64_t q_batch_stride, int64_t q_head_stride,
    int64_t k_block_stride, int64_t k_token_stride, int64_t k_head_stride,
    int64_t v_block_stride, int64_t v_token_stride, int64_t v_head_stride,
    int64_t ks_block_stride, int64_t ks_token_stride, int64_t ks_head_stride,
    int64_t vs_block_stride, int64_t vs_token_stride, int64_t vs_head_stride,
    int64_t po_batch_stride, int64_t po_split_stride, int64_t po_head_stride,
    int64_t pl_batch_stride, int64_t pl_split_stride,
    int64_t block_table_batch_stride,
    int num_q_heads, int num_kv_heads, int kv_per_split,
    float softmax_scale) {
    const int batch_idx = blockIdx.x;
    const int q_head_idx = blockIdx.y;
    const int split_idx = blockIdx.z;
    const int kv_head_idx = q_head_idx * num_kv_heads / num_q_heads;

    const int warp_id = static_cast<int>(threadIdx.x) / kThreadsPerWarp;
    const int lane_id = static_cast<int>(threadIdx.x) % kThreadsPerWarp;

    const int context_len = context_lens[batch_idx];
    const int split_start = split_idx * kv_per_split;
    const int split_end = min(split_start + kv_per_split, context_len);

    // 阶段 1: 每 lane 将其连续四维 Q 常驻寄存器，后续 token 循环复用。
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

    // 阶段 2: 各 warp 在自己的交错 token 子集内更新 online softmax 和 FP32 PV 累加器。
    for (int token = split_start + warp_id; token < split_end; token += kNumWarps) {
        const int logical_block = token / 16;  // v1 冻结 block_size=16
        const int pos_in_block = token % 16;
        const int64_t physical_block = static_cast<int64_t>(table_row[logical_block]);

        const int8_t* k_ptr = k_cache + physical_block * k_block_stride +
                              static_cast<int64_t>(pos_in_block) * k_token_stride +
                              static_cast<int64_t>(kv_head_idx) * k_head_stride + lane_id * kElemsPerThread;
        int32_t k_packed = *reinterpret_cast<const int32_t*>(k_ptr);
        int8_t k_i8[kElemsPerThread];

        float partial = 0.0f;
#pragma unroll
        for (int i = 0; i < kElemsPerThread; ++i) {
            partial += q_reg[i] * static_cast<float>(k_i8[i]);
        }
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

        float v_scale = 0.0f;
        if (lane_id == 0) {
            const float* vs_ptr = v_scales + physical_block * vs_block_stride +
                                  static_cast<int64_t>(pos_in_block) * vs_token_stride +
                                  static_cast<int64_t>(kv_head_idx) * vs_head_stride;
            v_scale = *vs_ptr;
        }
        v_scale = __shfl_sync(0xffffffffu, v_scale, 0);

        const float weight = p * v_scale;
#pragma unroll
        for (int i = 0; i < kElemsPerThread; ++i) {
            acc[i] += weight * static_cast<float>(v_i8[i]);
        }

        m = new_m;
    }

    // 阶段 3: 将四个 warp 的局部状态写入 shared memory，归并成本 split 的 (m, l, acc)。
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
    __syncthreads();  // warp 0 读取前等待其余 warp 的 m/l/acc 分片全部对 CTA 可见。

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

        // 阶段 4: 写出可重标定的 split 部分结果；空 split（split_start >= context_len）时，
        // final_l==0，partial_out 写 0，
        // lse 写 -1e38 有限哨兵（不是 -inf）——与 Triton 版 paged_decode_quantized_
        // splitk.py 的空 split 约定完全一致，第二阶段归并按同一数学处理它。
        const bool split_empty = final_l <= 0.0f;
        const float safe_l = split_empty ? 1.0f : final_l;
        scalar_t* po_row = partial_out + static_cast<int64_t>(batch_idx) * po_batch_stride +
                           static_cast<int64_t>(split_idx) * po_split_stride +
                           static_cast<int64_t>(q_head_idx) * po_head_stride;
#pragma unroll
        for (int i = 0; i < kElemsPerThread; ++i) {
            po_row[lane_id * kElemsPerThread + i] = static_cast<scalar_t>(final_acc[i] / safe_l);
        }
        if (lane_id == 0) {
            const int64_t pl_offset = static_cast<int64_t>(batch_idx) * pl_batch_stride +
                                      static_cast<int64_t>(split_idx) * pl_split_stride +
                                      static_cast<int64_t>(q_head_idx);
            partial_lse[pl_offset] = split_empty ? -1e38f : (final_m + logf(final_l));
        }
    }
}

template <typename scalar_t>
void launch_paged_decode_quantized_splitk(PagedDecodeQuantizedSplitKParams& params, cudaStream_t stream) {
    const dim3 grid(params.batch, params.num_q_heads, params.num_splits);
    const dim3 block(kThreadsPerBlock);
    paged_decode_quantized_splitk_kernel<scalar_t><<<grid, block, 0, stream>>>(
        static_cast<const scalar_t*>(params.q_ptr), params.k_cache_ptr, params.v_cache_ptr, params.k_scales_ptr,
        params.v_scales_ptr, static_cast<scalar_t*>(params.partial_out_ptr), params.partial_lse_ptr,
        params.block_table_ptr, params.context_lens_ptr, params.q_batch_stride, params.q_head_stride,
        params.k_block_stride, params.k_token_stride, params.k_head_stride, params.v_block_stride,
        params.v_token_stride, params.v_head_stride, params.ks_block_stride, params.ks_token_stride,
        params.ks_head_stride, params.vs_block_stride, params.vs_token_stride, params.vs_head_stride,
        params.po_batch_stride, params.po_split_stride, params.po_head_stride, params.pl_batch_stride,
        params.pl_split_stride, params.block_table_batch_stride, params.num_q_heads, params.num_kv_heads,
        params.kv_per_split, params.softmax_scale);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

void run_paged_decode_quantized_splitk(PagedDecodeQuantizedSplitKParams& params, cudaStream_t stream) {
    if (params.is_bf16) {
        launch_paged_decode_quantized_splitk<at::BFloat16>(params, stream);
    } else {
        launch_paged_decode_quantized_splitk<at::Half>(params, stream);
    }
}

}  // namespace mfa_quant
