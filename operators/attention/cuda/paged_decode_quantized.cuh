#pragma once

// 原生 CUDA 融合 INT8/FP8 scale-only paged decode 的参数、线程映射常量与入口声明。
// 它独立于上游 CuTe M=1 decode；INT8/FP8 共用 16-byte payload 访存和归约，仅 widening 不同。
// 参数描述 Q、分页 payload/FP32 scale、block table 与输出布局；不为其他量化格式提供替代路径。
// head_dim 支持 128 与 256 两档（Qwen3 / Qwen3.5），由 run_* 入口按 head_dim 实例化。

#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>

namespace mfa_quant {

// 线程映射常量，paged_decode_quantized.cu 与 paged_decode_quantized_splitk.cu
// 共用（单核与 split-K 第一阶段用同一套划分，见前者文件头）。
inline constexpr int kThreadsPerWarp = 32;
inline constexpr int kNumWarps = 4;
inline constexpr int kThreadsPerBlock = kThreadsPerWarp * kNumWarps;  // 128
inline constexpr int kBlockSize = 16;                                 // 冻结页长

// token 组映射：kLanesPerToken 个 lane 分摊一个 token 的整行 head_dim，每 lane 每次
// 16 字节向量载入。一个 warp 覆盖 4 个 token；每组仅在 8 个 lane 内做 XOR 归约。
// 组宽不随 head_dim 变：head_dim 增大时每 lane 多做几次 16 字节载入（见 DecodeHeadDim），
// 归约步数、CTA 一步一页的映射与两级 LSE 归并都保持不变。
inline constexpr int kPayloadVecElems = 16;                               // 16 字节 payload
inline constexpr int kLanesPerToken = 8;
inline constexpr int kTokensPerBlock = kThreadsPerBlock / kLanesPerToken;  // 16

static_assert(kThreadsPerWarp % kLanesPerToken == 0, "token 组不得跨 warp，否则归约要过 shared memory");
// 一个 CTA 一步正好吃掉一整页，页内不再有 token 循环；尾页从主循环剥出来单独带谓词，
// 理由见 accumulate_quantized_page。
static_assert(kTokensPerBlock == kBlockSize, "CTA 的 token 组数必须等于页长");

// 支持 D=128/256。每次 8 个 lane 合并读取连续 128 字节：
//   vec 0: [lane0: 0..15] [lane1: 16..31] ... [lane7: 112..127]
//   vec 1: [lane0:128..143] ...              [lane7: 240..255]  (仅 D=256)
// Q、acc 和输出共用 lane_dim_offset，不把每 lane 的两段误当成连续 32 字节。
template <int kHeadDim_>
struct DecodeHeadDim {
    static constexpr int kHeadDim = kHeadDim_;
    static constexpr int kElemsPerThread = kHeadDim / kLanesPerToken;      // 16 或 32
    static constexpr int kVecsPerThread = kElemsPerThread / kPayloadVecElems;  // 1 或 2
    static_assert(kElemsPerThread * kLanesPerToken == kHeadDim, "token 组必须正好覆盖 head_dim");
    static_assert(kVecsPerThread * kPayloadVecElems == kElemsPerThread, "每 lane 必须是整数个 16 字节向量");

    // 第 vec 个向量在 head_dim 上的起始下标。
    __host__ __device__ static constexpr int lane_dim_offset(int vec, int dim_slot) {
        return vec * kLanesPerToken * kPayloadVecElems + dim_slot * kPayloadVecElems;
    }
};

// 每 lane 一次 16 字节对齐向量载入（一条 LDG.E.128），再按 4 字节分组 widening。
// 分组是为了控制寄存器压力：16 个 float 同时活跃会把 q_reg/acc 挤出寄存器；uint4 只占
// 4 个寄存器，消费方逐 word 展开即可。widening 输入是寄存器里的 32-bit 立即值，
// 这里的 memcpy 不产生访存指令，只是避免类型双关。
//
// 调用方必须保证 payload 基址 16 字节对齐（由 kernel.cu 的
// check_paged_decode_quantized_inputs 显式断言；页内所有偏移都是 head_dim 的倍数，
// 段内偏移是 16 的倍数，因此基址对齐即全程对齐）。
__device__ __forceinline__ uint4 load_payload16(const void *ptr) {
    return *reinterpret_cast<const uint4 *>(ptr);
}

template <typename payload_t>
__device__ __forceinline__ float4 widen_payload4(uint32_t packed);

template <>
__device__ __forceinline__ float4 widen_payload4<int8_t>(uint32_t packed) {
    char4 bytes;
    memcpy(&bytes, &packed, sizeof(bytes));
    return make_float4(static_cast<float>(bytes.x), static_cast<float>(bytes.y), static_cast<float>(bytes.z),
                       static_cast<float>(bytes.w));
}

template <>
__device__ __forceinline__ float4 widen_payload4<__nv_fp8_e4m3>(uint32_t packed) {
    __nv_fp8x4_e4m3 quad;
    quad.__x = static_cast<__nv_fp8x4_storage_t>(packed);
    return static_cast<float4>(quad);
}

// 页内线程不变的寻址常量：只有 physical_block 逐页变化，其余在 kernel 开头算一次。
// *_thread_offset 已含本 lane 第 0 个向量的 dim 偏移；后续向量按 lane_dim_offset 的常量步进。
struct PagedDecodeQuantizedPageOffsets {
    int64_t k_block_stride, k_thread_offset;
    int64_t v_block_stride, v_thread_offset;
    int64_t ks_block_stride, ks_thread_offset;
    int64_t vs_block_stride, vs_thread_offset;
};

// 单核与 split-K 共用的一页 online softmax 更新。
//   kPredicated=false: 整页有效，无分支，允许 K/V 和 scale 载入并行。
//   kPredicated=true:  尾页，归约后按 active 返回，未用字节不得参与最终累加。
// 尾页读址仍在张量内，但 FP8 字节可能是 NaN；同组 8 lane 共用 active，不会串到其它组。
// XOR-shuffle 必须在提前返回前完成。仅尾页带谓词，避免主循环的载入被下沉到分支中。
template <typename HD, typename payload_t, bool kPredicated>
__device__ __forceinline__ void accumulate_quantized_page(
    const PagedDecodeQuantizedPageOffsets &off, const payload_t *__restrict__ k_cache,
    const payload_t *__restrict__ v_cache, const float *__restrict__ k_scales,
    const float *__restrict__ v_scales, int64_t physical_block, bool active,
    const float (&q_reg)[HD::kElemsPerThread], float softmax_scale, float &m, float &l,
    float (&acc)[HD::kElemsPerThread]) {
    constexpr int kVecs = HD::kVecsPerThread;
    constexpr int kVecStride = kLanesPerToken * kPayloadVecElems;
    uint4 k_raw[kVecs];
    uint4 v_raw[kVecs];
    const payload_t *k_base = k_cache + physical_block * off.k_block_stride + off.k_thread_offset;
    const payload_t *v_base = v_cache + physical_block * off.v_block_stride + off.v_thread_offset;
#pragma unroll
    for (int vec = 0; vec < kVecs; ++vec) {
        k_raw[vec] = load_payload16(k_base + vec * kVecStride);
        v_raw[vec] = load_payload16(v_base + vec * kVecStride);
    }
    // scale 地址在组内一致，由 8 个 lane 读同一地址（一次广播请求）。
    const float k_scale = k_scales[physical_block * off.ks_block_stride + off.ks_thread_offset];
    const float v_scale = v_scales[physical_block * off.vs_block_stride + off.vs_thread_offset];

    float partial = 0.0f;
#pragma unroll
    for (int vec = 0; vec < kVecs; ++vec) {
        const uint32_t k_words[4] = {k_raw[vec].x, k_raw[vec].y, k_raw[vec].z, k_raw[vec].w};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float4 k_values = widen_payload4<payload_t>(k_words[w]);
            const int base = vec * kPayloadVecElems + w * 4;
            partial += q_reg[base + 0] * k_values.x + q_reg[base + 1] * k_values.y +
                       q_reg[base + 2] * k_values.z + q_reg[base + 3] * k_values.w;
        }
    }
    // 组内归约：kLanesPerToken=8 只需 3 步；组不跨 warp，所以一条指令里 4 个组各自归约，
    // 掩码恒为全 warp。
#pragma unroll
    for (int offset = kLanesPerToken / 2; offset > 0; offset >>= 1)
        partial += __shfl_xor_sync(0xffffffffu, partial, offset);

    if (kPredicated && !active)
        return;

    // K 侧 scale folding：Q·(s_k K) = s_k (Q·K)，折叠到点积之后。
    const float score = partial * k_scale * softmax_scale;

    const float new_m = fmaxf(m, score);
    const float correction = __expf(m - new_m);
    const float p = __expf(score - new_m);
    l = l * correction + p;
#pragma unroll
    for (int i = 0; i < HD::kElemsPerThread; ++i)
        acc[i] *= correction;

    // V 侧 scale folding：P·(s_v V) = (P·s_v)·V，折叠进概率权重。
    const float weight = p * v_scale;
#pragma unroll
    for (int vec = 0; vec < kVecs; ++vec) {
        const uint32_t v_words[4] = {v_raw[vec].x, v_raw[vec].y, v_raw[vec].z, v_raw[vec].w};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float4 v_values = widen_payload4<payload_t>(v_words[w]);
            const int base = vec * kPayloadVecElems + w * 4;
            acc[base + 0] += weight * v_values.x;
            acc[base + 1] += weight * v_values.y;
            acc[base + 2] += weight * v_values.z;
            acc[base + 3] += weight * v_values.w;
        }
    }

    m = new_m;
}

// 单核 decode 与 split-K 第一阶段共用的 CTA 内 kTokensPerBlock 路 LSE 归并，原地把本线程的
// (m, l, acc) 换成整个 CTA 的结果；返回 true 的线程（warp 0 的前 kLanesPerToken 个 lane，
// 每个持有自己 dim_slot 那几段）负责写回。数学与 paged_decode_quantized_merge.py 一致：
// m=max m_i；r_i=exp(m_i-m)；l=Σ l_i r_i；acc=Σ acc_i r_i。
//
// 内含 __syncthreads：CTA 全部线程必须无分支地调用，调用之前不得提前返回。
template <typename HD>
__device__ __forceinline__ bool merge_cta_lse(float &m, float &l, float (&acc)[HD::kElemsPerThread], int dim_slot) {
    constexpr int kElemsPerThread = HD::kElemsPerThread;
    const int warp_id = static_cast<int>(threadIdx.x) / kThreadsPerWarp;
    const int lane_id = static_cast<int>(threadIdx.x) % kThreadsPerWarp;

    // 阶段 1: warp 内把 4 个 token 组 butterfly 成一路——XOR offset 只翻 lane 的高位，dim_slot
    // 不变，所以每个 lane 始终在合并自己那一段 head_dim，不需要 shared memory。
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

    // 阶段 2: kNumWarps 路经 shared memory 合成。butterfly 之后 warp 内 4 个 token 组持有同一份
    // 状态，只让第一组写出，避免四重冗余写；smem_acc 按真实 head_dim 下标存放。
    __shared__ float smem_m[kNumWarps];
    __shared__ float smem_l[kNumWarps];
    __shared__ float smem_acc[kNumWarps][HD::kHeadDim];

    if (lane_id == 0) {
        smem_m[warp_id] = m;
        smem_l[warp_id] = l;
    }
    if (lane_id < kLanesPerToken) {
#pragma unroll
        for (int vec = 0; vec < HD::kVecsPerThread; ++vec) {
#pragma unroll
            for (int i = 0; i < kPayloadVecElems; ++i)
                smem_acc[warp_id][HD::lane_dim_offset(vec, dim_slot) + i] = acc[vec * kPayloadVecElems + i];
        }
    }
    __syncthreads();  // 各 warp 的 (m, l, acc) 对 warp 0 可见。

    if (warp_id != 0 || lane_id >= kLanesPerToken)
        return false;

    m = -1e38f;
#pragma unroll
    for (int w = 0; w < kNumWarps; ++w)
        m = fmaxf(m, smem_m[w]);

    l = 0.0f;
#pragma unroll
    for (int i = 0; i < kElemsPerThread; ++i)
        acc[i] = 0.0f;
#pragma unroll
    for (int w = 0; w < kNumWarps; ++w) {
        const float r = __expf(smem_m[w] - m);
        l += smem_l[w] * r;
#pragma unroll
        for (int vec = 0; vec < HD::kVecsPerThread; ++vec) {
#pragma unroll
            for (int i = 0; i < kPayloadVecElems; ++i)
                acc[vec * kPayloadVecElems + i] += smem_acc[w][HD::lane_dim_offset(vec, dim_slot) + i] * r;
        }
    }
    return true;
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
    int head_dim;  // 128 或 256，其余在入口拒绝
    float softmax_scale;
    bool is_bf16;
    bool is_fp8;
};

// launch 用调用方当前 CUDA stream，内部不做任何主机同步，可被 CUDA graph 捕获。
void run_paged_decode_quantized(PagedDecodeQuantizedParams &params, cudaStream_t stream);

// Split-K 第一阶段：1 CTA = (batch, q_head, split)，只扫描本 split 的 KV 区间。
//   交错 token 子集 -> CTA 内合并 (m, l, acc) -> partial_out / partial_lse
// host 必须将 kv_per_split 按 block_size 对齐，使 tile 不跨物理页；与 Triton 分片规则一致。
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
    int head_dim;  // 同 PagedDecodeQuantizedParams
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
