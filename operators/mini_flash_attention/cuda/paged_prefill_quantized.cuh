// INT8/FP8 scale-only paged prefill 的 tiled 实现：把量化 payload 接进本仓库既有的 CuTe
// prefill 模板（prefill.cuh），复用它的 ldmatrix + mma.m16n8k16、online softmax 与
// 右对齐 causal mask，只替换 K/V 的 shared memory 填充方式。
//
// 它取代的是「一个 CTA 算一行输出」的 SIMT 映射：那种映射下 kBlockM 行 query 各自重扫
// 一遍可见 KV，KV 的读取与反量化被放大 kBlockM 倍，且每 token 都要 5 次 warp shuffle 归约
// 一个标量点积。这里一个 CTA 负责 kBlockM 行 query，K/V tile 在 smem 中被这 kBlockM 行共享。
//
// 数值口径：payload 与 FP32 scale 的乘积在写入 smem 时舍入到 Element（fp16/bf16），QK 与 PV
// 的累加仍是 FP32。这与 Triton backend 的 consumer-fused read 一致，但不同于被取代的 SIMT
// 实现（那条路径全程 FP32），因此两者不是逐位等价，判据是数值容差而非 bit-exact。
#pragma once

#include <cuda_fp8.h>
#include <cute/tensor.hpp>

#include "flash.h"
#include "prefill.cuh"
#include "traits.h"

namespace mfa {
namespace prefill_quant {

using namespace cute;

// 量化 paged prefill 的参数。Q/O 寻址、cu_seqlens、causal 与 softmax scale 全部复用
// ForwardParams；K/V 改由 payload + scale 两套页描述。入口已校验 K 与 V 的 payload 形状
// 完全一致，因此两者共用同一组 stride。
struct Params {
    ForwardParams base;

    const void *__restrict__ k_payload;
    const void *__restrict__ v_payload;
    const float *__restrict__ k_scales;
    const float *__restrict__ v_scales;

    int64_t payload_block_stride;  // payload (num_blocks, page, kv_heads, head_dim):(bs, rs, hs, 1)
    int64_t payload_row_stride;
    int64_t payload_head_stride;
    int64_t scale_block_stride;    // scale   (num_blocks, page, kv_heads):(bs, rs, 1)
    int64_t scale_row_stride;

    int num_blocks;
    int max_blocks;
    int page_shift;  // log2(page_block_size)，入口保证 page_block_size 是 2 的幂
    int page_mask;   // page_block_size - 1
};

// metadata 常驻 CUDA，可在 CUDA graph 下重放。非法 prefix sum 或 page ID 在越界解引用前
// trap，不做 host readback，避免为了校验而引入同步。
__device__ __forceinline__ void require_valid_metadata(bool condition) {
    if (!condition) asm volatile("trap;");
}

// 一个 kBlockN x kHeadDim 的 K 或 V tile：反量化后写入 shared memory。smem layout 与
// swizzle 与 prefill::Key / prefill::Value 完全一致，所以 Score 的 ldmatrix 与
// Output::accum 的 LDSM_T 可以原样复用。
//
// 与原精度路径的两点差异：
//   1. cp.async 不能在搬运途中做 payload -> Element 的转换，这里是
//      ld.global -> 反量化 -> st.shared 的同步搬运，没有 K/V 双缓冲重叠。
//   2. 逐行解 block table，一个 tile 允许跨多个物理页。原精度 Key/Value 每个 tile 只解一次
//      表（见 static_switch.h 中 PAGED_BLOCK_N_SWITCH 的说明），因此必须
//      kBlockN <= page_block_size；本实现没有这个约束，kBlockN 与页大小解耦。
template <typename KernelTraits, typename Payload>
class QuantTile {
   public:
    using Element = typename KernelTraits::Element;

    using SmemShape = Shape<Int<KernelTraits::kBlockN>, Int<KernelTraits::kHeadDim>>;
    using SmemLayout = Layout<SmemShape, Stride<Int<KernelTraits::kHeadDim>, _1>>;
    using SmemTensor = decltype(make_tensor(make_smem_ptr<Element>(nullptr), SmemLayout{}));

    // 每线程一次搬 8 个元素：写侧是 16 字节 st.shared，正好等于 SmemSwizzle 的 MBase=3
    // 粒度，因此 8 元素组在 swizzle 后仍然连续；读侧是 8 字节 payload load。
    static constexpr int kElemsPerThread = 8;
    static constexpr int kTileElems = KernelTraits::kBlockN * KernelTraits::kHeadDim;
    static_assert(kTileElems % (KernelTraits::kNThreads * kElemsPerThread) == 0,
                  "kBlockN * kHeadDim 必须被 (线程数 * 8) 整除，否则搬运循环会漏行");

    __device__ QuantTile(const void *payload, const float *scales, Element *smem)
        : payload_(static_cast<const Payload *>(payload)),
          scales_(scales),
          smem_(make_tensor(make_smem_ptr(smem), SmemLayout{})) {}

    // 反量化整块 tile。token 超出 seqlen_k 的行写 0 并跳过查表——这些列随后由
    // Score::set_mask 掩成 -inf，此处只需保证不越界读页。
    __device__ void load(const Params &params, int seqlen_k, int nbidx, const int32_t *table, int kv_head) {
        constexpr int kHeadDim = KernelTraits::kHeadDim;
        const int token_base = nbidx * KernelTraits::kBlockN;

#pragma unroll
        for (int i = 0; i < kTileElems; i += KernelTraits::kNThreads * kElemsPerThread) {
            const int idx = i + static_cast<int>(threadIdx.x) * kElemsPerThread;
            const int row = idx / kHeadDim;
            const int col = idx % kHeadDim;
            const int token = token_base + row;

            __align__(16) Element vals[kElemsPerThread];
            if (token < seqlen_k) {
                const int logical = token >> params.page_shift;
                require_valid_metadata(logical < params.max_blocks);
                const int64_t page = table[logical];
                require_valid_metadata(page >= 0 && page < params.num_blocks);
                const int64_t in_page = token & params.page_mask;

                const int64_t payload_base = page * params.payload_block_stride +
                                             in_page * params.payload_row_stride +
                                             int64_t(kv_head) * params.payload_head_stride;
                const float scale =
                    scales_[page * params.scale_block_stride + in_page * params.scale_row_stride + kv_head];

                const uint2 raw = *reinterpret_cast<const uint2 *>(payload_ + payload_base + col);
                const Payload *packed = reinterpret_cast<const Payload *>(&raw);
#pragma unroll
                for (int e = 0; e < kElemsPerThread; ++e)
                    vals[e] = static_cast<Element>(static_cast<float>(packed[e]) * scale);
            } else {
#pragma unroll
                for (int e = 0; e < kElemsPerThread; ++e) vals[e] = static_cast<Element>(0.f);
            }
            *reinterpret_cast<int4 *>(&smem(row, col)) = *reinterpret_cast<const int4 *>(vals);
        }
    }

    __forceinline__ __device__ const Element &smem(unsigned int row, unsigned int col) const {
        typename KernelTraits::SmemSwizzle swizzle;
        auto swizzled_col = swizzle(row * size<1>(smem_) + col) % size<1>(smem_);
        return smem_(row, swizzled_col);
    }

    __forceinline__ __device__ Element &smem(unsigned int row, unsigned int col) {
        return const_cast<Element &>(std::as_const(*this).smem(row, col));
    }

   private:
    const Payload *__restrict__ payload_;
    const float *__restrict__ scales_;
    SmemTensor smem_;
};

}  // namespace prefill_quant

// 一个 CTA 负责 (kBlockM 行 query, 一个 q_head, 一个序列)，K/V tile 在 smem 中被这 kBlockM
// 行共享。grid.x 由 host 按不依赖 device 数据的上界给出，超出本序列 query 长度的 tile 在
// 入口退出——这样 grid 与 cu_seqlens 的取值无关，CUDA graph 重放时换 partition 依然正确。
template <typename KernelTraits, typename Payload>
__global__ __launch_bounds__(KernelTraits::kNThreads) void paged_prefill_quantized_kernel(
    __grid_constant__ const prefill_quant::Params params) {
    using Element = typename KernelTraits::Element;
    using namespace mfa::prefill;
    using prefill_quant::require_valid_metadata;

    constexpr int kBlockM = KernelTraits::kBlockM;
    constexpr int kBlockN = KernelTraits::kBlockN;

    const int m_block_idx = blockIdx.x;
    const int head_idx = blockIdx.y;
    const int batch_idx = blockIdx.z;

    // 阶段 1: 解析 device 上的 prefix sum，定位本 CTA 的 query 行区间与可见 KV 长度。
    Context<KernelTraits> ctx(params.base, batch_idx, head_idx, m_block_idx);
    require_valid_metadata(ctx.actual_seqlen_q > 0 && ctx.actual_seqlen_k >= ctx.actual_seqlen_q);
    if (ctx.actual_seqlen_q <= m_block_idx * kBlockM) return;

    extern __shared__ char smem_data[];
    Element *smem_ptr = reinterpret_cast<Element *>(smem_data);

    Query<KernelTraits> Q(ctx, params.base, smem_ptr);
    uint32_t offset = size(typename Query<KernelTraits>::SmemLayout{});
    prefill_quant::QuantTile<KernelTraits, Payload> K(params.k_payload, params.k_scales, smem_ptr + offset);
    offset += size(typename prefill_quant::QuantTile<KernelTraits, Payload>::SmemLayout{});
    prefill_quant::QuantTile<KernelTraits, Payload> V(params.v_payload, params.v_scales, smem_ptr + offset);
    // O 复用 Q 的 smem：循环结束后 Q 不再被读，与原精度 kernel 同一套复用。
    Output<KernelTraits> O(ctx, params.base, smem_ptr);
    Softmax<KernelTraits> softmax{};

    const int32_t *table = static_cast<const int32_t *>(params.base.block_table) +
                           int64_t(batch_idx) * params.base.block_table_batch_stride;
    const int kv_head = head_idx / params.base.kv_group_size;

    // 本轮只送新 token 作为 query，K/V 是 cached+new 的全量，故 query 局部行 i 的真实位置
    // 是 causal_offset + i；n_block_max 必须跟着右移，否则会漏算 cached 前缀所在的 tile。
    const int causal_offset = ctx.actual_seqlen_k - ctx.actual_seqlen_q;
    const int n_block_max = min(cute::ceil_div(ctx.actual_seqlen_k, kBlockN),
                                cute::ceil_div(causal_offset + (m_block_idx + 1) * kBlockM, kBlockN));

    // 阶段 2: Q tile 一次搬入 smem，之后整个 KV 循环共享。
    Q.copy_gmem_to_smem(ctx);
    cute::cp_async_fence();
    cute::cp_async_wait<0>();
    __syncthreads();  // 保证 Q 已完整落地并对整个 CTA 可见后再进入 MMA。

    // 阶段 3: 沿 KV 方向流式 tile，逐 tile 反量化 -> QK -> online softmax -> PV。
    for (int nbidx = 0; nbidx < n_block_max; ++nbidx) {
        K.load(params, ctx.actual_seqlen_k, nbidx, table, kv_head);
        V.load(params, ctx.actual_seqlen_k, nbidx, table, kv_head);
        __syncthreads();  // 保证 K/V tile 对整个 CTA 可见后再做 ldmatrix。

        Score<KernelTraits> score(Q, K);
        score.set_mask(m_block_idx * kBlockM, nbidx * kBlockN, ctx.actual_seqlen_k, /*is_causal=*/true, causal_offset);
        softmax.update(score, params.base.softmax_scale_log2);
        O.accum(softmax.rescale(), score.score(), V);

        __syncthreads();  // 下一轮覆写 K/V smem 前，保证本轮 ldmatrix 已全部读完。
    }

    // 阶段 4: 归一化并写回。O 的 smem 与 Q 复用，写完后需全 CTA 可见才能向 gmem 拷贝。
    softmax.reduce_sum_expsum();
    O.normalize(softmax.expsum());
    O.copy_rmem_to_smem();
    __syncthreads();
    O.copy_smem_to_gmem(ctx);
}

}  // namespace mfa
