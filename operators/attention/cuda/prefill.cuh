// mini-flash-attention CUDA extension 使用的 CuTe FP16/BF16 prefill 模板。
// 注意力结构源自上游 mini-flash-attention；本头文件仅含本地模板代码，校验、绑定和
// cache 所有权仍由 kernel.cu/engine 负责。
// 它通过 ForwardParams 支持 dense 与原精度 paged KV；量化 paged prefill 有独立原生实现，
// 只能显式选择，不能回退到本模板。
#pragma once

#include <cuda/std/limits>
#include <cute/arch/copy_sm90.hpp>
#include <cute/tensor.hpp>
#include "flash.h"
#include "utils.cuh"

using namespace cute;

namespace mfa {

namespace prefill {

template <typename KernelTraits>
class Context {
   public:
    using Element = typename KernelTraits::Element;

    __device__ Context(const ForwardParams &params, const int batch_idx, const int head_idx, const int block_m_idx) {
        if constexpr (KernelTraits::is_varlen) {
            // varlen 路径通过 prefix sum 定位当前序列.
            q_row_offset = params.cu_seqlens_q[batch_idx];
            k_row_offset = params.cu_seqlens_k[batch_idx];
            actual_seqlen_q = params.cu_seqlens_q[batch_idx + 1] - q_row_offset;
            actual_seqlen_k = params.cu_seqlens_k[batch_idx + 1] - k_row_offset;
        } else {
            // 定长路径从 batch 内起点读取.
            q_row_offset = 0;
            k_row_offset = 0;
            actual_seqlen_q = params.seqlen_q;
            actual_seqlen_k = params.seqlen_k;
        }
    }

    __device__ Element *get_q_gmem_ptr(const ForwardParams &params, int batch_idx, int head_idx,
                                       int block_m_idx) const {
        size_t offset;
        if constexpr (KernelTraits::is_varlen) {
            // varlen 数据布局为 [total_tokens, heads, dim].
            offset = (q_row_offset + block_m_idx * KernelTraits::kBlockM) * params.q_row_stride +
                     head_idx * params.q_head_stride;
        } else {
            offset = batch_idx * params.q_batch_stride + head_idx * params.q_head_stride +
                     block_m_idx * KernelTraits::kBlockM * params.q_row_stride;
        }
        return static_cast<Element *>(params.q_ptr) + offset;
    }

    __device__ Element *get_k_gmem_ptr(const ForwardParams &params, int batch_idx, int head_idx,
                                       int block_n_idx) const {
        const int kv_head_idx = head_idx / params.kv_group_size;
        size_t offset;
        if constexpr (KernelTraits::is_varlen) {
            if (params.block_table) {
                const int *block_table_ptr =
                    static_cast<const int *>(params.block_table) + batch_idx * params.block_table_batch_stride;
                const int block_table_idx = block_n_idx * KernelTraits::kBlockN / params.page_block_size;
                const int block_table_offset =
                    block_n_idx * KernelTraits::kBlockN - block_table_idx * params.page_block_size;
                offset = block_table_ptr[block_table_idx] * params.k_cache_block_stride +
                         block_table_offset * params.k_row_stride + kv_head_idx * params.k_head_stride;
            } else {
                offset = (k_row_offset + block_n_idx * KernelTraits::kBlockN) * params.k_row_stride +
                         kv_head_idx * params.k_head_stride;
            }
        } else {
            // 标准定长模式。
            offset = batch_idx * params.k_batch_stride + kv_head_idx * params.k_head_stride +
                     block_n_idx * KernelTraits::kBlockN * params.k_row_stride;
        }
        return static_cast<Element *>(params.k_ptr) + offset;
    }

    __device__ Element *get_v_gmem_ptr(const ForwardParams &params, int batch_idx, int head_idx,
                                       int block_n_idx) const {
        const int kv_head_idx = head_idx / params.kv_group_size;
        size_t offset;
        if constexpr (KernelTraits::is_varlen) {
            if (params.block_table) {
                const int *block_table_ptr =
                    static_cast<const int *>(params.block_table) + batch_idx * params.block_table_batch_stride;
                const int block_table_idx = block_n_idx * KernelTraits::kBlockN / params.page_block_size;
                const int block_table_offset =
                    block_n_idx * KernelTraits::kBlockN - block_table_idx * params.page_block_size;
                offset = block_table_ptr[block_table_idx] * params.v_cache_block_stride +
                         block_table_offset * params.v_row_stride + kv_head_idx * params.v_head_stride;
            } else {
                // varlen K/V 布局为 [total_tokens, kv_heads, dim].
                offset = (k_row_offset + block_n_idx * KernelTraits::kBlockN) * params.v_row_stride +
                         kv_head_idx * params.v_head_stride;
            }
        } else {
            // 标准定长模式。
            offset = batch_idx * params.v_batch_stride + kv_head_idx * params.v_head_stride +
                     block_n_idx * KernelTraits::kBlockN * params.v_row_stride;
        }
        return static_cast<Element *>(params.v_ptr) + offset;
    }

    __device__ Element *get_o_gmem_ptr(const ForwardParams &params, int batch_idx, int head_idx,
                                       int block_m_idx) const {
        size_t offset;
        if (params.cu_seqlens_q) {
            offset = (q_row_offset + block_m_idx * KernelTraits::kBlockM) * params.o_row_stride +
                     head_idx * params.o_head_stride;
        } else {
            offset = batch_idx * params.o_batch_stride + head_idx * params.o_head_stride +
                     block_m_idx * KernelTraits::kBlockM * params.o_row_stride;
        }
        return static_cast<Element *>(params.o_ptr) + offset;
    }

    int actual_seqlen_q;
    int actual_seqlen_k;

   private:
    int q_row_offset;
    int k_row_offset;
};

template <typename KernelTraits>
class Query {
   public:
    using Element = KernelTraits::Element;
    using index_t = KernelTraits::index_t;

    using SmemShape = Shape<Int<KernelTraits::kBlockM>, Int<KernelTraits::kHeadDim>>;
    using SmemLayout = Layout<SmemShape, Stride<Int<KernelTraits::kHeadDim>, _1>>;
    using SmemTensor = decltype(make_tensor(make_smem_ptr<Element>(nullptr), SmemLayout{}));

    using GmemShape = SmemShape;
    using GmemStride = Stride<index_t, _1>;  // 行 stride 在运行时确定。
    using GmemLayout = Layout<GmemShape, GmemStride>;
    using GmemTensor = decltype(make_tensor(make_gmem_ptr<Element>(nullptr), GmemLayout{}));

    explicit __device__ Query(const Context<KernelTraits> &ctx, const ForwardParams &params, Element *smem) {
        auto gmem_ptr = ctx.get_q_gmem_ptr(params, blockIdx.z, blockIdx.y, blockIdx.x);
        const auto layout = make_layout(GmemShape{}, make_stride(params.q_row_stride, _1{}));
        gmem_ = make_tensor(make_gmem_ptr<Element>(gmem_ptr), layout);

        smem_ = make_tensor(make_smem_ptr(smem), SmemLayout{});
    }

    __device__ void copy_gmem_to_smem(const Context<KernelTraits> &ctx) {
        const int row_offset = blockIdx.x * KernelTraits::kBlockM;
        const int max_row = ctx.actual_seqlen_q;

        for (unsigned int i = 0; i < size(smem_); i += KernelTraits::kBlockSize * 8) {
            auto idx = i + threadIdx.x * 8;
            auto row = idx / size<1>(smem_);
            auto col = idx % size<1>(smem_);

            // 仅复制有效范围内的元素。
            bool valid = (row_offset + row) < max_row;

            auto dst_ptr = reinterpret_cast<int4 *>(&smem(row, col));
            auto src_ptr = reinterpret_cast<int4 *>(&gmem_(row, col));
            SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<int4>::copy(*src_ptr, *dst_ptr, valid);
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
    SmemTensor smem_;
    GmemTensor gmem_;
};

template <typename KernelTraits>
class Key {
   public:
    using Element = KernelTraits::Element;
    using index_t = KernelTraits::index_t;

    using SmemShape = Shape<Int<KernelTraits::kBlockN>, Int<KernelTraits::kHeadDim>>;
    using SmemLayout = Layout<SmemShape, Stride<Int<KernelTraits::kHeadDim>, _1>>;
    using SmemTensor = decltype(make_tensor(make_smem_ptr<Element>(nullptr), SmemLayout{}));

    using GmemShape = Shape<Int<KernelTraits::kBlockN>, Int<KernelTraits::kHeadDim>>;
    using GmemStride = Stride<index_t, _1>;  // 行 stride 在运行时确定。
    using GmemTensor = decltype(make_tensor(make_gmem_ptr<Element>(nullptr), make_layout(GmemShape{}, GmemStride{})));

    explicit __device__ Key(const Context<KernelTraits> &ctx, const ForwardParams &params, Element *smem) {
        auto gmem_ptr = ctx.get_k_gmem_ptr(params, blockIdx.z, blockIdx.y, 0);
        const auto layout = make_layout(GmemShape{}, make_stride(params.k_row_stride, _1{}));
        gmem_ = make_tensor(make_gmem_ptr<Element>(gmem_ptr), layout);

        smem_ = make_tensor(make_smem_ptr(smem), SmemLayout{});
    }

    __device__ void copy_gmem_to_smem(const Context<KernelTraits> &ctx, const ForwardParams &params, int nbidx) {
        set_gmem_address(ctx, params, nbidx);

        const int row_offset = nbidx * KernelTraits::kBlockN;
        const int max_row = ctx.actual_seqlen_k;

        for (unsigned int i = 0; i < size(smem_); i += KernelTraits::kBlockSize * 8) {
            auto idx = i + threadIdx.x * 8;
            auto row = idx / size<1>(smem_);
            auto col = idx % size<1>(smem_);

            // 仅复制有效范围内的元素。
            bool valid = (row_offset + row) < max_row;

            auto dst_ptr = reinterpret_cast<int4 *>(&smem(row, col));
            auto src_ptr = reinterpret_cast<int4 *>(&gmem_(row, col));
            SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<int4>::copy(*src_ptr, *dst_ptr, valid);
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
    __forceinline__ __device__ void set_gmem_address(const Context<KernelTraits> &ctx, const ForwardParams &params,
                                                     int nbidx) {
        auto gmem_ptr = ctx.get_k_gmem_ptr(params, blockIdx.z, blockIdx.y, nbidx);
        gmem_ = make_tensor(make_gmem_ptr<Element>(gmem_ptr), gmem_.layout());
    }

    SmemTensor smem_;
    GmemTensor gmem_;
};

template <typename KernelTraits>
struct Value {
    using Element = KernelTraits::Element;
    using index_t = KernelTraits::index_t;

    using SmemLayout = Key<KernelTraits>::SmemLayout;
    using SmemTensor = Key<KernelTraits>::SmemTensor;

    using GmemShape = Key<KernelTraits>::GmemShape;
    using GmemTensor = Key<KernelTraits>::GmemTensor;

    __device__ explicit Value(const Context<KernelTraits> &ctx, const ForwardParams &params, Element *smem) {
        auto gmem_ptr = ctx.get_v_gmem_ptr(params, blockIdx.z, blockIdx.y, 0);
        const auto layout = make_layout(GmemShape{}, make_stride(params.v_row_stride, _1{}));
        gmem_ = make_tensor(make_gmem_ptr<Element>(gmem_ptr), layout);

        smem_ = make_tensor(make_smem_ptr(smem), SmemLayout{});
    }

    __device__ void copy_gmem_to_smem(const Context<KernelTraits> &ctx, const ForwardParams &params, int nbidx) {
        set_gmem_address(ctx, params, nbidx);

        const int row_offset = nbidx * KernelTraits::kBlockN;
        const int max_row = ctx.actual_seqlen_k;

        for (unsigned int i = 0; i < size(smem_); i += KernelTraits::kBlockSize * 8) {
            auto idx = i + threadIdx.x * 8;
            auto row = idx / size<1>(smem_);
            auto col = idx % size<1>(smem_);

            // 仅复制有效范围内的元素。
            bool valid = (row_offset + row) < max_row;

            auto dst_ptr = reinterpret_cast<int4 *>(&smem(row, col));
            auto src_ptr = reinterpret_cast<int4 *>(&gmem_(row, col));
            SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<int4>::copy(*src_ptr, *dst_ptr, valid);
        }
    }

    __forceinline__ __device__ const Element &smem(unsigned int row, unsigned int col) const {
        using Swizzle = KernelTraits::SmemSwizzle;
        Swizzle swizzle;
        auto swizzled_col = swizzle(row * size<1>(smem_) + col) % size<1>(smem_);
        return smem_(row, swizzled_col);
    }

    __forceinline__ __device__ Element &smem(unsigned int row, unsigned int col) {
        return const_cast<Element &>(std::as_const(*this).smem(row, col));
    }

   private:
    __forceinline__ __device__ void set_gmem_address(const Context<KernelTraits> &ctx, const ForwardParams &params,
                                                     int nbidx) {
        auto gmem_ptr = ctx.get_v_gmem_ptr(params, blockIdx.z, blockIdx.y, nbidx);
        gmem_ = make_tensor(make_gmem_ptr<Element>(gmem_ptr), gmem_.layout());
    }

    SmemTensor smem_;
    GmemTensor gmem_;
};

template <typename KernelTraits>
class Score {
   public:
    using ElementAccum = KernelTraits::ElementAccum;

    // MMA tile 固定为 16x8x16.
    static constexpr int MMA_m = 16;
    static constexpr int MMA_n = 8;
    static constexpr int MMA_k = 16;

    // M/N/K 方向的 tile 数由 kernel trait 固定.
    static constexpr int m_tiles = KernelTraits::kBlockM / MMA_m;
    static constexpr int n_tiles = KernelTraits::kBlockN / MMA_n;
    static constexpr int k_tiles = KernelTraits::kHeadDim / MMA_k;
    static_assert(m_tiles == KernelTraits::kNWarps, "m_tiles must equal to kNWarps");
    static_assert(KernelTraits::kBlockN % MMA_n == 0, "BlockN must be multiple of MMA_n");

    // 每线程为每个 C tile 保留 4 个 FP32 累加值.
    using ScoreTensorLayout = Layout<Shape<Int<n_tiles>, _4>, Stride<_4, _1>>;
    using ScoreTensor = decltype(cute::make_tensor<ElementAccum>(ScoreTensorLayout{}));

    // K 的类型在此模板化：原精度 Key 与量化 KeyQuant 的 smem layout、swizzle 访问器完全一致，
    // 只有填充 smem 的方式不同（cp.async 直搬 vs 反量化后写入），因此共用同一条 ldmatrix + MMA 路径。
    template <typename KeyT>
    __device__ Score(const Query<KernelTraits> &query, const KeyT &key) {
        score_ = cute::make_tensor<ElementAccum>(ScoreTensorLayout{});

        const int warp_idx = threadIdx.x / 32;
        const int lane = threadIdx.x % 32;

        const int m_smem_idx = warp_idx * MMA_m;
        for (int n = 0; n < n_tiles; n++) {
            const int n_smem_idx = n * MMA_n;

            float c0 = 0.0f;
            float c1 = 0.0f;
            float c2 = 0.0f;
            float c3 = 0.0f;

            for (int k = 0; k < k_tiles; k++) {
                const int k_smem_idx = k * MMA_k;
                uint32_t a0, a1, a2, a3;
                uint32_t b0, b1;

                // A 矩阵 16x16 tile 内的地址。
                const int a_row = m_smem_idx + (lane % 16);
                const int a_col = k_smem_idx + (lane / 16) * 8;
                const auto a_addr = reinterpret_cast<const uint128_t *>(&query.smem(a_row, a_col));
                cute::SM75_U32x4_LDSM_N::copy(*a_addr, a0, a1, a2, a3);

                // B 矩阵 16x8 tile 内的地址。
                const int b_row = n_smem_idx + (lane % 8);
                const int b_col = k_smem_idx + (lane / 8) * 8;
                const auto b_addr = reinterpret_cast<const uint128_t *>(&key.smem(b_row, b_col));
                cute::SM75_U32x2_LDSM_N::copy(*b_addr, b0, b1);

                // 阶段 1: 对当前 Q/K fragment 执行 MMA.
                // clang-format off
                KernelTraits::MMA::fma( 
                    c0, c1, c2, c3,
                    a0, a1, a2, a3,
                    b0, b1,
                    c0, c1, c2, c3);
                // clang-format on
            }

            score_(n, 0) = c0;
            score_(n, 1) = c1;
            score_(n, 2) = c2;
            score_(n, 3) = c3;
        }
    }

    template <typename Tensor0>
    __device__ void compute_row_max(Tensor0 &row_max) const {
        // 每线程为 16x8 tile 的第 0/8 行计算局部最大值.
        // 归约初值必须是 -inf: numeric_limits<float>::min() 是最小正正规数 (~1.18e-38),
        // 整行 logit 为负时会把 row_max 抬到约 0, 减最大值稳定化失效; 随后 P 被转成
        // FP16/BF16 参与 PV, exp 直接下溢成 0, 输出恒为 0.
        ElementAccum row_0_max = -cuda::std::numeric_limits<ElementAccum>::infinity();
        ElementAccum row_1_max = -cuda::std::numeric_limits<ElementAccum>::infinity();
        for (int n = 0; n < size<0>(score_); n++) {
            row_0_max = max(row_0_max, max(score_(n, 0), score_(n, 1)));
            row_1_max = max(row_1_max, max(score_(n, 2), score_(n, 3)));
        }
        row_max(0) = warp_reduce_max<ElementAccum, 4>(row_0_max);
        row_max(1) = warp_reduce_max<ElementAccum, 4>(row_1_max);
    }

    __device__ const ScoreTensor &score() const { return score_; }

    __device__ __forceinline__ const ElementAccum &operator()(int n, int idx) const { return score_(n, idx); }

    __device__ __forceinline__ ElementAccum &operator()(int n, int idx) { return score_(n, idx); }

    // is_causal=true 时，掩盖 col > row 或 col >= seqlen_k 的位置。
    // is_causal=false 时，仅掩盖 col >= seqlen_k 的位置。
    // causal_offset = actual_seqlen_k - actual_seqlen_q，即这条序列已缓存的 KV 长度。
    //
    // 上游把因果掩码写成 `col > row`（左上对齐），只有 seqlen_q == seqlen_k 时才对。
    // nano-vLLM 的 paged prefill 是 chunked / prefix-hit 场景：本轮只送新 token 作为
    // query，K/V 却是 cached+new 的全量，query 局部行 i 的真实位置是 causal_offset + i。
    // 不加这个偏移会把本该可见的 cached 前缀全部掩掉，输出与 Triton backend 和
    // flash_attn 的语义都对不上。
    __device__ void set_mask(int row_offset, int col_offset, int seqlen_k, bool is_causal, int causal_offset) {
        const int warp_idx = threadIdx.x / 32;
        const int lane = threadIdx.x % 32;

        // 每个线程处理 16x8 tile 中的两行（row 和 row+8）。
        const int m_base = row_offset + warp_idx * MMA_m;

        for (int n = 0; n < n_tiles; n++) {
            const int n_base = col_offset + n * MMA_n;

            // 本线程拥有 tile 内的四个元素。
            // 元素 (0,1) 对应行 m_base + (lane/4)。
            // 元素 (2,3) 对应行 m_base + (lane/4) + 8。

            int row_0 = m_base + (lane / 4) + causal_offset;
            int row_1 = m_base + (lane / 4) + 8 + causal_offset;

            // 每个元素覆盖两列。
            int col_0 = n_base + (lane % 4) * 2;
            int col_1 = col_0 + 1;

            // 应用统一 mask：检查 causal 条件或 seqlen 条件。
            if ((is_causal && col_0 > row_0) || col_0 >= seqlen_k) score_(n, 0) = -INFINITY;
            if ((is_causal && col_1 > row_0) || col_1 >= seqlen_k) score_(n, 1) = -INFINITY;
            if ((is_causal && col_0 > row_1) || col_0 >= seqlen_k) score_(n, 2) = -INFINITY;
            if ((is_causal && col_1 > row_1) || col_1 >= seqlen_k) score_(n, 3) = -INFINITY;
        }
    }

   private:
    ScoreTensor score_;
};

template <typename KernelTraits>
class Softmax {
   public:
    using ElementAccum = typename KernelTraits::ElementAccum;

    // 16x8 tile 中每线程处理 `row` 与 `row + 8`.
    using RowMaxTensorLayout = Layout<Shape<_2>, Stride<_1>>;
    using RowMaxTensor = decltype(cute::make_tensor<ElementAccum>(RowMaxTensorLayout{}));

    // online softmax 的 exp(old_max - new_max) 校正因子.
    using RescaleTensorLayout = RowMaxTensorLayout;
    using RescaleTensor = decltype(cute::make_tensor<ElementAccum>(RescaleTensorLayout{}));

    using ExpSumTensorLayout = RowMaxTensorLayout;
    using ExpSumTensor = decltype(cute::make_tensor<ElementAccum>(ExpSumTensorLayout{}));

    __device__ Softmax() {
        row_max_ = cute::make_tensor<ElementAccum>(RowMaxTensorLayout{});
        rescale_ = cute::make_tensor<ElementAccum>(RescaleTensorLayout{});
        expsum_ = cute::make_tensor<ElementAccum>(ExpSumTensorLayout{});

        cute::fill(expsum_, ElementAccum{0});
        cute::fill(row_max_, -cuda::std::numeric_limits<ElementAccum>::infinity());
    }

    __device__ void update(Score<KernelTraits> &score, float softmax_scale_log2) {
        // 阶段 1: 归约当前 tile 的逐行最大值.
        auto new_row_max = cute::make_tensor<ElementAccum>(RowMaxTensorLayout{});
        score.compute_row_max(new_row_max);

        // 阶段 2: 对已有累加状态计算重标定系数.
        // 两处 -inf 需要单独处理, 否则 (-inf) - (-inf) 会产生 NaN:
        //   - row_max_ 仍是 -inf 表示此前没有任何未被 mask 的列, expsum_ 与 rmem_ 都是 0,
        //     重标定系数取 0 (即 exp(-inf - finite)) 既数学正确又不会放大出 inf;
        //   - new_max 仍是 -inf 表示整行至今全被 mask (causal 下 kBlockN < kBlockM 时,
        //     同一 M block 靠前的 warp 会遇到整块位于对角线右侧的 N tile),
        //     指数化基准取 0, 使该行所有 exp2f 结果保持 0.
        constexpr ElementAccum kNegInf = -cuda::std::numeric_limits<ElementAccum>::infinity();
        ElementAccum max_scaled[2];
#pragma unroll
        for (int i = 0; i < size<0>(row_max_); i++) {
            const ElementAccum prev_max = row_max_(i);
            const ElementAccum new_max = max(new_row_max(i), prev_max);
            row_max_(i) = new_max;
            rescale_(i) = prev_max == kNegInf ? ElementAccum{0} : exp2f((prev_max - new_max) * softmax_scale_log2);
            max_scaled[i] = new_max == kNegInf ? ElementAccum{0} : new_max * softmax_scale_log2;
        }

        // 阶段 3: 用更新后的 row_max 指数化 score.
        float sum_0 = 0.0f, sum_1 = 0.0f;
        const float max_scaled_0 = max_scaled[0];
        const float max_scaled_1 = max_scaled[1];

#pragma unroll
        for (int n = 0; n < size<0>(score.score()); n++) {
            score(n, 0) = exp2f(score(n, 0) * softmax_scale_log2 - max_scaled_0);
            score(n, 1) = exp2f(score(n, 1) * softmax_scale_log2 - max_scaled_0);
            score(n, 2) = exp2f(score(n, 2) * softmax_scale_log2 - max_scaled_1);
            score(n, 3) = exp2f(score(n, 3) * softmax_scale_log2 - max_scaled_1);
            sum_0 += score(n, 0) + score(n, 1);
            sum_1 += score(n, 2) + score(n, 3);
        }

        // 阶段 4: 合并重标定后的 exp sum.
        expsum_(0) = __fmaf_rn(expsum_(0), rescale_(0), sum_0);
        expsum_(1) = __fmaf_rn(expsum_(1), rescale_(1), sum_1);
    }

    __device__ void reduce_sum_expsum() {
        // 收尾: 归约两行的 exp sum.
        expsum_(0) = warp_reduce_sum<ElementAccum, 4>(expsum_(0));
        expsum_(1) = warp_reduce_sum<ElementAccum, 4>(expsum_(1));
    }

    __device__ const ExpSumTensor &expsum() const { return expsum_; }

    __device__ const RescaleTensor &rescale() const { return rescale_; }

    __device__ const RowMaxTensor &row_max() const { return row_max_; }

   private:
    ExpSumTensor expsum_;
    RowMaxTensor row_max_;
    RescaleTensor rescale_;
};

template <typename KernelTraits>
struct Output {
    using Element = KernelTraits::Element;
    using ElementAccum = KernelTraits::ElementAccum;
    using index_t = KernelTraits::index_t;

    static constexpr int MMA_m = 16;
    static constexpr int MMA_n = 8;
    static constexpr int MMA_k = 16;

    static constexpr int m_tiles = KernelTraits::kBlockM / MMA_m;
    static constexpr int n_tiles = KernelTraits::kHeadDim / MMA_n;
    static constexpr int k_tiles = KernelTraits::kBlockN / MMA_k;

    // 每线程为每个 tile 保留 4 个寄存器元素.
    using RmemLayout = Layout<Shape<Int<n_tiles>, _4>, Stride<_4, _1>>;
    using RmemTensor = decltype(cute::make_tensor<ElementAccum>(RmemLayout{}));

    using GmemShape = Query<KernelTraits>::GmemShape;
    using GmemLayout = Query<KernelTraits>::GmemLayout;
    using GmemTensor = decltype(make_tensor(make_gmem_ptr<Element>(nullptr), GmemLayout{}));

    using SmemLayout = Query<KernelTraits>::SmemLayout;
    using SmemTensor = Query<KernelTraits>::SmemTensor;

    explicit __device__ Output(const Context<KernelTraits> &ctx, const ForwardParams &params, Element *smem) {
        rmem_ = make_tensor<ElementAccum>(RmemLayout{});
        cute::fill(rmem_, .0f);

        auto gmem_ptr = ctx.get_o_gmem_ptr(params, blockIdx.z, blockIdx.y, blockIdx.x);
        auto layout = make_layout(GmemShape{}, make_stride(params.o_row_stride, _1{}));
        gmem_ = make_tensor(make_gmem_ptr(gmem_ptr), layout);

        smem_ = make_tensor(make_smem_ptr<Element>(smem), SmemLayout{});
    }

    // V 的类型模板化，理由同 Score 的 KeyT。
    template <typename Tensor0, typename ValueT>
    __device__ void accum(const Softmax<KernelTraits>::RescaleTensor &rescale, Tensor0 const &score,
                          const ValueT &value) {
        for (int n = 0; n < n_tiles; n++) {
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

            for (int k = 0; k < k_tiles; k++) {
                uint32_t a0, a1, a2, a3;

                constexpr bool fp16 = std::is_same_v<typename KernelTraits::Element, half_t>;
                if constexpr (fp16) {
                    half2 h2_0 = __float22half2_rn(*reinterpret_cast<const float2 *>(&score(2 * k, 0)));
                    half2 h2_1 = __float22half2_rn(*reinterpret_cast<const float2 *>(&score(2 * k, 2)));
                    half2 h2_2 = __float22half2_rn(*reinterpret_cast<const float2 *>(&score(2 * k + 1, 0)));
                    half2 h2_3 = __float22half2_rn(*reinterpret_cast<const float2 *>(&score(2 * k + 1, 2)));
                    a0 = *reinterpret_cast<uint32_t *>(&h2_0);
                    a1 = *reinterpret_cast<uint32_t *>(&h2_1);
                    a2 = *reinterpret_cast<uint32_t *>(&h2_2);
                    a3 = *reinterpret_cast<uint32_t *>(&h2_3);
                } else {
                    nv_bfloat162 b2_0 = __float22bfloat162_rn(*reinterpret_cast<const float2 *>(&score(2 * k, 0)));
                    nv_bfloat162 b2_1 = __float22bfloat162_rn(*reinterpret_cast<const float2 *>(&score(2 * k, 2)));
                    nv_bfloat162 b2_2 = __float22bfloat162_rn(*reinterpret_cast<const float2 *>(&score(2 * k + 1, 0)));
                    nv_bfloat162 b2_3 = __float22bfloat162_rn(*reinterpret_cast<const float2 *>(&score(2 * k + 1, 2)));
                    a0 = *reinterpret_cast<uint32_t *>(&b2_0);
                    a1 = *reinterpret_cast<uint32_t *>(&b2_1);
                    a2 = *reinterpret_cast<uint32_t *>(&b2_2);
                    a3 = *reinterpret_cast<uint32_t *>(&b2_3);
                }

                int v_row = k * 16 + (threadIdx.x % 16);
                int v_col = n * 8;
                auto addr = reinterpret_cast<const uint128_t *>(&value.smem(v_row, v_col));
                uint32_t b0, b1;
                cute::SM75_U16x4_LDSM_T::copy(*addr, b0, b1);

                // clang-format off
                KernelTraits::MMA::fma(
                    c0, c1, c2, c3,
                    a0, a1, a2, a3,
                    b0, b1,
                    c0, c1, c2, c3);
                // clang-format on
            }

            rmem_(n, 0) = __fmaf_rn(rmem_(n, 0), rescale(0), c0);
            rmem_(n, 1) = __fmaf_rn(rmem_(n, 1), rescale(0), c1);
            rmem_(n, 2) = __fmaf_rn(rmem_(n, 2), rescale(1), c2);
            rmem_(n, 3) = __fmaf_rn(rmem_(n, 3), rescale(1), c3);
        }
    }

    template <typename Tensor>
    __device__ void normalize(const Tensor &expsum) {
        // 用 exp_sum 的倒数完成归一化.
        float sum0 = expsum(0);
        float sum1 = expsum(1);
        auto r0 = (sum0 == 0.0f || sum0 != sum0) ? 1.f : 1.f / sum0;
        auto r1 = (sum1 == 0.0f || sum1 != sum1) ? 1.f : 1.f / sum1;
        for (int n = 0; n < size<0>(rmem_); n++) {
            rmem_(n, 0) *= r0;
            rmem_(n, 1) *= r0;
            rmem_(n, 2) *= r1;
            rmem_(n, 3) *= r1;
        }
    }

    __device__ void copy_smem_to_gmem(const Context<KernelTraits> &ctx) {
        const int max_row = ctx.actual_seqlen_q;
        const int block_row_offset = blockIdx.x * KernelTraits::kBlockM;

        for (unsigned int i = 0; i < size(smem_); i += KernelTraits::kBlockSize * 8) {
            auto idx = i + threadIdx.x * 8;
            auto row = idx / size<1>(smem_);
            auto col = idx % size<1>(smem_);

            // 仅写入有效序列长度内的元素。
            if ((block_row_offset + row) < max_row) {
                // 以 uint4 向量化写回.
                *reinterpret_cast<uint4 *>(&gmem_(row, col)) = *reinterpret_cast<uint4 *>(&smem(row, col));
            }
        }
    }

    __forceinline__ __device__ void copy_rmem_to_smem() {
        int wrap_id = threadIdx.x / 32;
        int lane = threadIdx.x % 32;
#if __CUDA_ARCH__ >= 900
        // SM90 使用 STSM, 其它架构走下方通用写入路径.
        for (int n = 0; n < n_tiles; n++) {
            int row = wrap_id * MMA_m + lane;
            int col = n * MMA_n + 0;

            uint128_t *addr = reinterpret_cast<uint128_t *>(&smem(row, col));

            uint32_t a0, a1;
            if constexpr (std::is_same_v<Element, half_t>) {
                float2 *f2 = reinterpret_cast<float2 *>(&rmem_(n, 0));
                *reinterpret_cast<half2 *>(&a0) = __float22half2_rn(*f2);

                f2 = reinterpret_cast<float2 *>(&rmem_(n, 2));
                *reinterpret_cast<half2 *>(&a1) = __float22half2_rn(*f2);
            } else {
                float2 *f2 = reinterpret_cast<float2 *>(&rmem_(n, 0));
                *reinterpret_cast<nv_bfloat162 *>(&a0) = __float22bfloat162_rn(*f2);

                f2 = reinterpret_cast<float2 *>(&rmem_(n, 2));
                *reinterpret_cast<nv_bfloat162 *>(&a1) = __float22bfloat162_rn(*f2);
            }

            uint32_t smem_int_ptr = cast_smem_ptr_to_uint(addr);
            asm volatile("stmatrix.sync.aligned.x2.m8n8.shared.b16 [%0], {%1, %2};\n" ::"r"(smem_int_ptr), "r"(a0),
                         "r"(a1));
        }
#else

        for (int n = 0; n < n_tiles; n++) {
            // 输出 16x8 tile 内的行列坐标.
            int row = wrap_id * MMA_m + lane / 4;
            int col = n * MMA_n + (lane % 4) * 2;

            // 转成 half/bfloat16 后写入 shared memory.
            if constexpr (std::is_same_v<Element, half_t>) {
                half2 *h2 = reinterpret_cast<half2 *>(&smem(row, col));
                float2 *f2 = reinterpret_cast<float2 *>(&rmem_(n, 0));
                *h2 = __float22half2_rn(*f2);

                h2 = reinterpret_cast<half2 *>(&smem(row + 8, col));
                f2 = reinterpret_cast<float2 *>(&rmem_(n, 2));
                *h2 = __float22half2_rn(*f2);
            } else {
                nv_bfloat162 *b2 = reinterpret_cast<nv_bfloat162 *>(&smem(row, col));
                float2 *f2 = reinterpret_cast<float2 *>(&rmem_(n, 0));
                *b2 = __float22bfloat162_rn(*f2);

                b2 = reinterpret_cast<nv_bfloat162 *>(&smem(row + 8, col));
                f2 = reinterpret_cast<float2 *>(&rmem_(n, 2));
                *b2 = __float22bfloat162_rn(*f2);
            }
        }
#endif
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
    RmemTensor rmem_;
    GmemTensor gmem_;
    SmemTensor smem_;
};

}  // namespace prefill

template <typename KernelTraits>
__global__ __launch_bounds__(128) void flash_attention_fwd_kernel(__grid_constant__ const ForwardParams params) {
    using Element = KernelTraits::Element;
    using namespace prefill;

    constexpr int kBlockN = KernelTraits::kBlockN;
    constexpr int kBlockM = KernelTraits::kBlockM;

    const int m_block_idx = blockIdx.x;
    const int head_idx = blockIdx.y;
    const int batch_idx = blockIdx.z;

    Context<KernelTraits> ctx(params, batch_idx, head_idx, m_block_idx);
    if (ctx.actual_seqlen_q <= m_block_idx * kBlockM) {
        return;
    }

    // 初始化 shared memory block tensor。
    extern __shared__ char smem_data[];
    Element *smem_ptr = reinterpret_cast<Element *>(smem_data);

    Query<KernelTraits> Q(ctx, params, smem_ptr);
    uint32_t offset = size(typename Query<KernelTraits>::SmemLayout{});
    Key<KernelTraits> K(ctx, params, smem_ptr + offset);

    offset += size(typename Key<KernelTraits>::SmemLayout{});
    Value<KernelTraits> V(ctx, params, smem_ptr + offset);

    Output<KernelTraits> O(ctx, params, smem_ptr + 0);  // reuse Q's smem

    // softmax 维护每行最大值和指数和。
    Softmax<KernelTraits> softmax{};

    // N 维的 block 数。
    const int n_blocks = cute::ceil_div(ctx.actual_seqlen_k, kBlockN);

    // 确定需要处理的 K/V block。
    // causal 时，只处理至少含有一个未被掩盖元素的 block。
    // 已缓存的前缀长度；fresh prefill 时为 0，prefix-hit / chunked prefill 时 > 0。
    const int causal_offset = ctx.actual_seqlen_k - ctx.actual_seqlen_q;

    const int n_block_min = 0;
    // 对角线也要跟着右移 causal_offset，否则 causal 情况下会漏算 cached 前缀所在的 tile。
    // 再与 n_blocks 取 min：causal_offset + (m+1)*BM 可能超过实际 K 长度。
    const int n_block_max = params.is_causal
                                ? min(n_blocks, cute::ceil_div(causal_offset + (m_block_idx + 1) * kBlockM, kBlockN))
                                : n_blocks;

    Q.copy_gmem_to_smem(ctx);
    K.copy_gmem_to_smem(ctx, params, n_block_min);
    cute::cp_async_fence();

    for (int nbidx = n_block_min; nbidx < n_block_max; nbidx++) {
        cute::cp_async_wait<0>();
        __syncthreads();  // 保证 K 已完整加载并对整个 block 可见后再计算 score。

        V.copy_gmem_to_smem(ctx, params, nbidx);
        cute::cp_async_fence();

        Score<KernelTraits> score(Q, K);

        // 应用统一 mask，同时处理 seqlen 与 causal mask。
        const int col_offset = nbidx * kBlockN;

        // 整个 block 均在有效范围内时跳过 mask。
        // seqlen_k 为 kBlockN 的倍数时常见这种情况。
        const bool need_mask = params.is_causal || (col_offset + kBlockN > ctx.actual_seqlen_k);

        if (need_mask) {
            score.set_mask(m_block_idx * kBlockM, col_offset, ctx.actual_seqlen_k, params.is_causal, causal_offset);
        }

        softmax.update(score, params.softmax_scale_log2);

        cute::cp_async_wait<0>();
        __syncthreads();  // 保证 V 已完整加载并对整个 block 可见后再累加。

        if (nbidx + 1 < n_block_max) {
            K.copy_gmem_to_smem(ctx, params, nbidx + 1);
            cute::cp_async_fence();
        }

        O.accum(softmax.rescale(), score.score(), V);
    }

    softmax.reduce_sum_expsum();

    O.normalize(softmax.expsum());

    O.copy_rmem_to_smem();

    // 确保所有线程完成 shared memory 写入后再读取。
    __syncthreads();

    O.copy_smem_to_gmem(ctx);
}

}  // namespace mfa
