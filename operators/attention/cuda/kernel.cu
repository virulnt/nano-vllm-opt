// mini-flash-attention CUDA extension 的 dense、varlen 与原精度 paged FP16/BF16 入口及分派。
// 注意力数学复用上游 mini-flash-attention；本文件只负责本地校验、布局契约与 launch 配置。
// dense 为 [B,S,H,D]，varlen 为 [total,H,D]，paged KV 为 [blocks,page,Hkv,D] + int32 block_table。
// INT8/FP8 paged KV 必须走专属入口，不得经此路径回退。

#include "dispatch.h"
#include "flash.h"
#include "paged_decode_quantized.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>
#include <torch/types.h>

#include <cmath>
#include <initializer_list>
#include <limits>
#include <tuple>

namespace mfa_prefill_quant {
at::Tensor paged_prefill_quantized_cuda(const at::Tensor &q, const at::Tensor &kc, const at::Tensor &vc,
                                        const at::Tensor &ks, const at::Tensor &vs, const at::Tensor &table,
                                        const at::Tensor &cuq, const at::Tensor &cuk, double scale);
}  // namespace mfa_prefill_quant

namespace mfa {
namespace {

#define CHECK_DEVICE(x) TORCH_CHECK((x).is_cuda(), #x " must be on CUDA")
#define CHECK_SHAPE(x, ...) \
    TORCH_CHECK((x).sizes() == torch::IntArrayRef({__VA_ARGS__}), #x " must have shape (" #__VA_ARGS__ ")")
#define CHECK_LAST_DIM_CONTIG(x) TORCH_CHECK((x).stride(-1) == 1, #x " must have a contiguous last dimension")

// 此入口只支持 FP16/BF16；量化 paged KV 有独立 CUDA 入口。dtype 不匹配必须显式报错，
// 不能转换后偷走另一条执行路径。
void check_fp_dtype(const torch::Tensor &q, const torch::Tensor &k, const torch::Tensor &v) {
    const auto dtype = q.scalar_type();
    TORCH_CHECK(dtype == torch::kFloat16 || dtype == torch::kBFloat16,
                "operators.attention.cuda only supports fp16/bf16; got ", dtype,
                ". Quantized paged KV must use the dedicated CUDA quantized entrypoints.");
    TORCH_CHECK(k.scalar_type() == dtype, "k must have the same dtype as q");
    TORCH_CHECK(v.scalar_type() == dtype, "v must have the same dtype as q");
}

// paged 路径的 tile 宽度由 paged_block_n() 从 page_block_size 推出，只有当它整除
// page_block_size 时 K/V tile 才不会跨物理 block。nano-vLLM 的 kvcache_block_size 合法值
// 是 >=16 的 2 的幂，这里按同一契约校验，不满足就报错。
void check_page_block_size(int page_block_size) {
    TORCH_CHECK(page_block_size >= 16, "page_block_size must be >= 16, got ", page_block_size);
    TORCH_CHECK((page_block_size & (page_block_size - 1)) == 0, "page_block_size must be a power of two, got ",
                page_block_size);
    const int block_n = paged_block_n(page_block_size);
    TORCH_CHECK(page_block_size % block_n == 0, "internal: tile width ", block_n, " does not divide page_block_size ",
                page_block_size);
}

void check_same_device(const torch::Tensor &q, std::initializer_list<const torch::Tensor *> tensors) {
    for (const auto *tensor : tensors) {
        TORCH_CHECK(tensor->device() == q.device(), "all attention inputs must be on the same CUDA device as q");
    }
}

// kernel 只用行 stride（block_table_batch_stride）寻址 block table，列必须连续。
void check_block_table_layout(const torch::Tensor &q, const torch::Tensor &block_table) {
    TORCH_CHECK(block_table.stride(1) == 1, "block_table must be row-contiguous [batch, max_blocks_per_seq]");
    check_same_device(q, {&block_table});
}

float resolve_softmax_scale(std::optional<double> softmax_scale, int head_dim) {
    if (softmax_scale.has_value()) {
        return static_cast<float>(softmax_scale.value());
    }
    return 1.0f / std::sqrt(static_cast<float>(head_dim));
}

void init_common(ForwardParams &params, const torch::Tensor &q, const torch::Tensor &k, const torch::Tensor &v,
                 const torch::Tensor &o, int batch, int seqlen_q, int seqlen_k, int heads, int head_dim, int kv_heads,
                 const int *cu_seqlens_q, const int *cu_seqlens_k, bool is_causal, float softmax_scale) {
    params.is_bf16 = q.scalar_type() == torch::kBFloat16;

    params.q_ptr = q.data_ptr();
    params.k_ptr = k.data_ptr();
    params.v_ptr = v.data_ptr();
    params.o_ptr = o.data_ptr();

    params.q_row_stride = q.stride(-3);
    params.k_row_stride = k.stride(-3);
    params.v_row_stride = v.stride(-3);
    params.o_row_stride = o.stride(-3);

    params.q_head_stride = q.stride(-2);
    params.k_head_stride = k.stride(-2);
    params.v_head_stride = v.stride(-2);
    params.o_head_stride = o.stride(-2);

    // varlen 用 cu_seqlens 定位序列起点，batch stride 无意义并保持 0；dense 才读 stride(0)。
    if (cu_seqlens_q == nullptr) {
        params.q_batch_stride = q.stride(0);
        params.o_batch_stride = o.stride(0);
    }
    if (cu_seqlens_k == nullptr) {
        params.k_batch_stride = k.stride(0);
        params.v_batch_stride = v.stride(0);
    }

    params.cu_seqlens_q = const_cast<int *>(cu_seqlens_q);
    params.cu_seqlens_k = const_cast<int *>(cu_seqlens_k);

    params.batch = batch;
    params.head_dim = head_dim;
    params.heads = heads;
    params.kv_heads = kv_heads;
    params.kv_group_size = heads / kv_heads;
    params.seqlen_q = seqlen_q;
    params.seqlen_k = seqlen_k;
    params.max_seqlen_q = seqlen_q;
    params.max_seqlen_k = seqlen_k;

    // 本 backend 只暴露 full / causal 两种掩码，不暴露上游的滑动窗口参数：nano-vLLM 的
    // 生产路径不使用它，暴露一个未被 correctness 矩阵覆盖的开关只会制造无证据的能力声明。
    params.is_causal = is_causal;
    params.window_size_left = seqlen_k;
    params.window_size_right = is_causal ? 0 : seqlen_k;

    params.softmax_scale = softmax_scale;
    params.softmax_scale_log2 = softmax_scale * static_cast<float>(M_LOG2E);
}

// 上游用 cudaGetDevice + cudaDeviceGetAttribute，失败时 exit(1)。这里改用 ATen 缓存的
// device properties：没有额外的 driver 调用，也不会把整个进程杀掉。
int num_splits_heuristic(int batch_nheads, int num_n_blocks, int max_splits) {
    const int num_sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount * 2;

    if (batch_nheads * 100 > num_sms * 80) {
        return 1;
    }

    auto ceildiv = [](int a, int b) { return (a + b - 1) / b; };
    max_splits = std::min({max_splits, num_sms, num_n_blocks});

    float max_efficiency = 0.0f;
    int max_efficiency_splits = 1;
    for (int splits = 1; splits <= max_splits; splits++) {
        if (splits > 1 && ceildiv(num_n_blocks, splits) == ceildiv(num_n_blocks, splits - 1)) {
            continue;
        }
        const float n_waves = static_cast<float>(batch_nheads * splits) / num_sms;
        const float efficiency = n_waves / std::ceil(n_waves);
        if (efficiency > 0.9f) {
            return splits;
        }
        if (efficiency > max_efficiency) {
            max_efficiency = efficiency;
            max_efficiency_splits = splits;
        }
    }
    return max_efficiency_splits;
}

}  // namespace

/// \brief 在调用方当前 CUDA stream 上执行 dense FP16/BF16 attention。
/// \param q [B,Sq,H,D]，k/v [B,Sk,Hkv,D]；均为末维连续的 CUDA tensor。
/// \param is_causal 是否应用因果 mask；未提供 softmax_scale 时取 1/sqrt(D)。
/// \return 新分配的 [B,Sq,H,D] tensor；不原地修改输入，可被 CUDA graph 捕获。
/// \throws dtype、device、rank、shape 或 GQA head 比例不合法时由 TORCH_CHECK 报错。
at::Tensor flash_attn_func_cuda(const torch::Tensor &q, const torch::Tensor &k, const torch::Tensor &v, bool is_causal,
                                std::optional<double> softmax_scale) {
    const at::cuda::CUDAGuard guard(q.device());
    check_fp_dtype(q, k, v);
    CHECK_DEVICE(q);
    CHECK_DEVICE(k);
    CHECK_DEVICE(v);
    CHECK_LAST_DIM_CONTIG(q);
    CHECK_LAST_DIM_CONTIG(k);
    CHECK_LAST_DIM_CONTIG(v);
    check_same_device(q, {&k, &v});
    TORCH_CHECK(q.dim() == 4, "dense q must be [batch, seqlen_q, heads, head_dim]");

    const int batch = q.size(0);
    const int seqlen_q = q.size(1);
    const int heads = q.size(2);
    const int head_dim = q.size(3);
    const int seqlen_k = k.size(1);
    const int kv_heads = k.size(2);

    TORCH_CHECK(heads % kv_heads == 0, "heads must be divisible by kv_heads");
    CHECK_SHAPE(q, batch, seqlen_q, heads, head_dim);
    CHECK_SHAPE(k, batch, seqlen_k, kv_heads, head_dim);
    CHECK_SHAPE(v, batch, seqlen_k, kv_heads, head_dim);

    auto out = torch::empty_like(q);

    ForwardParams params{};
    init_common(params, q, k, v, out, batch, seqlen_q, seqlen_k, heads, head_dim, kv_heads, nullptr, nullptr, is_causal,
                resolve_softmax_scale(softmax_scale, head_dim));

    run_flash_attention_forward(params, at::cuda::getCurrentCUDAStream());
    return out;
}

/// \brief 在调用方当前 CUDA stream 上执行 varlen FP16/BF16 attention。
/// \param q [total_q,H,D]；dense k/v 为 [total_k,Hkv,D]，paged k/v 为 [blocks,page,Hkv,D]。
/// \param cu_seqlens_q/k 是 CUDA int32 [B+1] prefix sum；可选 block_table 是 CUDA int32 [B,max_blocks]。
/// \return 新分配的 q 同 shape tensor，不修改输入；extension 构建后可被 CUDA graph 捕获。
/// \throws device、dtype、rank、shape、GQA 比例或 page size 契约不合法时由 TORCH_CHECK 报错。
at::Tensor flash_attn_varlen_func_cuda(const torch::Tensor &q, const torch::Tensor &k, const torch::Tensor &v,
                                       const torch::Tensor &cu_seqlens_q, const torch::Tensor &cu_seqlens_k,
                                       int64_t max_seqlen_q, int64_t max_seqlen_k, bool is_causal,
                                       std::optional<double> softmax_scale,
                                       const std::optional<torch::Tensor> &block_table_) {
    const at::cuda::CUDAGuard guard(q.device());
    check_fp_dtype(q, k, v);
    CHECK_DEVICE(q);
    CHECK_DEVICE(k);
    CHECK_DEVICE(v);
    CHECK_DEVICE(cu_seqlens_q);
    CHECK_DEVICE(cu_seqlens_k);
    CHECK_LAST_DIM_CONTIG(q);
    CHECK_LAST_DIM_CONTIG(k);
    CHECK_LAST_DIM_CONTIG(v);
    TORCH_CHECK(cu_seqlens_q.scalar_type() == torch::kInt32, "cu_seqlens_q must be int32");
    TORCH_CHECK(cu_seqlens_k.scalar_type() == torch::kInt32, "cu_seqlens_k must be int32");
    // kernel 按元素序读 cu_seqlens（不接受 stride），非连续视图会让序列边界整体错位。
    TORCH_CHECK(cu_seqlens_q.dim() == 1 && cu_seqlens_q.is_contiguous() && cu_seqlens_k.dim() == 1 &&
                    cu_seqlens_k.is_contiguous(),
                "cu_seqlens_q/k must be contiguous 1-D tensors");
    check_same_device(q, {&k, &v, &cu_seqlens_q, &cu_seqlens_k});
    TORCH_CHECK(q.dim() == 3, "varlen q must be [total_q, heads, head_dim]");

    const int total_q = q.size(0);
    const int heads = q.size(1);
    const int head_dim = q.size(2);
    const int batch = cu_seqlens_q.numel() - 1;
    const int kv_heads = k.size(-2);

    TORCH_CHECK(cu_seqlens_k.numel() == batch + 1, "cu_seqlens_k must have batch+1 elements");
    TORCH_CHECK(heads % kv_heads == 0, "heads must be divisible by kv_heads");
    CHECK_SHAPE(q, total_q, heads, head_dim);

    auto out = torch::empty_like(q);

    ForwardParams params{};
    init_common(params, q, k, v, out, batch, static_cast<int>(max_seqlen_q), static_cast<int>(max_seqlen_k), heads,
                head_dim, kv_heads, cu_seqlens_q.data_ptr<int>(), cu_seqlens_k.data_ptr<int>(), is_causal,
                resolve_softmax_scale(softmax_scale, head_dim));

    if (block_table_.has_value()) {
        const auto &block_table = block_table_.value();
        CHECK_DEVICE(block_table);
        TORCH_CHECK(block_table.scalar_type() == torch::kInt32, "block_table must be int32");
        TORCH_CHECK(block_table.dim() == 2, "block_table must be [batch, max_blocks_per_seq]");
        TORCH_CHECK(block_table.size(0) == batch, "block_table batch must match cu_seqlens_q");
        check_block_table_layout(q, block_table);
        TORCH_CHECK(k.dim() == 4, "paged k must be [num_blocks, page_block_size, kv_heads, head_dim]");

        const int num_blocks = k.size(0);
        const int page_block_size = k.size(1);
        check_page_block_size(page_block_size);
        CHECK_SHAPE(k, num_blocks, page_block_size, kv_heads, head_dim);
        CHECK_SHAPE(v, num_blocks, page_block_size, kv_heads, head_dim);

        params.block_table = block_table.data_ptr<int>();
        params.block_table_batch_stride = block_table.stride(0);
        params.page_block_size = page_block_size;
        params.k_cache_block_stride = k.stride(0);
        params.v_cache_block_stride = v.stride(0);
    } else {
        // 上游此处按 total_q 校验 K/V 行数，Q 与 K 长度不同的 varlen（带 cached prefix 的
        // chunked prefill）会被误拒。K/V 的真实长度是 cu_seqlens_k[-1]，与 total_q 无关。
        const int total_k = k.size(0);
        TORCH_CHECK(k.dim() == 3, "varlen k must be [total_k, kv_heads, head_dim]");
        CHECK_SHAPE(k, total_k, kv_heads, head_dim);
        CHECK_SHAPE(v, total_k, kv_heads, head_dim);
    }

    run_flash_attention_forward(params, at::cuda::getCurrentCUDAStream());
    return out;
}

/// \brief 在调用方当前 CUDA stream 上让一个 FP16/BF16 query token 读取 dense 或 paged KV。
/// \param q [B,1,H,D]；k_cache/v_cache 是匹配的 dense 或 [blocks,page,Hkv,D] CUDA tensor。
/// \param seqlens_k 与 block_table 选择 cache 寻址模式；不修改 cache 或 metadata。
/// \return 新分配的 [B,1,H,D] tensor；extension 构建后可被 CUDA graph 捕获。
/// \throws device、dtype、rank、shape、page size 或 GQA 契约不合法时由 TORCH_CHECK 报错。
at::Tensor flash_attn_with_kvcache_cuda(const torch::Tensor &q, const torch::Tensor &k_cache,
                                        const torch::Tensor &v_cache, const std::optional<torch::Tensor> &seqlens_k_,
                                        const std::optional<torch::Tensor> &block_table_, bool is_causal,
                                        std::optional<double> softmax_scale, int64_t num_splits) {
    const at::cuda::CUDAGuard guard(q.device());
    check_fp_dtype(q, k_cache, v_cache);
    CHECK_DEVICE(q);
    CHECK_DEVICE(k_cache);
    CHECK_DEVICE(v_cache);
    CHECK_LAST_DIM_CONTIG(q);
    CHECK_LAST_DIM_CONTIG(k_cache);
    CHECK_LAST_DIM_CONTIG(v_cache);
    check_same_device(q, {&k_cache, &v_cache});
    TORCH_CHECK(q.dim() == 4, "decode q must be [batch, 1, heads, head_dim]");

    const int batch = q.size(0);
    const int seqlen_q = q.size(1);
    const int heads = q.size(2);
    const int head_dim = q.size(3);
    const int kv_heads = k_cache.size(-2);

    TORCH_CHECK(seqlen_q == 1, "flash decoding expects seqlen_q == 1, got ", seqlen_q);
    TORCH_CHECK(heads % kv_heads == 0, "heads must be divisible by kv_heads");
    CHECK_SHAPE(q, batch, seqlen_q, heads, head_dim);

    const bool paged_kv = block_table_.has_value();
    int seqlen_k;
    int page_block_size = 0;
    if (paged_kv) {
        const auto &block_table = block_table_.value();
        CHECK_DEVICE(block_table);
        TORCH_CHECK(block_table.scalar_type() == torch::kInt32, "block_table must be int32");
        TORCH_CHECK(block_table.dim() == 2, "block_table must be [batch, max_blocks_per_seq]");
        TORCH_CHECK(block_table.size(0) == batch, "block_table batch must match q");
        check_block_table_layout(q, block_table);

        const int num_blocks = k_cache.size(0);
        page_block_size = k_cache.size(1);
        check_page_block_size(page_block_size);
        seqlen_k = static_cast<int>(block_table.size(1)) * page_block_size;
        CHECK_SHAPE(k_cache, num_blocks, page_block_size, kv_heads, head_dim);
        CHECK_SHAPE(v_cache, num_blocks, page_block_size, kv_heads, head_dim);
    } else {
        seqlen_k = k_cache.size(1);
        CHECK_SHAPE(k_cache, batch, seqlen_k, kv_heads, head_dim);
        CHECK_SHAPE(v_cache, batch, seqlen_k, kv_heads, head_dim);
    }

    auto out = torch::empty_like(q);

    ForwardParams params{};
    init_common(params, q, k_cache, v_cache, out, batch, seqlen_q, seqlen_k, heads, head_dim, kv_heads, nullptr,
                nullptr, is_causal, resolve_softmax_scale(softmax_scale, head_dim));

    if (paged_kv) {
        const auto &block_table = block_table_.value();
        params.block_table = block_table.data_ptr<int>();
        params.block_table_batch_stride = block_table.stride(0);
        params.page_block_size = page_block_size;
        params.k_cache_block_stride = k_cache.stride(0);
        params.v_cache_block_stride = v_cache.stride(0);
    }

    if (seqlens_k_.has_value()) {
        const auto &seqlens_k = seqlens_k_.value();
        CHECK_DEVICE(seqlens_k);
        TORCH_CHECK(seqlens_k.scalar_type() == torch::kInt32, "seqlens_k must be int32");
        TORCH_CHECK(seqlens_k.dim() == 1 && seqlens_k.numel() == batch && seqlens_k.is_contiguous(),
                    "seqlens_k must be contiguous [batch]");
        check_same_device(q, {&seqlens_k});
        params.seqlens_k = seqlens_k.data_ptr<int>();
    }

    const auto opts = q.options();
    auto softmax_lse = torch::empty({batch, heads}, opts.dtype(at::kFloat));
    params.softmax_lse_ptr = softmax_lse.data_ptr();

    // split 数必须按 kernel 实际实例化的 tile 宽度计算：paged 且 page=16 时 tile 是 16 而
    // 不是 64，用 64 算出的 n_block 数会偏小并让 split 覆盖不到全部 KV。
    const int block_n = paged_kv ? paged_block_n(page_block_size) : 64;
    const int num_n_blocks = (seqlen_k + block_n - 1) / block_n;

    params.num_splits = static_cast<int>(num_splits);
    if (params.num_splits < 1) {
        params.num_splits = num_splits_heuristic(batch * heads, num_n_blocks, 128);
    }
    if (params.num_splits > num_n_blocks) {
        params.num_splits = num_n_blocks;
    }

    // 这两个 accum buffer 只在 split>1 时被 kernel 读写；用局部 Tensor 持有所有权，函数
    // 返回前 kernel 已在同一 stream 上排队，stream-ordered 释放不会提前回收。
    at::Tensor softmax_lse_accum;
    at::Tensor out_accum;
    if (params.num_splits > 1) {
        softmax_lse_accum = torch::full({params.num_splits, batch, heads}, -std::numeric_limits<float>::infinity(),
                                        opts.dtype(at::kFloat));
        out_accum = torch::empty({params.num_splits, batch, heads, head_dim}, opts.dtype(at::kFloat));
        params.softmax_lseaccum_ptr = softmax_lse_accum.data_ptr();
        params.oaccum_ptr = out_accum.data_ptr();
    }

    run_flash_attention_with_kv_cache(params, at::cuda::getCurrentCUDAStream());
    return out;
}

// paged_decode_quantized 系列共用的冻结工作点校验：
// payload=int8/E4M3FN、head_dim∈{128,256}、block_size=16、num_q_heads 整除 num_kv_heads；
// 两种 1-byte payload 共用 warp 映射，其余 shape 显式拒绝，不做静默降级。head 数量本身
// 不进 kernel 的线程映射（grid 按 (batch, q_head) 展开，kv_head 由整除比例算出），
// 所以不冻结具体的 GQA 比例；head_dim 与页长决定 lane / token 组映射，必须逐档实例化。
struct DecodeQuantizedShape {
    int batch;
    int num_q_heads;
    int head_dim;
    int num_kv_heads;
    bool is_fp8;
};

DecodeQuantizedShape check_paged_decode_quantized_inputs(const char *op_name, const torch::Tensor &q,
                                                         const torch::Tensor &k_cache, const torch::Tensor &v_cache,
                                                         const torch::Tensor &k_scales, const torch::Tensor &v_scales,
                                                         const torch::Tensor &block_table,
                                                         const torch::Tensor &context_lens) {
    CHECK_DEVICE(q);
    CHECK_DEVICE(k_cache);
    CHECK_DEVICE(v_cache);
    CHECK_DEVICE(k_scales);
    CHECK_DEVICE(v_scales);
    CHECK_DEVICE(block_table);
    CHECK_DEVICE(context_lens);

    TORCH_CHECK(q.scalar_type() == torch::kFloat16 || q.scalar_type() == torch::kBFloat16, op_name,
                ": q must be fp16/bf16, got ", q.scalar_type());
    TORCH_CHECK(q.dim() == 3, op_name, ": q must be [batch, num_q_heads, head_dim]");
    CHECK_LAST_DIM_CONTIG(q);

    const int batch = q.size(0);
    const int num_q_heads = q.size(1);
    const int head_dim = q.size(2);

    TORCH_CHECK(head_dim == 128 || head_dim == 256, op_name, " only supports head_dim=128 or 256, got ", head_dim,
                " (冻结工作点；其余 head_dim 不静默降级)");

    const auto payload_dtype = k_cache.scalar_type();
    TORCH_CHECK(payload_dtype == torch::kChar || payload_dtype == c10::ScalarType::Float8_e4m3fn, op_name,
                ": K/V payload must be signed torch.int8 or torch.float8_e4m3fn");
    TORCH_CHECK(v_cache.scalar_type() == payload_dtype, op_name, ": K/V payload dtype must match");
    TORCH_CHECK(k_cache.sizes() == v_cache.sizes() && k_cache.dim() == 4, op_name,
                ": K/V payload must share shape and be [num_blocks, block_size, num_kv_heads, head_dim]");
    TORCH_CHECK(k_cache.is_contiguous() && v_cache.is_contiguous(), op_name,
                " requires contiguous K/V payload");
    // decode kernel 每 lane 做 128 位向量载入（LDG.E.128）。页内所有偏移都是
    // head_dim 的倍数、段内偏移是 16 的倍数，因此基址 16 字节对齐即全程对齐。
    // contiguous 不蕴含这一点：非零 storage_offset 的 1-byte payload view 可以是错位的。
    // 这里显式拒绝而不是退回窄载入——后者会让每个 payload 退化成多条 LDG，在真实推理
    // 路径上恒定付出成倍的访存指令。引擎侧的 KV cache 由单块分配切片而来，必然满足。
    constexpr int64_t kPayloadAlignBytes = 16;
    const auto check_payload_alignment = [&](const torch::Tensor &payload, const char *name) {
        const auto misalign = reinterpret_cast<uintptr_t>(payload.data_ptr()) % kPayloadAlignBytes;
        TORCH_CHECK(misalign == 0, op_name, ": ", name, " must be 16-byte aligned (got data_ptr offset ", misalign,
                    "); 用连续且对齐的 KV cache 视图");
    };
    check_payload_alignment(k_cache, "k_cache");
    check_payload_alignment(v_cache, "v_cache");

    const int block_size = k_cache.size(1);
    const int num_kv_heads = k_cache.size(2);
    TORCH_CHECK(block_size == 16, op_name, " only supports block_size=16, got ", block_size);
    TORCH_CHECK(k_cache.size(3) == head_dim, op_name, ": K/V payload head_dim must match q");
    TORCH_CHECK(num_kv_heads > 0 && num_q_heads % num_kv_heads == 0, op_name,
                ": num_q_heads must be divisible by num_kv_heads");

    auto expect_scale_shape = [&](const at::Tensor &scales, const char *name) {
        TORCH_CHECK(scales.scalar_type() == torch::kFloat32, op_name, ": ", name, " must be float32");
        TORCH_CHECK(scales.sizes() == k_cache.sizes().slice(0, 3), op_name, ": ", name,
                    " shape must equal payload.shape[:-1]");
        TORCH_CHECK(scales.is_contiguous(), op_name, ": ", name, " must be contiguous");
    };
    expect_scale_shape(k_scales, "k_scales");
    expect_scale_shape(v_scales, "v_scales");

    TORCH_CHECK(block_table.scalar_type() == torch::kInt32, op_name, ": block_table must be int32");
    TORCH_CHECK(block_table.dim() == 2 && block_table.size(0) == batch && block_table.stride(1) == 1, op_name,
                ": block_table must be row-contiguous [batch, max_blocks]");
    TORCH_CHECK(context_lens.scalar_type() == torch::kInt32, op_name, ": context_lens must be int32");
    TORCH_CHECK(context_lens.dim() == 1 && context_lens.numel() == batch && context_lens.is_contiguous(), op_name,
                ": context_lens must be contiguous [batch]");

    return DecodeQuantizedShape{batch, num_q_heads, head_dim, num_kv_heads,
                                payload_dtype == c10::ScalarType::Float8_e4m3fn};
}

/// \brief 在调用方当前 CUDA stream 上 decode scale-only INT8/FP8 paged KV。
/// \param q 为 [B,H,D] FP16/BF16；k_cache/v_cache 为 [blocks,page,Hkv,D] int8/E4M3FN；scale 是匹配的 FP32 页。
/// \param block_table 是 CUDA int32 [B,max_blocks]，context_lens 是 CUDA int32 [B]，共同选择物理 token。
/// \return 新分配的 q 同 shape tensor；不修改输入或 cache，可被 CUDA graph 捕获。
/// \throws device、dtype、layout、冻结 shape 或 block table 契约不合法时由 TORCH_CHECK 报错。
at::Tensor paged_decode_quantized_cuda(const torch::Tensor &q, const torch::Tensor &k_cache,
                                       const torch::Tensor &v_cache, const torch::Tensor &k_scales,
                                       const torch::Tensor &v_scales, const torch::Tensor &block_table,
                                       const torch::Tensor &context_lens, std::optional<double> softmax_scale) {
    const at::cuda::CUDAGuard guard(q.device());
    const auto shape = check_paged_decode_quantized_inputs("paged_decode_quantized", q, k_cache, v_cache, k_scales,
                                                           v_scales, block_table, context_lens);
    const int batch = shape.batch, num_q_heads = shape.num_q_heads, head_dim = shape.head_dim,
              num_kv_heads = shape.num_kv_heads;

    auto out = torch::empty_like(q);

    mfa_quant::PagedDecodeQuantizedParams params{};
    params.q_ptr = q.data_ptr();
    params.k_cache_ptr = k_cache.data_ptr();
    params.v_cache_ptr = v_cache.data_ptr();
    params.k_scales_ptr = k_scales.data_ptr<float>();
    params.v_scales_ptr = v_scales.data_ptr<float>();
    params.out_ptr = out.data_ptr();
    params.block_table_ptr = block_table.data_ptr<int32_t>();
    params.context_lens_ptr = context_lens.data_ptr<int32_t>();

    params.q_batch_stride = q.stride(0);
    params.q_head_stride = q.stride(1);
    params.k_block_stride = k_cache.stride(0);
    params.k_token_stride = k_cache.stride(1);
    params.k_head_stride = k_cache.stride(2);
    params.v_block_stride = v_cache.stride(0);
    params.v_token_stride = v_cache.stride(1);
    params.v_head_stride = v_cache.stride(2);
    params.ks_block_stride = k_scales.stride(0);
    params.ks_token_stride = k_scales.stride(1);
    params.ks_head_stride = k_scales.stride(2);
    params.vs_block_stride = v_scales.stride(0);
    params.vs_token_stride = v_scales.stride(1);
    params.vs_head_stride = v_scales.stride(2);
    params.o_batch_stride = out.stride(0);
    params.o_head_stride = out.stride(1);
    params.block_table_batch_stride = block_table.stride(0);

    params.batch = batch;
    params.num_q_heads = num_q_heads;
    params.num_kv_heads = num_kv_heads;
    params.head_dim = head_dim;
    params.softmax_scale = resolve_softmax_scale(softmax_scale, head_dim);
    params.is_bf16 = q.scalar_type() == torch::kBFloat16;
    params.is_fp8 = shape.is_fp8;

    mfa_quant::run_paged_decode_quantized(params, at::cuda::getCurrentCUDAStream());
    return out;
}

/// \brief 在当前 CUDA stream 上执行 scale-only INT8/FP8 paged decode 的 split-K 第一阶段。
/// \param q/cache/scales/block_table/context_lens 与 paged_decode_quantized_cuda 的 layout 和 device 契约相同。
/// \param kv_per_split 是正且按 block size 对齐的 token span；num_splits 是独立区间数。
/// \return {partial_out [B,S,H,D], partial_lse [B,S,H] FP32}；不修改输入，可被 CUDA graph 捕获。
/// \throws decode 输入或 split 几何不合法时由 TORCH_CHECK 报错。
// split-K 第一阶段：kv_per_split 由调用方（Python）按 block_size 对齐好，
// 这里只按它切 grid.z 并按 [split*kv_per_split, min(...)) 跑，见
// paged_decode_quantized_splitk.cu 文件头。返回 (partial_out, partial_lse)，
// 第二阶段用 paged_decode_quantized_merge_cuda 归并。
std::tuple<at::Tensor, at::Tensor> paged_decode_quantized_splitk_cuda(
    const torch::Tensor &q, const torch::Tensor &k_cache, const torch::Tensor &v_cache, const torch::Tensor &k_scales,
    const torch::Tensor &v_scales, const torch::Tensor &block_table, const torch::Tensor &context_lens,
    int64_t kv_per_split, int64_t num_splits, std::optional<double> softmax_scale) {
    const at::cuda::CUDAGuard guard(q.device());
    const auto shape = check_paged_decode_quantized_inputs("paged_decode_quantized_splitk", q, k_cache, v_cache,
                                                           k_scales, v_scales, block_table, context_lens);
    const int batch = shape.batch, num_q_heads = shape.num_q_heads, head_dim = shape.head_dim,
              num_kv_heads = shape.num_kv_heads;
    TORCH_CHECK(kv_per_split > 0 && kv_per_split % 16 == 0,
                "paged_decode_quantized_splitk: kv_per_split must be a "
                "positive multiple of block_size=16, got ",
                kv_per_split);
    TORCH_CHECK(num_splits >= 1, "paged_decode_quantized_splitk: num_splits must be >= 1, got ", num_splits);

    auto partial_out = torch::empty({batch, num_splits, num_q_heads, head_dim}, q.options());
    auto partial_lse = torch::empty({batch, num_splits, num_q_heads}, q.options().dtype(at::kFloat));

    mfa_quant::PagedDecodeQuantizedSplitKParams params{};
    params.q_ptr = q.data_ptr();
    params.k_cache_ptr = k_cache.data_ptr();
    params.v_cache_ptr = v_cache.data_ptr();
    params.k_scales_ptr = k_scales.data_ptr<float>();
    params.v_scales_ptr = v_scales.data_ptr<float>();
    params.partial_out_ptr = partial_out.data_ptr();
    params.partial_lse_ptr = partial_lse.data_ptr<float>();
    params.block_table_ptr = block_table.data_ptr<int32_t>();
    params.context_lens_ptr = context_lens.data_ptr<int32_t>();

    params.q_batch_stride = q.stride(0);
    params.q_head_stride = q.stride(1);
    params.k_block_stride = k_cache.stride(0);
    params.k_token_stride = k_cache.stride(1);
    params.k_head_stride = k_cache.stride(2);
    params.v_block_stride = v_cache.stride(0);
    params.v_token_stride = v_cache.stride(1);
    params.v_head_stride = v_cache.stride(2);
    params.ks_block_stride = k_scales.stride(0);
    params.ks_token_stride = k_scales.stride(1);
    params.ks_head_stride = k_scales.stride(2);
    params.vs_block_stride = v_scales.stride(0);
    params.vs_token_stride = v_scales.stride(1);
    params.vs_head_stride = v_scales.stride(2);
    params.po_batch_stride = partial_out.stride(0);
    params.po_split_stride = partial_out.stride(1);
    params.po_head_stride = partial_out.stride(2);
    params.pl_batch_stride = partial_lse.stride(0);
    params.pl_split_stride = partial_lse.stride(1);
    params.block_table_batch_stride = block_table.stride(0);

    params.batch = batch;
    params.num_q_heads = num_q_heads;
    params.num_kv_heads = num_kv_heads;
    params.head_dim = head_dim;
    params.num_splits = static_cast<int>(num_splits);
    params.kv_per_split = static_cast<int>(kv_per_split);
    params.softmax_scale = resolve_softmax_scale(softmax_scale, head_dim);
    params.is_bf16 = q.scalar_type() == torch::kBFloat16;
    params.is_fp8 = shape.is_fp8;

    mfa_quant::run_paged_decode_quantized_splitk(params, at::cuda::getCurrentCUDAStream());
    return {partial_out, partial_lse};
}

/// \brief 在调用方当前 CUDA stream 上归并 split-K INT8/FP8 decode partial。
/// \param partial_out 是连续的 [B,S,H,D] FP16/BF16，partial_lse 是连续的 [B,S,H] FP32 CUDA tensor。
/// \return 新分配的 [B,H,D] tensor，不修改 partial 输入，可被 CUDA graph 捕获。
/// \throws device、dtype、rank、shape 或 layout 不合法时由 TORCH_CHECK 报错。
// LSE 归并第二阶段。
at::Tensor paged_decode_quantized_merge_cuda(const torch::Tensor &partial_out, const torch::Tensor &partial_lse) {
    const at::cuda::CUDAGuard guard(partial_out.device());
    CHECK_DEVICE(partial_out);
    CHECK_DEVICE(partial_lse);
    TORCH_CHECK(partial_out.scalar_type() == torch::kFloat16 || partial_out.scalar_type() == torch::kBFloat16,
                "paged_decode_quantized_merge: partial_out must be fp16/bf16");
    TORCH_CHECK(partial_out.dim() == 4,
                "paged_decode_quantized_merge: partial_out must be [batch, splits, "
                "num_q_heads, head_dim]");
    TORCH_CHECK(partial_out.is_contiguous(), "paged_decode_quantized_merge: partial_out must be contiguous");
    TORCH_CHECK(partial_lse.scalar_type() == torch::kFloat32,
                "paged_decode_quantized_merge: partial_lse must be "
                "float32");
    const int batch = partial_out.size(0);
    const int num_splits = partial_out.size(1);
    const int num_q_heads = partial_out.size(2);
    const int head_dim = partial_out.size(3);
    TORCH_CHECK(partial_lse.sizes() == torch::IntArrayRef({batch, num_splits, num_q_heads}),
                "paged_decode_quantized_merge: partial_lse shape must be [batch, splits, num_q_heads]");
    TORCH_CHECK(partial_lse.is_contiguous(), "paged_decode_quantized_merge: partial_lse must be contiguous");
    TORCH_CHECK(head_dim <= 1024, "paged_decode_quantized_merge: head_dim=", head_dim,
                " exceeds one CTA's max thread count (one thread per head_dim element)");

    auto out = torch::empty({batch, num_q_heads, head_dim}, partial_out.options());

    mfa_quant::PagedDecodeQuantizedMergeParams params{};
    params.partial_out_ptr = partial_out.data_ptr();
    params.partial_lse_ptr = partial_lse.data_ptr<float>();
    params.out_ptr = out.data_ptr();
    params.po_batch_stride = partial_out.stride(0);
    params.po_split_stride = partial_out.stride(1);
    params.po_head_stride = partial_out.stride(2);
    params.pl_batch_stride = partial_lse.stride(0);
    params.pl_split_stride = partial_lse.stride(1);
    params.o_batch_stride = out.stride(0);
    params.o_head_stride = out.stride(1);
    params.batch = batch;
    params.num_q_heads = num_q_heads;
    params.num_splits = num_splits;
    params.head_dim = head_dim;
    params.is_bf16 = partial_out.scalar_type() == torch::kBFloat16;

    mfa_quant::run_paged_decode_quantized_merge(params, at::cuda::getCurrentCUDAStream());
    return out;
}

}  // namespace mfa

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "nano-vllm-opt operators.attention CUDA/CuTe backend";
    m.def("flash_attn_func", &mfa::flash_attn_func_cuda, py::arg("q"), py::arg("k"), py::arg("v"),
          py::arg("is_causal") = false, py::arg("softmax_scale") = std::nullopt);
    m.def("flash_attn_varlen_func", &mfa::flash_attn_varlen_func_cuda, py::arg("q"), py::arg("k"), py::arg("v"),
          py::arg("cu_seqlens_q"), py::arg("cu_seqlens_k"), py::arg("max_seqlen_q"), py::arg("max_seqlen_k"),
          py::arg("is_causal") = false, py::arg("softmax_scale") = std::nullopt, py::arg("block_table") = std::nullopt);
    m.def("flash_attn_with_kvcache", &mfa::flash_attn_with_kvcache_cuda, py::arg("q"), py::arg("k_cache"),
          py::arg("v_cache"), py::arg("seqlens_k") = std::nullopt, py::arg("block_table") = std::nullopt,
          py::arg("is_causal") = false, py::arg("softmax_scale") = std::nullopt, py::arg("num_splits") = 0);
    m.def("paged_prefill_quantized", &mfa_prefill_quant::paged_prefill_quantized_cuda, py::arg("q"), py::arg("k_cache"),
          py::arg("v_cache"), py::arg("k_scales"), py::arg("v_scales"), py::arg("block_table"), py::arg("cu_seqlens_q"),
          py::arg("cu_seqlens_k"), py::arg("softmax_scale"));
    m.def("paged_decode_quantized", &mfa::paged_decode_quantized_cuda, py::arg("q"), py::arg("k_cache"),
          py::arg("v_cache"), py::arg("k_scales"), py::arg("v_scales"), py::arg("block_table"), py::arg("context_lens"),
          py::arg("softmax_scale") = std::nullopt);
    m.def("paged_decode_quantized_splitk", &mfa::paged_decode_quantized_splitk_cuda, py::arg("q"), py::arg("k_cache"),
          py::arg("v_cache"), py::arg("k_scales"), py::arg("v_scales"), py::arg("block_table"), py::arg("context_lens"),
          py::arg("kv_per_split"), py::arg("num_splits"), py::arg("softmax_scale") = std::nullopt);
    m.def("paged_decode_quantized_merge", &mfa::paged_decode_quantized_merge_cuda, py::arg("partial_out"),
          py::arg("partial_lse"));
}
