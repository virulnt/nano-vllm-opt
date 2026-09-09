// INT8/FP8 scale-only paged prefill 的 CUDA 入口：校验、参数打包与 launch。
// 计算映射在 paged_prefill_quantized.cuh：一个 CTA 负责 kBlockM 行 query 与一个 q_head，
// K/V tile 反量化进 shared memory 后被这 kBlockM 行共享，QK/PV 走 mma.m16n8k16。
// 该实现复用 prefill.cuh 的 CuTe 模板；量化格式不受支持时显式报错，不回退到别的 backend。

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp8.h>
#include <torch/types.h>

#include "dispatch.h"
#include "paged_prefill_quantized.cuh"

namespace mfa_prefill_quant {
namespace {

// Q tile 行数固定 64（= kNWarps * 16，Score 的 m_tiles 断言要求）；KV tile 宽度与
// page_block_size 解耦，因为 QuantTile 逐行解 block table。
constexpr int kBlockM = 64;
constexpr int kBlockN = 64;
constexpr int kNWarps = 4;
// cp.async / uint4 一次搬 16 字节，即 8 个 fp16/bf16 元素。
constexpr int kVecElems = 8;

struct Shape {
    int total_q;
    int num_seqs;
    int q_heads;
    int kv_heads;
    int head_dim;
    int block_size;
    int num_blocks;
    int max_blocks;
};

Shape check_inputs(const char *op_name, const at::Tensor &q, const at::Tensor &kc, const at::Tensor &vc,
                   const at::Tensor &ks, const at::Tensor &vs, const at::Tensor &table, const at::Tensor &cuq,
                   const at::Tensor &cuk) {
    TORCH_CHECK(q.is_cuda() && kc.is_cuda() && vc.is_cuda() && ks.is_cuda() && vs.is_cuda() && table.is_cuda() &&
                    cuq.is_cuda() && cuk.is_cuda(),
                op_name, " requires CUDA tensors");
    TORCH_CHECK(q.device() == kc.device() && q.device() == vc.device() && q.device() == ks.device() &&
                    q.device() == vs.device() && q.device() == table.device() && q.device() == cuq.device() &&
                    q.device() == cuk.device(),
                op_name, " requires one CUDA device");
    TORCH_CHECK(q.scalar_type() == at::kHalf || q.scalar_type() == at::kBFloat16, op_name, ": q must be fp16/bf16");
    TORCH_CHECK(q.dim() == 3 && q.size(0) > 0 && q.size(1) > 0 && q.size(2) > 0 && q.stride(-1) == 1, op_name,
                ": q must be nonempty [total_q,q_heads,head_dim] with contiguous last dimension");
    // Q/O 的 gmem 搬运是 16 字节向量化的 cp.async / st.global，所以每一行的首地址都必须
    // 16 字节对齐。这条比 stride(-1)==1 更强，不满足时显式报错而不是悄悄退化成标量拷贝。
    TORCH_CHECK(reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0 && q.stride(0) % kVecElems == 0 &&
                    q.stride(1) % kVecElems == 0,
                op_name, ": q rows must be 16-byte aligned (base address and row/head strides)");
    TORCH_CHECK((kc.scalar_type() == at::kChar || kc.scalar_type() == c10::ScalarType::Float8_e4m3fn) &&
                    vc.scalar_type() == kc.scalar_type() && kc.sizes() == vc.sizes() && kc.dim() == 4 &&
                    kc.size(0) > 0 && kc.size(1) > 0 && kc.size(2) > 0 && kc.size(3) > 0 && kc.is_contiguous() &&
                    vc.is_contiguous(),
                op_name, ": K/V must be nonempty matching contiguous int8 or E4M3FN [blocks,block,kv_heads,head_dim]");
    TORCH_CHECK(q.size(2) == kc.size(3) && q.size(1) % kc.size(2) == 0, op_name, ": q/KV head shape is invalid");
    const int block_size = static_cast<int>(kc.size(1));
    // 逐行查表用移位取代整数除法，因此要求 2 的幂；下界 16 与 Config.kvcache_block_size
    // 的断言一致（myvllm/config.py）。非法页大小显式报错，不做别的分块。
    TORCH_CHECK(block_size >= 16 && (block_size & (block_size - 1)) == 0, op_name,
                ": kv page block_size must be a power of two >= 16, got ", block_size);
    TORCH_CHECK(ks.scalar_type() == at::kFloat && vs.scalar_type() == at::kFloat &&
                    ks.sizes() == kc.sizes().slice(0, 3) && vs.sizes() == kc.sizes().slice(0, 3) &&
                    ks.is_contiguous() && vs.is_contiguous(),
                op_name, ": scales must be contiguous float32 payload.shape[:-1]");
    TORCH_CHECK(table.scalar_type() == at::kInt && table.dim() == 2 && table.size(1) > 0 && table.stride(1) == 1,
                op_name, ": block_table must be nonempty row-contiguous int32 [batch,max_blocks]");
    TORCH_CHECK(cuq.scalar_type() == at::kInt && cuk.scalar_type() == at::kInt && cuq.dim() == 1 && cuk.dim() == 1 &&
                    cuq.is_contiguous() && cuk.is_contiguous() && cuq.numel() == cuk.numel() && cuq.numel() >= 2 &&
                    table.size(0) == cuq.numel() - 1,
                op_name, ": cu_seqlens_q/k must be contiguous int32 [batch+1] matching block_table");
    return {static_cast<int>(q.size(0)),  static_cast<int>(cuq.numel() - 1), static_cast<int>(q.size(1)),
            static_cast<int>(kc.size(2)), static_cast<int>(q.size(2)),       block_size,
            static_cast<int>(kc.size(0)), static_cast<int>(table.size(1))};
}

int log2_exact(int value) {
    int shift = 0;
    while ((1 << shift) < value) ++shift;
    return shift;
}

template <typename Element, typename Payload>
void launch(const at::Tensor &q, const at::Tensor &kc, const at::Tensor &vc, const at::Tensor &ks, const at::Tensor &vs,
            const at::Tensor &table, const at::Tensor &cuq, const at::Tensor &cuk, at::Tensor &out, const Shape &shape,
            float scale) {
    mfa::prefill_quant::Params params{};
    mfa::ForwardParams &base = params.base;

    base.q_ptr = q.data_ptr();
    base.q_batch_stride = 0;  // varlen 路径用 cu_seqlens 定位序列起点
    base.q_row_stride = q.stride(0);
    base.q_head_stride = q.stride(1);
    base.o_ptr = out.data_ptr();
    base.o_batch_stride = 0;
    base.o_row_stride = out.stride(0);
    base.o_head_stride = out.stride(1);
    // K/V 走 payload + scale 页，不经 ForwardParams 的 k_ptr/v_ptr。
    base.k_ptr = nullptr;
    base.v_ptr = nullptr;

    base.is_causal = true;
    base.heads = shape.q_heads;
    base.kv_heads = shape.kv_heads;
    base.kv_group_size = shape.q_heads / shape.kv_heads;
    base.batch = shape.num_seqs;
    base.head_dim = shape.head_dim;
    base.softmax_scale = scale;
    base.softmax_scale_log2 = scale * static_cast<float>(M_LOG2E);
    base.cu_seqlens_q = cuq.data_ptr<int32_t>();
    base.cu_seqlens_k = cuk.data_ptr<int32_t>();
    base.block_table = table.data_ptr<int32_t>();
    base.block_table_batch_stride = static_cast<int>(table.stride(0));
    base.page_block_size = shape.block_size;

    params.k_payload = kc.data_ptr();
    params.v_payload = vc.data_ptr();
    params.k_scales = ks.data_ptr<float>();
    params.v_scales = vs.data_ptr<float>();
    params.payload_block_stride = kc.stride(0);
    params.payload_row_stride = kc.stride(1);
    params.payload_head_stride = kc.stride(2);
    params.scale_block_stride = ks.stride(0);
    params.scale_row_stride = ks.stride(1);
    params.num_blocks = shape.num_blocks;
    params.max_blocks = shape.max_blocks;
    params.page_shift = log2_exact(shape.block_size);
    params.page_mask = shape.block_size - 1;

    // grid.x 用不依赖 device 数据的上界：任何合法 cu_seqlens 下单条序列的 query 长度都不会
    // 超过 total_q - (num_seqs - 1)。这样 grid 只由张量形状决定，CUDA graph 重放时即使
    // cu_seqlens 换了 partition 也不会漏 tile；多出来的 tile 在 kernel 入口退出。
    const int max_q_bound = std::max(1, shape.total_q - shape.num_seqs + 1);

    MFA_HEAD_DIM_SWITCH(shape.head_dim, [&] {
        using Traits = mfa::ForwardKernelTraits<Element, kHeadDim, kBlockM, kBlockN, kNWarps, /*IsVarlen=*/true>;
        auto kernel = mfa::paged_prefill_quantized_kernel<Traits, Payload>;

        // Q tile 一块 + K/V 各一块（本路径没有 cp.async 双缓冲，K/V 只需单份）。
        constexpr int smem_size = (kBlockM + 2 * kBlockN) * kHeadDim * sizeof(Element);
        if constexpr (smem_size > 48 * 1024) {
            C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
        }

        const dim3 grid(cute::ceil_div(max_q_bound, kBlockM), shape.q_heads, shape.num_seqs);
        kernel<<<grid, Traits::kNThreads, smem_size, at::cuda::getCurrentCUDAStream()>>>(params);
    });
}

template <typename Element>
void launch_payload(const at::Tensor &q, const at::Tensor &kc, const at::Tensor &vc, const at::Tensor &ks,
                    const at::Tensor &vs, const at::Tensor &table, const at::Tensor &cuq, const at::Tensor &cuk,
                    at::Tensor &out, const Shape &shape, float scale) {
    if (kc.scalar_type() == at::kChar) {
        launch<Element, int8_t>(q, kc, vc, ks, vs, table, cuq, cuk, out, shape, scale);
    } else {
        launch<Element, __nv_fp8_e4m3>(q, kc, vc, ks, vs, table, cuq, cuk, out, shape, scale);
    }
}

}  // namespace

/// \brief 在当前 CUDA stream 上融合执行 scale-only INT8/FP8 paged prefill。
/// \param q CUDA FP16/BF16 [total_q,q_heads,head_dim]，最后一维连续，且每行首地址 16 字节对齐。
/// \param kc/vc 形状一致且连续的 INT8 或 E4M3FN [blocks,block,kv_heads,head_dim] payload 页；
///        block 必须是不小于 16 的 2 次幂。
/// \param ks/vs 连续的 FP32 [blocks,block,kv_heads] scale 页，索引与 payload 一致。
/// \param table CUDA int32 [batch,max_blocks] 物理 block table；行可以有 stride。
/// \param cuq/cuk 连续的 CUDA int32 [batch+1] 新 query 与总 KV prefix sum；首元素必须为零，
///        cuq 的末元素必须为 total_q，且每个活跃行均须满足 0 < q_len <= k_len。
/// \param scale softmax scale；该入口既不同步，也不写入输入。
/// \returns 带有缓存前缀右对齐 causal mask 的 CUDA [total_q,q_heads,head_dim]，dtype 与 q 相同。
/// \throws head_dim 不是 64 / 128 / 256、页大小非法或 Q 未对齐时同步 TORCH_CHECK；device 上的
///         prefix sum 或物理 block ID 非法时异步报告 CUDA 错误。
at::Tensor paged_prefill_quantized_cuda(const at::Tensor &q, const at::Tensor &kc, const at::Tensor &vc,
                                        const at::Tensor &ks, const at::Tensor &vs, const at::Tensor &table,
                                        const at::Tensor &cuq, const at::Tensor &cuk, double scale) {
    const at::cuda::CUDAGuard guard(q.device());
    const auto shape = check_inputs("paged_prefill_quantized", q, kc, vc, ks, vs, table, cuq, cuk);
    auto out = at::empty_like(q);
    TORCH_CHECK(reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0 && out.stride(0) % kVecElems == 0 &&
                    out.stride(1) % kVecElems == 0 && out.stride(2) == 1,
                "paged_prefill_quantized: output rows must be 16-byte aligned");
    if (q.scalar_type() == at::kHalf) {
        launch_payload<cutlass::half_t>(q, kc, vc, ks, vs, table, cuq, cuk, out, shape, static_cast<float>(scale));
    } else {
        launch_payload<cutlass::bfloat16_t>(q, kc, vc, ks, vs, table, cuq, cuk, out, shape, static_cast<float>(scale));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

}  // namespace mfa_prefill_quant
