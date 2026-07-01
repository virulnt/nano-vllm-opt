// Native CUDA fused INT8/FP8 scale-only paged prefill (correctness-first v1).
//
// Grid=(total_q, q_heads, ceil(head_dim/128)). A thread owns one output element
// and independently evaluates the causal, right-aligned online softmax over the
// paged K/V payload. This directly consumes payload plus per-token-per-KV-head
// FP32 scale pages; it intentionally never materializes a dense FP16/BF16 cache.
// Unlike decode, scales are applied per element before QK/PV accumulation: prefill
// must not use decode's scale-folding order. The repeated QK reduction per output lane is correctness-first, not a throughput
// claim. Current-stream launches have no host readback and are CUDA-graph safe
// after extension build. Static layout is checked by the wrapper; device-side
// checks trap on invalid prefix sums or block-table entries before dereferencing
// them, retaining graph safety without a host readback. The wrapper validates
// INT8/FP8 storage explicitly and never substitutes the Triton backend.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp8.h>
#include <torch/types.h>

namespace mfa_prefill_quant {
namespace {

constexpr int kThreads = 128;

// Metadata is CUDA-resident in production and may be replayed under a CUDA graph.
// Trap rather than read it on the host: malformed prefix sums or page IDs fail
// explicitly before an out-of-bounds dereference without adding synchronization.
__device__ __forceinline__ void require_valid_metadata(bool condition) {
    if (!condition) asm volatile("trap;");
}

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

Shape check_inputs(
    const char* op_name, const at::Tensor& q, const at::Tensor& kc, const at::Tensor& vc,
    const at::Tensor& ks, const at::Tensor& vs, const at::Tensor& table, const at::Tensor& cuq,
    const at::Tensor& cuk) {
    TORCH_CHECK(
        q.is_cuda() && kc.is_cuda() && vc.is_cuda() && ks.is_cuda() && vs.is_cuda() &&
            table.is_cuda() && cuq.is_cuda() && cuk.is_cuda(),
        op_name, " requires CUDA tensors");
    TORCH_CHECK(
        q.device() == kc.device() && q.device() == vc.device() && q.device() == ks.device() &&
            q.device() == vs.device() && q.device() == table.device() && q.device() == cuq.device() &&
            q.device() == cuk.device(),
        op_name, " requires one CUDA device");
    TORCH_CHECK(q.scalar_type() == at::kHalf || q.scalar_type() == at::kBFloat16,
                op_name, ": q must be fp16/bf16");
    TORCH_CHECK(q.dim() == 3 && q.size(0) > 0 && q.size(1) > 0 && q.size(2) > 0 && q.stride(-1) == 1,
                op_name, ": q must be nonempty [total_q,q_heads,head_dim] with contiguous last dimension");
    TORCH_CHECK(
        (kc.scalar_type() == at::kChar || kc.scalar_type() == c10::ScalarType::Float8_e4m3fn) &&
            vc.scalar_type() == kc.scalar_type() && kc.sizes() == vc.sizes() && kc.dim() == 4 &&
            kc.size(0) > 0 && kc.size(1) > 0 && kc.size(2) > 0 && kc.size(3) > 0 &&
            kc.is_contiguous() && vc.is_contiguous(),
        op_name, ": K/V must be nonempty matching contiguous int8 or E4M3FN [blocks,block,kv_heads,head_dim]");
    TORCH_CHECK(q.size(2) == kc.size(3) && q.size(1) % kc.size(2) == 0, op_name,
                ": q/KV head shape is invalid");
    TORCH_CHECK(
        ks.scalar_type() == at::kFloat && vs.scalar_type() == at::kFloat &&
            ks.sizes() == kc.sizes().slice(0, 3) && vs.sizes() == kc.sizes().slice(0, 3) &&
            ks.is_contiguous() && vs.is_contiguous(),
        op_name, ": scales must be contiguous float32 payload.shape[:-1]");
    TORCH_CHECK(table.scalar_type() == at::kInt && table.dim() == 2 && table.size(1) > 0 && table.stride(1) == 1,
                op_name, ": block_table must be nonempty row-contiguous int32 [batch,max_blocks]");
    TORCH_CHECK(cuq.scalar_type() == at::kInt && cuk.scalar_type() == at::kInt && cuq.dim() == 1 &&
                    cuk.dim() == 1 && cuq.is_contiguous() && cuk.is_contiguous() &&
                    cuq.numel() == cuk.numel() && cuq.numel() >= 1 && table.size(0) == cuq.numel() - 1,
                op_name, ": cu_seqlens_q/k must be contiguous int32 [batch+1] matching block_table");
    return {static_cast<int>(q.size(0)), static_cast<int>(cuq.numel() - 1), static_cast<int>(q.size(1)),
            static_cast<int>(kc.size(2)), static_cast<int>(q.size(2)), static_cast<int>(kc.size(1)),
            static_cast<int>(kc.size(0)), static_cast<int>(table.size(1))};
}

template <typename scalar_t, typename payload_t>
__global__ void paged_prefill_quantized_kernel(
    const scalar_t* __restrict__ q, const payload_t* __restrict__ kc, const payload_t* __restrict__ vc,
    const float* __restrict__ ks, const float* __restrict__ vs, scalar_t* __restrict__ out,
    const int32_t* __restrict__ table, const int32_t* __restrict__ cuq, const int32_t* __restrict__ cuk,
    int64_t qts, int64_t qhs, int64_t kbs, int64_t kts, int64_t khs, int64_t vbs, int64_t vts,
    int64_t vhs, int64_t ksbs, int64_t ksts, int64_t kshs, int64_t vsbs, int64_t vsts, int64_t vshs,
    int64_t ots, int64_t ohs, int64_t table_bs, int total_q, int num_seqs, int q_heads, int kv_heads,
    int head_dim, int block_size, int num_blocks, int max_blocks, float softmax_scale) {
    const int q_index = blockIdx.x;
    const int q_head = blockIdx.y;
    const int d = blockIdx.z * kThreads + threadIdx.x;
    if (d >= head_dim) return;

    // cu_seqlens is device-resident. A bounded scan avoids any host synchronization;
    // v1 favours correctness and supports arbitrary continuous-batch sequence counts.
    require_valid_metadata(cuq[0] == 0 && cuk[0] == 0 && cuq[num_seqs] == total_q);
    int sequence = 0;
    while (sequence + 1 < num_seqs && q_index >= cuq[sequence + 1]) ++sequence;
    const int q_start = cuq[sequence];
    const int q_end = cuq[sequence + 1];
    const int q_len = q_end - q_start;
    const int k_start = cuk[sequence];
    const int k_end = cuk[sequence + 1];
    const int k_len = k_end - k_start;
    require_valid_metadata(q_start >= 0 && q_len > 0 && q_index >= q_start && q_index < q_end);
    require_valid_metadata(k_start >= 0 && k_len >= q_len);
    const int q_position = q_index - q_start;
    const int visible_k = k_len - q_len + q_position + 1;  // right-aligned causal mask
    if (visible_k <= 0) {
        out[int64_t(q_index) * ots + int64_t(q_head) * ohs + d] = static_cast<scalar_t>(0.f);
        return;
    }

    const int kv_head = q_head * kv_heads / q_heads;
    const scalar_t* q_row = q + int64_t(q_index) * qts + int64_t(q_head) * qhs;
    const int32_t* table_row = table + int64_t(sequence) * table_bs;
    float m = -1e38f;
    float l = 0.f;
    float acc = 0.f;
    for (int token = 0; token < visible_k; ++token) {
        const int pos = token % block_size;
        const int logical_block = token / block_size;
        require_valid_metadata(logical_block >= 0 && logical_block < max_blocks);
        const int64_t physical_block = table_row[logical_block];
        require_valid_metadata(physical_block >= 0 && physical_block < num_blocks);
        const int64_t k_base = physical_block * kbs + int64_t(pos) * kts + int64_t(kv_head) * khs;
        const float k_scale = ks[physical_block * ksbs + int64_t(pos) * ksts + int64_t(kv_head) * kshs];
        float dot = 0.f;
        for (int j = 0; j < head_dim; ++j) {
            // Prefill deliberately does not use decode's K scale folding: each
            // payload element is first dequantized in FP32 inside the QK sum.
            dot += static_cast<float>(q_row[j]) * (k_scale * static_cast<float>(kc[k_base + j]));
        }
        const float score = dot * softmax_scale;
        const float next_m = fmaxf(m, score);
        const float correction = __expf(m - next_m);
        const float p = __expf(score - next_m);
        const int64_t v_base = physical_block * vbs + int64_t(pos) * vts + int64_t(kv_head) * vhs;
        const float v_scale = vs[physical_block * vsbs + int64_t(pos) * vsts + int64_t(kv_head) * vshs];
        // Likewise dequantize V before its weighted PV contribution rather
        // than folding the scale into p as the decode kernel intentionally does.
        acc = acc * correction + p * (v_scale * static_cast<float>(vc[v_base + d]));
        l = l * correction + p;
        m = next_m;
    }
    out[int64_t(q_index) * ots + int64_t(q_head) * ohs + d] = static_cast<scalar_t>(acc / (l > 0.f ? l : 1.f));
}

template <typename scalar_t, typename payload_t>
void launch(
    const at::Tensor& q, const at::Tensor& kc, const at::Tensor& vc, const at::Tensor& ks,
    const at::Tensor& vs, const at::Tensor& table, const at::Tensor& cuq, const at::Tensor& cuk,
    at::Tensor& out, const Shape& shape, float scale) {
    const dim3 grid(shape.total_q, shape.q_heads, (shape.head_dim + kThreads - 1) / kThreads);
    paged_prefill_quantized_kernel<scalar_t, payload_t><<<grid, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
        q.data_ptr<scalar_t>(), reinterpret_cast<const payload_t*>(kc.data_ptr()),
        reinterpret_cast<const payload_t*>(vc.data_ptr()), ks.data_ptr<float>(), vs.data_ptr<float>(),
        out.data_ptr<scalar_t>(), table.data_ptr<int32_t>(), cuq.data_ptr<int32_t>(), cuk.data_ptr<int32_t>(),
        q.stride(0), q.stride(1), kc.stride(0), kc.stride(1), kc.stride(2), vc.stride(0), vc.stride(1),
        vc.stride(2), ks.stride(0), ks.stride(1), ks.stride(2), vs.stride(0), vs.stride(1), vs.stride(2),
        out.stride(0), out.stride(1), table.stride(0), shape.total_q, shape.num_seqs, shape.q_heads,
        shape.kv_heads, shape.head_dim, shape.block_size, shape.num_blocks, shape.max_blocks, scale);
}

}  // namespace

/// \brief Fused scale-only INT8/FP8 paged prefill on the current CUDA stream.
/// \param q CUDA FP16/BF16 [total_q,q_heads,head_dim], last dimension contiguous.
/// \param kc/vc matching contiguous INT8 or E4M3FN [blocks,block,kv_heads,head_dim] payload pages.
/// \param ks/vs contiguous FP32 [blocks,block,kv_heads] scale pages indexed with the payload.
/// \param table CUDA int32 [batch,max_blocks] physical block table; its rows may be strided.
/// \param cuq/cuk contiguous CUDA int32 [batch+1] new-query and total-KV prefix sums; the first
///        entries must be zero, cuq's final entry total_q, and every active row needs 0 < q_len <= k_len.
/// \param scale softmax scale; this entry neither synchronizes nor writes any input.
/// \returns CUDA [total_q,q_heads,head_dim] with q's dtype and a right-aligned causal mask for cached prefixes.
/// \throws CUDA error asynchronously if device-resident prefix sums or physical block IDs are invalid.
at::Tensor paged_prefill_quantized_cuda(
    const at::Tensor& q, const at::Tensor& kc, const at::Tensor& vc, const at::Tensor& ks,
    const at::Tensor& vs, const at::Tensor& table, const at::Tensor& cuq, const at::Tensor& cuk,
    double scale) {
    const at::cuda::CUDAGuard guard(q.device());
    const auto shape = check_inputs("paged_prefill_quantized", q, kc, vc, ks, vs, table, cuq, cuk);
    auto out = at::empty_like(q);
    AT_DISPATCH_SWITCH(q.scalar_type(), "paged_prefill_quantized_cuda", AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES([&] {
        if (kc.scalar_type() == at::kChar) {
            launch<scalar_t, int8_t>(q, kc, vc, ks, vs, table, cuq, cuk, out, shape, static_cast<float>(scale));
        } else {
            launch<scalar_t, __nv_fp8_e4m3>(q, kc, vc, ks, vs, table, cuq, cuk, out, shape,
                                             static_cast<float>(scale));
        }
    }));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

}  // namespace mfa_prefill_quant
