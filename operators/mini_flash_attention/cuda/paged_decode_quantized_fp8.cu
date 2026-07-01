// Native CUDA FP8 E4M3FN scale-only paged decode (correctness-first Ada v1).
//
// This file deliberately does not reuse the FP16/BF16 CuTe decode pipeline: FP8
// payloads need per-token-per-KV-head FP32 scales, whereas that pipeline copies
// `Element` payloads directly to shared memory. The implementation consumes the
// paged payload and scale pages in place; it never materializes dense K/V.
//
// Single kernel grid=(batch, q_head, ceil(head_dim/128)). Each thread owns one
// output element and independently evaluates online softmax. That repeats QK
// reductions for each output lane, so it is a correctness-first implementation,
// not a performance claim. The split-K phase uses the same mapping and emits
// [batch, splits, q_heads, head_dim] partial outputs plus FP32 LSE; the existing
// paged_decode_quantized_merge kernel performs the second phase. All launches use
// the caller's current stream and contain no host synchronization, so extension
// calls are CUDA-graph capturable after the extension is built.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp8.h>
#include <torch/types.h>

#include <tuple>

namespace mfa_fp8 {
namespace {

constexpr int kThreads = 128;
constexpr float kEmptyLse = -1e38f;
static_assert(sizeof(c10::Float8_e4m3fn) == sizeof(__nv_fp8_e4m3), "E4M3FN ABI mismatch");

struct DecodeShape {
    int batch;
    int q_heads;
    int kv_heads;
    int head_dim;
    int block_size;
};

DecodeShape check_decode_inputs(
    const char* op_name,
    const at::Tensor& q,
    const at::Tensor& kc,
    const at::Tensor& vc,
    const at::Tensor& ks,
    const at::Tensor& vs,
    const at::Tensor& table,
    const at::Tensor& lens) {
    TORCH_CHECK(
        q.is_cuda() && kc.is_cuda() && vc.is_cuda() && ks.is_cuda() && vs.is_cuda() &&
            table.is_cuda() && lens.is_cuda(),
        op_name, " requires CUDA tensors");
    TORCH_CHECK(
        q.device() == kc.device() && q.device() == vc.device() && q.device() == ks.device() &&
            q.device() == vs.device() && q.device() == table.device() && q.device() == lens.device(),
        op_name, " requires tensors on one CUDA device");
    TORCH_CHECK(
        q.scalar_type() == at::kHalf || q.scalar_type() == at::kBFloat16,
        op_name, ": q must be fp16/bf16");
    TORCH_CHECK(q.dim() == 3 && q.stride(-1) == 1, op_name, ": q must be contiguous [batch,q_heads,head_dim]");
    TORCH_CHECK(
        kc.scalar_type() == c10::ScalarType::Float8_e4m3fn && vc.scalar_type() == kc.scalar_type() &&
            kc.sizes() == vc.sizes() && kc.dim() == 4 && kc.is_contiguous() && vc.is_contiguous(),
        op_name, ": K/V must be contiguous E4M3FN [blocks,block,kv_heads,head_dim]");
    TORCH_CHECK(
        q.size(2) == kc.size(3) && q.size(1) % kc.size(2) == 0,
        op_name, ": q/KV head shape is invalid");
    TORCH_CHECK(
        ks.scalar_type() == at::kFloat && vs.scalar_type() == at::kFloat &&
            ks.sizes() == kc.sizes().slice(0, 3) && vs.sizes() == kc.sizes().slice(0, 3) &&
            ks.is_contiguous() && vs.is_contiguous(),
        op_name, ": scales must be contiguous float32 payload.shape[:-1]");
    TORCH_CHECK(
        table.scalar_type() == at::kInt && table.dim() == 2 && table.size(0) == q.size(0) &&
            table.stride(1) == 1,
        op_name, ": block_table must be row-contiguous int32 [batch,max_blocks]");
    TORCH_CHECK(
        lens.scalar_type() == at::kInt && lens.dim() == 1 && lens.numel() == q.size(0),
        op_name, ": context_lens must be int32 [batch]");
    return {
        static_cast<int>(q.size(0)), static_cast<int>(q.size(1)), static_cast<int>(kc.size(2)),
        static_cast<int>(q.size(2)), static_cast<int>(kc.size(1)),
    };
}

template <typename scalar_t>
__global__ void decode_fp8_kernel(
    const scalar_t* __restrict__ q,                   // (batch, q_heads, head_dim)
    const __nv_fp8_e4m3* __restrict__ kc,             // (blocks, block, kv_heads, head_dim)
    const __nv_fp8_e4m3* __restrict__ vc,             // same as kc
    const float* __restrict__ ks,                      // payload.shape[:-1]
    const float* __restrict__ vs,                      // same as ks
    scalar_t* __restrict__ out,                        // (batch, q_heads, head_dim)
    const int32_t* __restrict__ table,                 // (batch, max_blocks)
    const int32_t* __restrict__ lens,                  // (batch,)
    int64_t qbs, int64_t qhs, int64_t kbs, int64_t kts, int64_t khs,
    int64_t vbs, int64_t vts, int64_t vhs, int64_t ksbs, int64_t ksts, int64_t kshs,
    int64_t vsbs, int64_t vsts, int64_t vshs, int64_t obs, int64_t ohs,
    int64_t table_bs, int q_heads, int kv_heads, int head_dim, int block_size,
    float softmax_scale) {
    const int batch = blockIdx.x;
    const int qh = blockIdx.y;
    const int d = blockIdx.z * kThreads + threadIdx.x;
    if (d >= head_dim) return;

    const int kvh = qh * kv_heads / q_heads;
    const scalar_t* q_row = q + int64_t(batch) * qbs + int64_t(qh) * qhs;
    const int32_t* bt = table + int64_t(batch) * table_bs;
    float m = kEmptyLse;
    float l = 0.f;
    float acc = 0.f;
    const int length = lens[batch];
    for (int token = 0; token < length; ++token) {
        const int pos = token % block_size;
        const int64_t physical_block = bt[token / block_size];
        const int64_t k_base = physical_block * kbs + int64_t(pos) * kts + int64_t(kvh) * khs;
        float dot = 0.f;
        for (int j = 0; j < head_dim; ++j) {
            dot += static_cast<float>(q_row[j]) * static_cast<float>(kc[k_base + j]);
        }
        const float k_scale = ks[physical_block * ksbs + int64_t(pos) * ksts + int64_t(kvh) * kshs];
        const float score = dot * k_scale * softmax_scale;
        const float next_m = fmaxf(m, score);
        const float correction = __expf(m - next_m);
        const float p = __expf(score - next_m);
        const int64_t v_base = physical_block * vbs + int64_t(pos) * vts + int64_t(kvh) * vhs;
        const float v_scale = vs[physical_block * vsbs + int64_t(pos) * vsts + int64_t(kvh) * vshs];
        acc = acc * correction + p * v_scale * static_cast<float>(vc[v_base + d]);
        l = l * correction + p;
        m = next_m;
    }
    out[int64_t(batch) * obs + int64_t(qh) * ohs + d] = static_cast<scalar_t>(acc / (l > 0.f ? l : 1.f));
}

// Each CTA handles one (batch, q_head, split, output-dimension tile). Every
// output lane independently carries the split's online-softmax state; thread 0
// writes its identical LSE. Empty splits retain the finite kEmptyLse sentinel
// and write zero, matching the INT8/Triton merge contract.
template <typename scalar_t>
__global__ void decode_fp8_splitk_kernel(
    const scalar_t* __restrict__ q, const __nv_fp8_e4m3* __restrict__ kc,
    const __nv_fp8_e4m3* __restrict__ vc, const float* __restrict__ ks,
    const float* __restrict__ vs, scalar_t* __restrict__ partial_out,
    float* __restrict__ partial_lse, const int32_t* __restrict__ table,
    const int32_t* __restrict__ lens, int64_t qbs, int64_t qhs, int64_t kbs,
    int64_t kts, int64_t khs, int64_t vbs, int64_t vts, int64_t vhs, int64_t ksbs,
    int64_t ksts, int64_t kshs, int64_t vsbs, int64_t vsts, int64_t vshs,
    int64_t pobs, int64_t poss, int64_t pohs, int64_t plbs, int64_t plss,
    int64_t table_bs, int q_heads, int kv_heads, int head_dim, int block_size,
    int kv_per_split, int d_tiles, float softmax_scale) {
    const int batch = blockIdx.x;
    const int qh = blockIdx.y;
    const int split = blockIdx.z / d_tiles;
    const int d = (blockIdx.z % d_tiles) * kThreads + threadIdx.x;
    if (d >= head_dim) return;

    const int kvh = qh * kv_heads / q_heads;
    const scalar_t* q_row = q + int64_t(batch) * qbs + int64_t(qh) * qhs;
    const int32_t* bt = table + int64_t(batch) * table_bs;
    const int split_start = split * kv_per_split;
    const int split_end = min(split_start + kv_per_split, lens[batch]);
    float m = kEmptyLse;
    float l = 0.f;
    float acc = 0.f;
    for (int token = split_start; token < split_end; ++token) {
        const int pos = token % block_size;
        const int64_t physical_block = bt[token / block_size];
        const int64_t k_base = physical_block * kbs + int64_t(pos) * kts + int64_t(kvh) * khs;
        float dot = 0.f;
        for (int j = 0; j < head_dim; ++j) {
            dot += static_cast<float>(q_row[j]) * static_cast<float>(kc[k_base + j]);
        }
        const float k_scale = ks[physical_block * ksbs + int64_t(pos) * ksts + int64_t(kvh) * kshs];
        const float score = dot * k_scale * softmax_scale;
        const float next_m = fmaxf(m, score);
        const float correction = __expf(m - next_m);
        const float p = __expf(score - next_m);
        const int64_t v_base = physical_block * vbs + int64_t(pos) * vts + int64_t(kvh) * vhs;
        const float v_scale = vs[physical_block * vsbs + int64_t(pos) * vsts + int64_t(kvh) * vshs];
        acc = acc * correction + p * v_scale * static_cast<float>(vc[v_base + d]);
        l = l * correction + p;
        m = next_m;
    }
    partial_out[int64_t(batch) * pobs + int64_t(split) * poss + int64_t(qh) * pohs + d] =
        static_cast<scalar_t>(acc / (l > 0.f ? l : 1.f));
    if (d == 0) {
        partial_lse[int64_t(batch) * plbs + int64_t(split) * plss + qh] =
            l > 0.f ? m + logf(l) : kEmptyLse;
    }
}

template <typename scalar_t>
void launch_decode(
    const at::Tensor& q, const at::Tensor& kc, const at::Tensor& vc, const at::Tensor& ks,
    const at::Tensor& vs, const at::Tensor& table, const at::Tensor& lens, at::Tensor& out,
    const DecodeShape& shape, float scale) {
    const dim3 grid(shape.batch, shape.q_heads, (shape.head_dim + kThreads - 1) / kThreads);
    const auto stream = at::cuda::getCurrentCUDAStream();
    decode_fp8_kernel<scalar_t><<<grid, kThreads, 0, stream>>>(
        q.data_ptr<scalar_t>(), reinterpret_cast<const __nv_fp8_e4m3*>(kc.data_ptr<c10::Float8_e4m3fn>()),
        reinterpret_cast<const __nv_fp8_e4m3*>(vc.data_ptr<c10::Float8_e4m3fn>()), ks.data_ptr<float>(),
        vs.data_ptr<float>(), out.data_ptr<scalar_t>(), table.data_ptr<int32_t>(), lens.data_ptr<int32_t>(),
        q.stride(0), q.stride(1), kc.stride(0), kc.stride(1), kc.stride(2), vc.stride(0), vc.stride(1),
        vc.stride(2), ks.stride(0), ks.stride(1), ks.stride(2), vs.stride(0), vs.stride(1), vs.stride(2),
        out.stride(0), out.stride(1), table.stride(0), shape.q_heads, shape.kv_heads, shape.head_dim,
        shape.block_size, scale);
}

template <typename scalar_t>
void launch_splitk(
    const at::Tensor& q, const at::Tensor& kc, const at::Tensor& vc, const at::Tensor& ks,
    const at::Tensor& vs, const at::Tensor& table, const at::Tensor& lens, at::Tensor& partial_out,
    at::Tensor& partial_lse, const DecodeShape& shape, int kv_per_split, int num_splits, float scale) {
    const int d_tiles = (shape.head_dim + kThreads - 1) / kThreads;
    const dim3 grid(shape.batch, shape.q_heads, num_splits * d_tiles);
    const auto stream = at::cuda::getCurrentCUDAStream();
    decode_fp8_splitk_kernel<scalar_t><<<grid, kThreads, 0, stream>>>(
        q.data_ptr<scalar_t>(), reinterpret_cast<const __nv_fp8_e4m3*>(kc.data_ptr<c10::Float8_e4m3fn>()),
        reinterpret_cast<const __nv_fp8_e4m3*>(vc.data_ptr<c10::Float8_e4m3fn>()), ks.data_ptr<float>(),
        vs.data_ptr<float>(), partial_out.data_ptr<scalar_t>(), partial_lse.data_ptr<float>(),
        table.data_ptr<int32_t>(), lens.data_ptr<int32_t>(), q.stride(0), q.stride(1), kc.stride(0),
        kc.stride(1), kc.stride(2), vc.stride(0), vc.stride(1), vc.stride(2), ks.stride(0), ks.stride(1),
        ks.stride(2), vs.stride(0), vs.stride(1), vs.stride(2), partial_out.stride(0), partial_out.stride(1),
        partial_out.stride(2), partial_lse.stride(0), partial_lse.stride(1), table.stride(0), shape.q_heads,
        shape.kv_heads, shape.head_dim, shape.block_size, kv_per_split, d_tiles, scale);
}

}  // namespace

/// \brief Run correctness-first FP8 E4M3FN paged decode on the current CUDA stream.
/// \param q [batch,q_heads,head_dim] FP16/BF16; K/V are contiguous FP8 paged payloads.
/// \returns [batch,q_heads,head_dim] with q's dtype. Empty context rows return zero.
at::Tensor paged_decode_fp8_cuda(
    const at::Tensor& q, const at::Tensor& kc, const at::Tensor& vc, const at::Tensor& ks,
    const at::Tensor& vs, const at::Tensor& table, const at::Tensor& lens, double scale) {
    const at::cuda::CUDAGuard guard(q.device());
    const auto shape = check_decode_inputs("paged_decode_fp8", q, kc, vc, ks, vs, table, lens);
    auto out = at::empty_like(q);
    AT_DISPATCH_SWITCH(q.scalar_type(), "paged_decode_fp8_cuda", AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES([&] {
        launch_decode<scalar_t>(q, kc, vc, ks, vs, table, lens, out, shape, static_cast<float>(scale));
    }));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

/// \brief Run FP8 split-K phase, returning partial [batch,splits,q_heads,head_dim] and FP32 LSE.
/// \param kv_per_split Positive multiple of the physical block size; prevents a split boundary
///     from bisecting a paged KV block.
/// \param num_splits Number of split intervals. Empty intervals use finite -1e38 LSE and zero output.
std::tuple<at::Tensor, at::Tensor> paged_decode_fp8_splitk_cuda(
    const at::Tensor& q, const at::Tensor& kc, const at::Tensor& vc, const at::Tensor& ks,
    const at::Tensor& vs, const at::Tensor& table, const at::Tensor& lens, int64_t kv_per_split,
    int64_t num_splits, double scale) {
    const at::cuda::CUDAGuard guard(q.device());
    const auto shape = check_decode_inputs("paged_decode_fp8_splitk", q, kc, vc, ks, vs, table, lens);
    TORCH_CHECK(
        kv_per_split > 0 && kv_per_split % shape.block_size == 0,
        "paged_decode_fp8_splitk: kv_per_split must be a positive multiple of block_size=",
        shape.block_size, ", got ", kv_per_split);
    TORCH_CHECK(num_splits >= 1, "paged_decode_fp8_splitk: num_splits must be >= 1, got ", num_splits);
    auto partial_out = at::empty(
        {shape.batch, num_splits, shape.q_heads, shape.head_dim}, q.options());
    auto partial_lse = at::empty(
        {shape.batch, num_splits, shape.q_heads}, q.options().dtype(at::kFloat));
    AT_DISPATCH_SWITCH(q.scalar_type(), "paged_decode_fp8_splitk_cuda", AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES([&] {
        launch_splitk<scalar_t>(q, kc, vc, ks, vs, table, lens, partial_out, partial_lse, shape,
                                static_cast<int>(kv_per_split), static_cast<int>(num_splits),
                                static_cast<float>(scale));
    }));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {partial_out, partial_lse};
}

}  // namespace mfa_fp8
