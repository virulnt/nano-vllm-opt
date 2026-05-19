// 原生 CUDA FP8 E4M3FN scale-only paged decode（正确性优先的 Ada v1）。
//
// Grid=(batch,q_head,ceil(head_dim/128))；每线程负责一个输出元素并独立执行 online
// softmax。这样避免了 INT8 v1 的向量化 int32 load 假设，FP8 payload 按原生 E4M3FN
// 解码且绝不物化整页 KV。工作量会随 head_dim 重复 QK 归约，故这是 study backend，
// 不作为生产自动选路；它仍是独立的 CUDA FP8 consumer implementation，而非 Triton
// fallback。页表和 scale 页按同一物理块/slot/head 索引寻址，当前 stream 可 graph capture。

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp8.h>
#include <torch/types.h>

namespace mfa_fp8 {
namespace {
constexpr int kThreads = 128;
static_assert(sizeof(c10::Float8_e4m3fn) == sizeof(__nv_fp8_e4m3), "E4M3FN ABI mismatch");

template <typename scalar_t>
__global__ void decode_fp8_kernel(
    const scalar_t* q, const __nv_fp8_e4m3* kc, const __nv_fp8_e4m3* vc,
    const float* ks, const float* vs, scalar_t* out, const int32_t* table,
    const int32_t* lens, int64_t qbs, int64_t qhs, int64_t kbs, int64_t kts,
    int64_t khs, int64_t vbs, int64_t vts, int64_t vhs, int64_t ksbs, int64_t ksts,
    int64_t kshs, int64_t vsbs, int64_t vsts, int64_t vshs, int64_t obs, int64_t ohs,
    int64_t table_bs, int q_heads, int kv_heads, int head_dim, int block_size, float softmax_scale) {
    const int batch = blockIdx.x, qh = blockIdx.y, d = blockIdx.z * kThreads + threadIdx.x;
    if (d >= head_dim) return;
    const int kvh = qh * kv_heads / q_heads;
    const scalar_t* q_row = q + int64_t(batch) * qbs + int64_t(qh) * qhs;
    const int32_t* bt = table + int64_t(batch) * table_bs;
    float m = -1e38f, l = 0.f, acc = 0.f;
    const int length = lens[batch];
    for (int token = 0; token < length; ++token) {
        const int pos = token % block_size;
        const int64_t block = bt[token / block_size];
        const int64_t k_base = block * kbs + int64_t(pos) * kts + int64_t(kvh) * khs;
        float dot = 0.f;
        for (int j = 0; j < head_dim; ++j) dot += static_cast<float>(q_row[j]) * static_cast<float>(kc[k_base + j]);
        const float k_scale = ks[block * ksbs + int64_t(pos) * ksts + int64_t(kvh) * kshs];
        const float score = dot * k_scale * softmax_scale;
        const float next_m = fmaxf(m, score);
        const float correction = __expf(m - next_m), p = __expf(score - next_m);
        const int64_t v_base = block * vbs + int64_t(pos) * vts + int64_t(kvh) * vhs;
        const float v_scale = vs[block * vsbs + int64_t(pos) * vsts + int64_t(kvh) * vshs];
        acc = acc * correction + p * v_scale * static_cast<float>(vc[v_base + d]);
        l = l * correction + p;
        m = next_m;
    }
    out[int64_t(batch) * obs + int64_t(qh) * ohs + d] = static_cast<scalar_t>(acc / (l > 0.f ? l : 1.f));
}
}  // namespace

/// \brief FP8 scale-only paged decode, correctness-oriented CUDA study kernel.
at::Tensor paged_decode_fp8_cuda(
    const at::Tensor& q, const at::Tensor& kc, const at::Tensor& vc, const at::Tensor& ks,
    const at::Tensor& vs, const at::Tensor& table, const at::Tensor& lens, double scale) {
    const at::cuda::CUDAGuard guard(q.device());
    TORCH_CHECK(q.is_cuda() && kc.is_cuda() && vc.is_cuda() && ks.is_cuda() && vs.is_cuda() && table.is_cuda() && lens.is_cuda(), "FP8 decode requires CUDA tensors");
    TORCH_CHECK(q.scalar_type() == at::kHalf || q.scalar_type() == at::kBFloat16, "q must be fp16/bf16");
    TORCH_CHECK(kc.scalar_type() == c10::ScalarType::Float8_e4m3fn && vc.scalar_type() == kc.scalar_type() && kc.sizes() == vc.sizes() && kc.dim() == 4 && kc.is_contiguous() && vc.is_contiguous(), "K/V must be contiguous E4M3FN [blocks,block,heads,dim]");
    TORCH_CHECK(q.dim() == 3 && q.size(2) == kc.size(3) && q.size(1) % kc.size(2) == 0, "invalid q/KV head shape");
    TORCH_CHECK(ks.scalar_type() == at::kFloat && vs.scalar_type() == at::kFloat && ks.sizes() == kc.sizes().slice(0,3) && vs.sizes() == kc.sizes().slice(0,3), "scales must be float32 payload.shape[:-1]");
    TORCH_CHECK(table.scalar_type() == at::kInt && table.dim() == 2 && table.size(0) == q.size(0) && lens.scalar_type() == at::kInt && lens.numel() == q.size(0), "invalid block table/context lengths");
    auto out = at::empty_like(q);
    const dim3 grid(q.size(0), q.size(1), (q.size(2) + kThreads - 1) / kThreads);
    const auto stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_SWITCH(q.scalar_type(), "paged_decode_fp8_cuda", AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES([&] {
        decode_fp8_kernel<scalar_t><<<grid, kThreads, 0, stream>>>(
            q.data_ptr<scalar_t>(), reinterpret_cast<const __nv_fp8_e4m3*>(kc.data_ptr<c10::Float8_e4m3fn>()), reinterpret_cast<const __nv_fp8_e4m3*>(vc.data_ptr<c10::Float8_e4m3fn>()),
            ks.data_ptr<float>(), vs.data_ptr<float>(), out.data_ptr<scalar_t>(), table.data_ptr<int32_t>(), lens.data_ptr<int32_t>(),
            q.stride(0), q.stride(1), kc.stride(0), kc.stride(1), kc.stride(2), vc.stride(0), vc.stride(1), vc.stride(2),
            ks.stride(0), ks.stride(1), ks.stride(2), vs.stride(0), vs.stride(1), vs.stride(2), out.stride(0), out.stride(1), table.stride(0),
            q.size(1), kc.size(2), q.size(2), kc.size(1), static_cast<float>(scale));
    }));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
}  // namespace mfa_fp8
