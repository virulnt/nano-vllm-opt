// 融合 SiLU-and-Mul 与 per-token 对称 INT8 量化。
// kernel 本体模板化在 producer_kernels.cuh（QuantPolicy=Int8Policy），与 FP8 版本
// （producer_fp8.cu）共用同一份线程映射与 shared memory 布局；本文件只负责 INT8 host
// 入口的校验、分配与 dispatch。
// 非 CUDA FP16/BF16、非连续偶数末维或超出动态 shared-memory 限制时显式报错。

#include "producer_kernels.cuh"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>

namespace nano_fused_quant {

namespace {

constexpr int kThreads = 256;

}  // namespace

std::vector<at::Tensor> silu_and_mul_quantized_cuda(const at::Tensor &x) {
    const at::cuda::CUDAGuard guard(x.device());
    TORCH_CHECK(x.is_cuda(), "x must be on CUDA");
    TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16,
                "operators.quant.cuda only supports fp16/bf16, got ", x.scalar_type());
    TORCH_CHECK(x.dim() >= 2, "x must have at least 2 dims");
    TORCH_CHECK(x.stride(-1) == 1, "x must have a contiguous last dimension");
    TORCH_CHECK(x.size(-1) % 2 == 0, "SiluAndMul input last dim must be even");

    const int k = static_cast<int>(x.size(-1) / 2);
    const auto x_2d = x.reshape({-1, 2 * static_cast<int64_t>(k)});
    const int64_t m = x_2d.size(0);

    auto q = at::empty({m, k}, x.options().dtype(at::kChar));
    auto scale = at::empty({m}, x.options().dtype(at::kFloat));

    if (m > 0) {
        const size_t smem = ((static_cast<size_t>(k) * x.element_size() + 3) & ~size_t(3)) + kMaxWarps * sizeof(float);
        check_producer_smem(smem, x.device().index(), "silu_and_mul", k);

        auto stream = at::cuda::getCurrentCUDAStream();
        AT_DISPATCH_SWITCH(x.scalar_type(), "silu_and_mul_quantized_cuda", AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES([&] {
                               const scalar_t *x_ptr = x_2d.data_ptr<scalar_t>();
                               int8_t *q_ptr = q.data_ptr<int8_t>();
                               const int64_t stride_x = x_2d.stride(0);
                               const int64_t stride_q = q.stride(0);
                               // 行首地址由 base + row*stride 决定，所以 stride 也要满足对齐。k % kVec == 0
                               // 同时保证了行内 up 段起点 `row + k` 的 16 字节对齐。
                               const bool vectorized = (k % kVec == 0) && (stride_x % kVec == 0) &&
                                                       (stride_q % kVec == 0) && is_aligned(x_ptr, 16) &&
                                                       is_aligned(q_ptr, 8);
                               if (vectorized) {
                                   auto kernel = silu_mul_quant_kernel<scalar_t, true, Int8Policy>;
                                   C10_CUDA_CHECK(cudaFuncSetAttribute(
                                       kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
                                   kernel<<<static_cast<int>(m), kThreads, smem, stream>>>(
                                       x_ptr, q_ptr, scale.data_ptr<float>(), k, stride_x, stride_q);
                               } else {
                                   auto kernel = silu_mul_quant_kernel<scalar_t, false, Int8Policy>;
                                   C10_CUDA_CHECK(cudaFuncSetAttribute(
                                       kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
                                   kernel<<<static_cast<int>(m), kThreads, smem, stream>>>(
                                       x_ptr, q_ptr, scale.data_ptr<float>(), k, stride_x, stride_q);
                               }
                           }));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    std::vector<int64_t> q_shape(x.sizes().begin(), x.sizes().end() - 1);
    std::vector<int64_t> scale_shape = q_shape;
    q_shape.push_back(k);

    return {q.reshape(q_shape), scale.reshape(scale_shape)};
}

}  // namespace nano_fused_quant
