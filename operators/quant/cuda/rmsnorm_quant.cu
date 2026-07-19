// 融合 RMSNorm(+residual) 与 per-token 对称 INT8 量化。
// kernel 本体模板化在 producer_kernels.cuh（QuantPolicy=Int8Policy），与 FP8 版本
// （producer_fp8.cu）共用同一份线程映射、shared memory 布局与向量化路径；本文件只负责
// INT8 host 入口的校验、分配与 dispatch。
// 非 CUDA FP16/BF16、非法布局或超出动态 shared-memory 限制时显式报错。
//
// \param weight_offset 在 FP32 里加到每个 weight 上（Qwen3.5 的 1-centered RMSNorm 传
//     1.0），默认 0，与模板化前的通用 RMSNorm 逐位相同——见 producer_kernels.cuh 的
//     rmsnorm_quant_kernel 注释。

#include "producer_kernels.cuh"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>

namespace nano_fused_quant {

namespace {

constexpr int kThreads = 256;

}  // namespace

std::vector<at::Tensor> rmsnorm_quantized_cuda(const at::Tensor &x, const at::Tensor &weight, double eps,
                                               const std::optional<at::Tensor> &residual, double weight_offset) {
    const at::cuda::CUDAGuard guard(x.device());
    TORCH_CHECK(x.is_cuda(), "x must be on CUDA");
    TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16,
                "operators.quant.cuda only supports fp16/bf16, got ", x.scalar_type());
    TORCH_CHECK(x.dim() >= 2, "x must have at least 2 dims");
    TORCH_CHECK(x.stride(-1) == 1, "x must have a contiguous last dimension");

    const int k = static_cast<int>(x.size(-1));
    TORCH_CHECK(weight.sizes() == at::IntArrayRef({k}), "weight must have shape [K]");
    TORCH_CHECK(weight.scalar_type() == x.scalar_type(), "weight dtype must match x");
    TORCH_CHECK(weight.is_contiguous(), "weight must be contiguous");

    const auto x_2d = x.reshape({-1, k});
    const int64_t m = x_2d.size(0);

    at::Tensor residual_2d;
    const bool has_residual = residual.has_value();
    if (has_residual) {
        const auto &res = residual.value();
        TORCH_CHECK(res.sizes() == x.sizes(), "residual must have the same shape as x");
        TORCH_CHECK(res.scalar_type() == x.scalar_type(), "residual dtype must match x");
        TORCH_CHECK(res.stride(-1) == 1, "residual must have a contiguous last dimension");
        residual_2d = res.reshape({-1, k});
    }

    auto q = at::empty({m, k}, x.options().dtype(at::kChar));
    auto scale = at::empty({m}, x.options().dtype(at::kFloat));
    at::Tensor residual_out_2d;
    if (has_residual) {
        residual_out_2d = at::empty({m, k}, x.options());
    }

    if (m > 0) {
        // shared memory：一行 FP32 + 归约 scratch。
        const size_t smem = static_cast<size_t>(k) * sizeof(float) + kMaxWarps * sizeof(float);
        check_producer_smem(smem, x.device().index(), "rmsnorm", k);

        auto stream = at::cuda::getCurrentCUDAStream();
        AT_DISPATCH_SWITCH(
            x.scalar_type(), "rmsnorm_quantized_cuda", AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES([&] {
                const scalar_t *x_ptr = x_2d.data_ptr<scalar_t>();
                const scalar_t *w_ptr = weight.data_ptr<scalar_t>();
                const scalar_t *res_ptr = has_residual ? residual_2d.data_ptr<scalar_t>() : nullptr;
                scalar_t *res_out_ptr = has_residual ? residual_out_2d.data_ptr<scalar_t>() : nullptr;
                int8_t *q_ptr = q.data_ptr<int8_t>();
                const int64_t stride_x = x_2d.stride(0);
                const int64_t stride_res = has_residual ? residual_2d.stride(0) : 0;
                const int64_t stride_res_out = has_residual ? residual_out_2d.stride(0) : 0;
                const int64_t stride_q = q.stride(0);
                // 行首地址由 base + row*stride 决定，所以 stride 也要满足对齐。weight 整行
                // 共用，只需基址对齐。residual 那组仅在启用时参与判断——关掉时这两个指针
                // 是 nullptr，kernel 里也不会解引用。
                const bool vectorized = (k % kVec == 0) && (stride_x % kVec == 0) && (stride_q % kVec == 0) &&
                                        is_aligned(x_ptr, 16) && is_aligned(w_ptr, 16) && is_aligned(q_ptr, 8) &&
                                        (!has_residual || ((stride_res % kVec == 0) && (stride_res_out % kVec == 0) &&
                                                           is_aligned(res_ptr, 16) && is_aligned(res_out_ptr, 16)));
                if (vectorized) {
                    auto kernel = rmsnorm_quant_kernel<scalar_t, true, Int8Policy>;
                    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                        static_cast<int>(smem)));
                    kernel<<<static_cast<int>(m), kThreads, smem, stream>>>(
                        x_ptr, w_ptr, res_ptr, res_out_ptr, q_ptr, scale.data_ptr<float>(), k, static_cast<float>(eps),
                        static_cast<float>(weight_offset), stride_x, stride_res, stride_res_out, stride_q,
                        has_residual);
                } else {
                    auto kernel = rmsnorm_quant_kernel<scalar_t, false, Int8Policy>;
                    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                        static_cast<int>(smem)));
                    kernel<<<static_cast<int>(m), kThreads, smem, stream>>>(
                        x_ptr, w_ptr, res_ptr, res_out_ptr, q_ptr, scale.data_ptr<float>(), k, static_cast<float>(eps),
                        static_cast<float>(weight_offset), stride_x, stride_res, stride_res_out, stride_q,
                        has_residual);
                }
            }));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    std::vector<int64_t> q_shape(x.sizes().begin(), x.sizes().end());
    std::vector<int64_t> scale_shape(x.sizes().begin(), x.sizes().end() - 1);

    std::vector<at::Tensor> out;
    out.push_back(q.reshape(q_shape));
    out.push_back(scale.reshape(scale_shape));
    if (has_residual) {
        out.push_back(residual_out_2d.reshape(q_shape));
    }
    return out;
}

}  // namespace nano_fused_quant
