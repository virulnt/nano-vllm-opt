// RMSNorm(+residual) + per-token FP8 E4M3。
// 返回 {q, scale}，有 residual 时额外返回 residual_out。
// kernel 本体模板化在 producer_kernels.cuh（QuantPolicy=Fp8Policy），与 INT8 版本
// （rmsnorm_quant.cu / silu_mul_quant.cu）共用同一份线程映射、shared memory 布局与
// 向量化路径；本文件只负责 FP8 host 入口的校验、分配与 dispatch。

#include "producer_kernels.cuh"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>

namespace nano_fused_quant {

namespace {

constexpr int kThreadsFp8 = 256;

static_assert(sizeof(c10::Float8_e4m3fn) == sizeof(__nv_fp8_e4m3),
              "torch 与 CUDA 的 E4M3 标量宽度必须一致，否则 reinterpret_cast 会错位");

}  // namespace

/// \brief RMSNorm(+residual add) 融合 per-token 对称 FP8 E4M3 量化。
/// \param x [..., K] FP16/BF16 CUDA tensor，最后一维必须连续。
/// \param weight [K]，dtype 与 x 相同且连续。
/// \param eps RMSNorm 方差 epsilon。
/// \param residual 可选，与 x 同形；给出时先做 residual add 并额外返回相加结果。
/// \param weight_offset 在 FP32 里加到每个 weight 上（1-centered RMSNorm 传 1.0），默认 0。
/// \return {q, scale} 或 {q, scale, residual_out}；q 为 float8_e4m3fn 且与 x 同形，
///         scale 为 float32、形状 x.shape[:-1]。
///
/// 走调用方的当前 CUDA stream，无 host 同步，可被 CUDA graph 捕获。K 过大导致
/// shared memory 需求超过设备上限时显式报错，不静默换成重读全局的实现。
std::vector<at::Tensor> rmsnorm_quantized_fp8_cuda(const at::Tensor &x, const at::Tensor &weight, double eps,
                                                   const std::optional<at::Tensor> &residual, double weight_offset) {
    const at::cuda::CUDAGuard guard(x.device());
    TORCH_CHECK(x.is_cuda(), "x must be on CUDA");
    TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16,
                "operators.quant.cuda fp8 only supports fp16/bf16, got ", x.scalar_type());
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

    auto q = at::empty({m, k}, x.options().dtype(at::kFloat8_e4m3fn));
    auto scale = at::empty({m}, x.options().dtype(at::kFloat));
    at::Tensor residual_out_2d;
    if (has_residual) {
        residual_out_2d = at::empty({m, k}, x.options());
    }

    if (m > 0) {
        const size_t smem = static_cast<size_t>(k) * sizeof(float) + kMaxWarps * sizeof(float);
        check_producer_smem(smem, x.device().index(), "rmsnorm fp8", k);

        auto stream = at::cuda::getCurrentCUDAStream();
        AT_DISPATCH_SWITCH(
            x.scalar_type(), "rmsnorm_quantized_fp8_cuda", AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES([&] {
                const scalar_t *x_ptr = x_2d.data_ptr<scalar_t>();
                const scalar_t *w_ptr = weight.data_ptr<scalar_t>();
                const scalar_t *res_ptr = has_residual ? residual_2d.data_ptr<scalar_t>() : nullptr;
                scalar_t *res_out_ptr = has_residual ? residual_out_2d.data_ptr<scalar_t>() : nullptr;
                auto *q_ptr = reinterpret_cast<__nv_fp8_e4m3 *>(q.data_ptr<c10::Float8_e4m3fn>());
                const int64_t stride_x = x_2d.stride(0);
                const int64_t stride_res = has_residual ? residual_2d.stride(0) : 0;
                const int64_t stride_res_out = has_residual ? residual_out_2d.stride(0) : 0;
                const int64_t stride_q = q.stride(0);
                const bool vectorized = (k % kVec == 0) && (stride_x % kVec == 0) && (stride_q % kVec == 0) &&
                                        is_aligned(x_ptr, 16) && is_aligned(w_ptr, 16) && is_aligned(q_ptr, 8) &&
                                        (!has_residual || ((stride_res % kVec == 0) && (stride_res_out % kVec == 0) &&
                                                           is_aligned(res_ptr, 16) && is_aligned(res_out_ptr, 16)));
                if (vectorized) {
                    auto kernel = rmsnorm_quant_kernel<scalar_t, true, Fp8Policy>;
                    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                        static_cast<int>(smem)));
                    kernel<<<static_cast<int>(m), kThreadsFp8, smem, stream>>>(
                        x_ptr, w_ptr, res_ptr, res_out_ptr, q_ptr, scale.data_ptr<float>(), k, static_cast<float>(eps),
                        static_cast<float>(weight_offset), stride_x, stride_res, stride_res_out, stride_q,
                        has_residual);
                } else {
                    auto kernel = rmsnorm_quant_kernel<scalar_t, false, Fp8Policy>;
                    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                        static_cast<int>(smem)));
                    kernel<<<static_cast<int>(m), kThreadsFp8, smem, stream>>>(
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

/// \brief SiLU-and-Mul 融合 per-token 对称 FP8 E4M3 量化。
/// \param x [..., 2K] FP16/BF16 CUDA tensor，前 K 列 gate、后 K 列 up，最后一维连续。
/// \return {q, scale}：q 为 [..., K] float8_e4m3fn，scale 为 float32、形状 x.shape[:-1]。
///
/// 走调用方的当前 CUDA stream，无 host 同步，可被 CUDA graph 捕获。
std::vector<at::Tensor> silu_and_mul_quantized_fp8_cuda(const at::Tensor &x) {
    const at::cuda::CUDAGuard guard(x.device());
    TORCH_CHECK(x.is_cuda(), "x must be on CUDA");
    TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16,
                "operators.quant.cuda fp8 only supports fp16/bf16, got ", x.scalar_type());
    TORCH_CHECK(x.dim() >= 2, "x must have at least 2 dims");
    TORCH_CHECK(x.stride(-1) == 1, "x must have a contiguous last dimension");
    TORCH_CHECK(x.size(-1) % 2 == 0, "SiluAndMul input last dim must be even");

    const int k = static_cast<int>(x.size(-1) / 2);
    const auto x_2d = x.reshape({-1, 2 * static_cast<int64_t>(k)});
    const int64_t m = x_2d.size(0);

    auto q = at::empty({m, k}, x.options().dtype(at::kFloat8_e4m3fn));
    auto scale = at::empty({m}, x.options().dtype(at::kFloat));

    if (m > 0) {
        const size_t smem = ((static_cast<size_t>(k) * x.element_size() + 3) & ~size_t(3)) + kMaxWarps * sizeof(float);
        check_producer_smem(smem, x.device().index(), "silu_and_mul fp8", k);

        auto stream = at::cuda::getCurrentCUDAStream();
        AT_DISPATCH_SWITCH(
            x.scalar_type(), "silu_and_mul_quantized_fp8_cuda", AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES([&] {
                const scalar_t *x_ptr = x_2d.data_ptr<scalar_t>();
                auto *q_ptr = reinterpret_cast<__nv_fp8_e4m3 *>(q.data_ptr<c10::Float8_e4m3fn>());
                const int64_t stride_x = x_2d.stride(0);
                const int64_t stride_q = q.stride(0);
                // k % kVec == 0 同时保证了行内 up 段起点 `row + k` 的 16 字节对齐。
                const bool vectorized = (k % kVec == 0) && (stride_x % kVec == 0) && (stride_q % kVec == 0) &&
                                        is_aligned(x_ptr, 16) && is_aligned(q_ptr, 8);
                if (vectorized) {
                    auto kernel = silu_mul_quant_kernel<scalar_t, true, Fp8Policy>;
                    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                        static_cast<int>(smem)));
                    kernel<<<static_cast<int>(m), kThreadsFp8, smem, stream>>>(x_ptr, q_ptr, scale.data_ptr<float>(), k,
                                                                               stride_x, stride_q);
                } else {
                    auto kernel = silu_mul_quant_kernel<scalar_t, false, Fp8Policy>;
                    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                        static_cast<int>(smem)));
                    kernel<<<static_cast<int>(m), kThreadsFp8, smem, stream>>>(x_ptr, q_ptr, scale.data_ptr<float>(), k,
                                                                               stride_x, stride_q);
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
