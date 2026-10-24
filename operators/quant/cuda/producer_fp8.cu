// FP8 融合激活量化入口；线程映射与模型 dtype 舍入见 producer_kernels.cuh。

#include "producer_kernels.cuh"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>

#include <limits>
#include <optional>
#include <vector>

namespace nano_fused_quant {

namespace {

using nano_activation_quant::Fp8Policy;

constexpr int kProducerThreads = 256;
// absmax 不受归约顺序影响，SiLU*Mul / attention gate 可按 M 调线程数。
// RMSNorm 平方和的舍入依赖顺序，固定用 kProducerThreads。
inline int max_reduce_producer_threads(int64_t m) { return m <= 512 ? 1024 : kProducerThreads; }

static_assert(sizeof(c10::Float8_e4m3fn) == sizeof(__nv_fp8_e4m3),
              "torch 与 CUDA 的 E4M3 标量宽度必须一致，否则 reinterpret_cast 会错位");

void check_quant_input(const at::Tensor &x) {
    TORCH_CHECK(x.is_cuda(), "x must be on CUDA");
    TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16,
                "operators.quant.cuda fp8 only supports fp16/bf16, got ", x.scalar_type());
    TORCH_CHECK(x.dim() >= 2, "x must have at least 2 dims");
    TORCH_CHECK(x.stride(-1) == 1, "x must have a contiguous last dimension");
}

}  // namespace

/// \brief RMSNorm(+residual add) 融合 per-token 对称 FP8 E4M3 量化。
/// \param x [..., K] FP16/BF16 CUDA tensor，最后一维必须连续。
/// \param weight [K]，dtype 与 x 相同且连续。
/// \param eps RMSNorm 方差 epsilon。
/// \param residual 可选，与 x 同形；给出时先做 residual add 并额外返回相加结果。
/// \param weight_offset 在 FP32 里加到每个 weight 上（1-centered RMSNorm 传 1.0）。
/// \return {q, scale} 或 {q, scale, residual_out}；q 为 float8_e4m3fn，scale 为 float32、形状 x.shape[:-1]。
std::vector<at::Tensor> rmsnorm_quantized_fp8_cuda(const at::Tensor &x, const at::Tensor &weight, double eps,
                                                 const std::optional<at::Tensor> &residual, double weight_offset) {
    const at::cuda::CUDAGuard guard(x.device());
    check_quant_input(x);

    const int k = static_cast<int>(x.size(-1));
    TORCH_CHECK(weight.device() == x.device(), "weight must be on the same device as x");
    TORCH_CHECK(weight.sizes() == at::IntArrayRef({k}), "weight must have shape [K]");
    TORCH_CHECK(weight.scalar_type() == x.scalar_type(), "weight dtype must match x");
    TORCH_CHECK(weight.is_contiguous(), "weight must be contiguous");

    const auto x_2d = x.reshape({-1, k});
    const int64_t m = x_2d.size(0);
    at::Tensor residual_2d;
    const bool has_residual = residual.has_value();
    if (has_residual) {
        const auto &res = residual.value();
        TORCH_CHECK(res.device() == x.device(), "residual must be on the same device as x");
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
        const auto stream = at::cuda::getCurrentCUDAStream();
        AT_DISPATCH_SWITCH(x.scalar_type(), "rmsnorm_quantized_cuda_impl", AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES([&] {
                               const scalar_t *x_ptr = x_2d.data_ptr<scalar_t>();
                               const scalar_t *w_ptr = weight.data_ptr<scalar_t>();
                               const scalar_t *res_ptr = has_residual ? residual_2d.data_ptr<scalar_t>() : nullptr;
                               scalar_t *res_out_ptr = has_residual ? residual_out_2d.data_ptr<scalar_t>() : nullptr;
                               auto *q_ptr = reinterpret_cast<Fp8Policy::payload_t *>(q.data_ptr());
                               const int64_t stride_x = x_2d.stride(0);
                               const int64_t stride_res = has_residual ? residual_2d.stride(0) : 0;
                               const int64_t stride_res_out = has_residual ? residual_out_2d.stride(0) : 0;
                               const int64_t stride_q = q.stride(0);
                               // 行首是 base + row * stride；vector path 因而保持原有的 base/stride 双重对齐门槛。
                               const bool vectorized =
                                   (k % kVec == 0) && (stride_x % kVec == 0) && (stride_q % kVec == 0) &&
                                   is_aligned(x_ptr, 16) && is_aligned(w_ptr, 16) && is_aligned(q_ptr, 8) &&
                                   (!has_residual || ((stride_res % kVec == 0) && (stride_res_out % kVec == 0) &&
                                                      is_aligned(res_ptr, 16) && is_aligned(res_out_ptr, 16)));
                               auto kernel = vectorized ? rmsnorm_quant_kernel<scalar_t, true, Fp8Policy>
                                                        : rmsnorm_quant_kernel<scalar_t, false, Fp8Policy>;
                               C10_CUDA_CHECK(cudaFuncSetAttribute(
                                   kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
                               kernel<<<static_cast<int>(m), kProducerThreads, smem, stream>>>(
                                   x_ptr, w_ptr, res_ptr, res_out_ptr, q_ptr, scale.data_ptr<float>(), k,
                                   static_cast<float>(eps), static_cast<float>(weight_offset), stride_x, stride_res,
                                   stride_res_out, stride_q, has_residual);
                           }));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    std::vector<int64_t> q_shape(x.sizes().begin(), x.sizes().end());
    std::vector<int64_t> scale_shape(x.sizes().begin(), x.sizes().end() - 1);
    std::vector<at::Tensor> out{q.reshape(q_shape), scale.reshape(scale_shape)};
    if (has_residual) {
        out.push_back(residual_out_2d.reshape(q_shape));
    }
    return out;
}

/// \brief SiLU-and-Mul 融合 per-token 对称 FP8 E4M3 量化。
/// \param x [..., 2K] FP16/BF16 CUDA tensor，前 K 列 gate、后 K 列 up，最后一维连续。
/// \return {q, scale}：q 为 [..., K] float8_e4m3fn，scale 为 float32、形状 x.shape[:-1]。
std::vector<at::Tensor> silu_and_mul_quantized_fp8_cuda(const at::Tensor &x) {
    const at::cuda::CUDAGuard guard(x.device());
    check_quant_input(x);
    TORCH_CHECK(x.size(-1) % 2 == 0, "SiluAndMul input last dim must be even");

    const int k = static_cast<int>(x.size(-1) / 2);
    const auto x_2d = x.reshape({-1, 2 * static_cast<int64_t>(k)});
    const int64_t m = x_2d.size(0);
    auto q = at::empty({m, k}, x.options().dtype(at::kFloat8_e4m3fn));
    auto scale = at::empty({m}, x.options().dtype(at::kFloat));

    if (m > 0) {
        const size_t smem = ((static_cast<size_t>(k) * x.element_size() + 3) & ~size_t(3)) +
                            kMaxWarps * sizeof(float);
        check_producer_smem(smem, x.device().index(), "silu_and_mul fp8", k);
        const auto stream = at::cuda::getCurrentCUDAStream();
        AT_DISPATCH_SWITCH(x.scalar_type(), "silu_and_mul_quantized_cuda_impl", AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES([&] {
                               const scalar_t *x_ptr = x_2d.data_ptr<scalar_t>();
                               auto *q_ptr = reinterpret_cast<Fp8Policy::payload_t *>(q.data_ptr());
                               const int64_t stride_x = x_2d.stride(0);
                               const int64_t stride_q = q.stride(0);
                               // k % kVec 也保证 row + k 的 up 段起点遵守原有 16-byte 对齐前提。
                               const bool vectorized = (k % kVec == 0) && (stride_x % kVec == 0) &&
                                                       (stride_q % kVec == 0) && is_aligned(x_ptr, 16) &&
                                                       is_aligned(q_ptr, 8);
                               auto kernel = vectorized ? silu_mul_quant_kernel<scalar_t, true, Fp8Policy>
                                                        : silu_mul_quant_kernel<scalar_t, false, Fp8Policy>;
                               C10_CUDA_CHECK(cudaFuncSetAttribute(
                                   kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
                               kernel<<<static_cast<int>(m), max_reduce_producer_threads(m), smem, stream>>>(
                                   x_ptr, q_ptr, scale.data_ptr<float>(), k, stride_x, stride_q);
                           }));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    std::vector<int64_t> q_shape(x.sizes().begin(), x.sizes().end() - 1);
    std::vector<int64_t> scale_shape = q_shape;
    q_shape.push_back(k);
    return {q.reshape(q_shape), scale.reshape(scale_shape)};
}

/// \brief 融合 attention output * sigmoid(gate) 与 token-wide FP8 E4M3 量化。
/// \param x [M,H,D] FP16/BF16 CUDA readout，末维 stride=1。
/// \param gate 与 x 同 shape/dtype/device，末维 stride=1。
/// \return {q, scale}: 连续 [M,H,D] float8_e4m3fn 与 [M] FP32，不修改输入。
std::vector<at::Tensor> attention_gate_quantized_fp8_cuda(const at::Tensor &x, const at::Tensor &gate) {
    TORCH_CHECK(x.is_cuda() && gate.is_cuda(), "x and gate must be on CUDA");
    TORCH_CHECK(x.device() == gate.device(), "x and gate must be on the same CUDA device");
    TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16,
                "attention gate quant only supports fp16/bf16");
    TORCH_CHECK(gate.scalar_type() == x.scalar_type(), "gate dtype must match x");
    TORCH_CHECK(x.dim() == 3, "x must have shape [M,H,D]");
    TORCH_CHECK(x.sizes() == gate.sizes(), "x and gate must have identical shapes");
    TORCH_CHECK(x.stride(2) == 1 && gate.stride(2) == 1, "x and gate must have a contiguous last dimension");
    const int64_t m = x.size(0), h = x.size(1), d = x.size(2);
    TORCH_CHECK(h > 0 && d > 0, "H and D must be positive");
    TORCH_CHECK(h <= std::numeric_limits<int>::max() / d, "H*D exceeds kernel index range");
    TORCH_CHECK(m <= std::numeric_limits<int>::max(), "M exceeds CUDA grid range");
    const at::cuda::CUDAGuard guard(x.device());
    const int width = static_cast<int>(h * d);
    const size_t smem = ((static_cast<size_t>(width) * x.element_size() + 3) & ~size_t(3)) +
                        kMaxWarps * sizeof(float);
    check_producer_smem(smem, x.device().index(), "attention gate quant", width);

    auto q = at::empty(x.sizes(), x.options().dtype(at::kFloat8_e4m3fn));
    auto scale = at::empty({m}, x.options().dtype(at::kFloat));
    if (m > 0) {
        const auto stream = at::cuda::getCurrentCUDAStream();
        AT_DISPATCH_SWITCH(
            x.scalar_type(), "attention_gate_quantized_cuda_impl", AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES([&] {
                auto kernel = attention_gate_quant_kernel<scalar_t, Fp8Policy>;
                C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                    static_cast<int>(smem)));
                kernel<<<static_cast<int>(m), max_reduce_producer_threads(m), smem, stream>>>(
                    x.data_ptr<scalar_t>(), gate.data_ptr<scalar_t>(),
                    reinterpret_cast<Fp8Policy::payload_t *>(q.data_ptr()), scale.data_ptr<float>(), width,
                    static_cast<int>(d), x.stride(0), x.stride(1), gate.stride(0), gate.stride(1));
            }));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {q, scale};
}

}  // namespace nano_fused_quant
