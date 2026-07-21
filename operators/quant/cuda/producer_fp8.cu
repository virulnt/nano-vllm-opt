// FP8 producer-fused activation quant 的公开 CUDA 入口。
// 线程映射和数值 policy 分别位于 producer_kernels.cuh 与公共 Activation QuantPolicy；本文件
// 只固定 E4M3 payload ABI，公共 host validation/allocation/launch 由 producer_dispatch.cuh 复用。

#include "producer_dispatch.cuh"

namespace nano_fused_quant {

/// \brief RMSNorm(+residual add) 融合 per-token 对称 FP8 E4M3 量化。
/// \param x [..., K] FP16/BF16 CUDA tensor，最后一维必须连续。
/// \param weight [K]，dtype 与 x 相同且连续。
/// \param eps RMSNorm 方差 epsilon。
/// \param residual 可选，与 x 同形；给出时先做 residual add 并额外返回相加结果。
/// \param weight_offset 在 FP32 里加到每个 weight 上（1-centered RMSNorm 传 1.0）。
/// \return {q, scale} 或 {q, scale, residual_out}；q 为 float8_e4m3fn，scale 为 float32、形状 x.shape[:-1]。
std::vector<at::Tensor> rmsnorm_quantized_fp8_cuda(const at::Tensor &x, const at::Tensor &weight, double eps,
                                                   const std::optional<at::Tensor> &residual, double weight_offset) {
    return detail::rmsnorm_quantized_cuda_impl<nano_activation_quant::Fp8Policy>(
        x, weight, eps, residual, weight_offset, at::kFloat8_e4m3fn,
        "operators.quant.cuda fp8 only supports fp16/bf16, got ", "rmsnorm fp8");
}

/// \brief SiLU-and-Mul 融合 per-token 对称 FP8 E4M3 量化。
/// \param x [..., 2K] FP16/BF16 CUDA tensor，前 K 列 gate、后 K 列 up，最后一维连续。
/// \return {q, scale}：q 为 [..., K] float8_e4m3fn，scale 为 float32、形状 x.shape[:-1]。
std::vector<at::Tensor> silu_and_mul_quantized_fp8_cuda(const at::Tensor &x) {
    return detail::silu_and_mul_quantized_cuda_impl<nano_activation_quant::Fp8Policy>(
        x, at::kFloat8_e4m3fn, "operators.quant.cuda fp8 only supports fp16/bf16, got ", "silu_and_mul fp8");
}

/// \brief 融合 attention output * sigmoid(gate) 与 token-wide FP8 E4M3 量化。
/// \param x [M,H,D] FP16/BF16 CUDA readout，末维 stride=1。
/// \param gate 与 x 同 shape/dtype/device，末维 stride=1。
/// \return {q, scale}: 连续 [M,H,D] float8_e4m3fn 与 [M] FP32，不修改输入。
std::vector<at::Tensor> attention_gate_quantized_fp8_cuda(const at::Tensor &x, const at::Tensor &gate) {
    return detail::attention_gate_quantized_cuda_impl<nano_activation_quant::Fp8Policy>(x, gate, at::kFloat8_e4m3fn);
}

}  // namespace nano_fused_quant
