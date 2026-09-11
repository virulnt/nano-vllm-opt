#pragma once

// producer-fused activation quant 的 host dispatch 模板。
//
// QuantPolicy 只选择 payload 与量化尾段；本 header 集中 INT8/FP8 完全相同的 validation、
// allocation、alignment predicate、dynamic shared-memory 属性设置和当前 stream launch。各
// kernel 的 execution mapping 仍在 producer_kernels.cuh，不能由 host 抽象改变。

#include "producer_kernels.cuh"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>

#include <limits>
#include <optional>
#include <vector>

namespace nano_fused_quant::detail {

constexpr int kProducerThreads = 256;
// SiLU×Mul 与 attention gate 只做行内 absmax 归约（与归约顺序无关），线程数不影响输出位，
// 可以按 M 取值：一行一个 CTA，小 M 时每线程串行遍历整行是延迟瓶颈，加线程缩短循环；大 M
// 时 1024 线程的 block 降低每 SM 驻留数，attention gate 在 M=2048 反而变慢，保持 256。阈值
// 来自 RTX PRO 6000 上 27B 形状（K=17408、H*D=6144）的线程数扫描。RMSNorm 的平方和归约随
// 线程数改变舍入，固定用 kProducerThreads。
inline int max_reduce_producer_threads(int64_t m) { return m <= 512 ? 1024 : kProducerThreads; }

static_assert(sizeof(c10::Float8_e4m3fn) == sizeof(__nv_fp8_e4m3),
              "torch 与 CUDA 的 E4M3 标量宽度必须一致，否则 reinterpret_cast 会错位");

template <typename QuantPolicy>
std::vector<at::Tensor> rmsnorm_quantized_cuda_impl(const at::Tensor &x, const at::Tensor &weight, double eps,
                                                     const std::optional<at::Tensor> &residual, double weight_offset,
                                                     at::ScalarType payload_dtype, const char *dtype_error,
                                                     const char *smem_name) {
    const at::cuda::CUDAGuard guard(x.device());
    TORCH_CHECK(x.is_cuda(), "x must be on CUDA");
    TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16, dtype_error, x.scalar_type());
    TORCH_CHECK(x.dim() >= 2, "x must have at least 2 dims");
    TORCH_CHECK(x.stride(-1) == 1, "x must have a contiguous last dimension");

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

    auto q = at::empty({m, k}, x.options().dtype(payload_dtype));
    auto scale = at::empty({m}, x.options().dtype(at::kFloat));
    at::Tensor residual_out_2d;
    if (has_residual) {
        residual_out_2d = at::empty({m, k}, x.options());
    }

    if (m > 0) {
        const size_t smem = static_cast<size_t>(k) * sizeof(float) + kMaxWarps * sizeof(float);
        check_producer_smem(smem, x.device().index(), smem_name, k);
        const auto stream = at::cuda::getCurrentCUDAStream();
        AT_DISPATCH_SWITCH(x.scalar_type(), "rmsnorm_quantized_cuda_impl", AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES([&] {
                               const scalar_t *x_ptr = x_2d.data_ptr<scalar_t>();
                               const scalar_t *w_ptr = weight.data_ptr<scalar_t>();
                               const scalar_t *res_ptr = has_residual ? residual_2d.data_ptr<scalar_t>() : nullptr;
                               scalar_t *res_out_ptr = has_residual ? residual_out_2d.data_ptr<scalar_t>() : nullptr;
                               auto *q_ptr = reinterpret_cast<typename QuantPolicy::payload_t *>(q.data_ptr());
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
                               if (vectorized) {
                                   auto kernel = rmsnorm_quant_kernel<scalar_t, true, QuantPolicy>;
                                   C10_CUDA_CHECK(cudaFuncSetAttribute(
                                       kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
                                   kernel<<<static_cast<int>(m), kProducerThreads, smem, stream>>>(
                                       x_ptr, w_ptr, res_ptr, res_out_ptr, q_ptr, scale.data_ptr<float>(), k,
                                       static_cast<float>(eps), static_cast<float>(weight_offset), stride_x, stride_res,
                                       stride_res_out, stride_q, has_residual);
                               } else {
                                   auto kernel = rmsnorm_quant_kernel<scalar_t, false, QuantPolicy>;
                                   C10_CUDA_CHECK(cudaFuncSetAttribute(
                                       kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
                                   kernel<<<static_cast<int>(m), kProducerThreads, smem, stream>>>(
                                       x_ptr, w_ptr, res_ptr, res_out_ptr, q_ptr, scale.data_ptr<float>(), k,
                                       static_cast<float>(eps), static_cast<float>(weight_offset), stride_x, stride_res,
                                       stride_res_out, stride_q, has_residual);
                               }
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

template <typename QuantPolicy>
std::vector<at::Tensor> silu_and_mul_quantized_cuda_impl(const at::Tensor &x, at::ScalarType payload_dtype,
                                                          const char *dtype_error, const char *smem_name) {
    const at::cuda::CUDAGuard guard(x.device());
    TORCH_CHECK(x.is_cuda(), "x must be on CUDA");
    TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16, dtype_error, x.scalar_type());
    TORCH_CHECK(x.dim() >= 2, "x must have at least 2 dims");
    TORCH_CHECK(x.stride(-1) == 1, "x must have a contiguous last dimension");
    TORCH_CHECK(x.size(-1) % 2 == 0, "SiluAndMul input last dim must be even");

    const int k = static_cast<int>(x.size(-1) / 2);
    const auto x_2d = x.reshape({-1, 2 * static_cast<int64_t>(k)});
    const int64_t m = x_2d.size(0);
    auto q = at::empty({m, k}, x.options().dtype(payload_dtype));
    auto scale = at::empty({m}, x.options().dtype(at::kFloat));

    if (m > 0) {
        const size_t smem = ((static_cast<size_t>(k) * x.element_size() + 3) & ~size_t(3)) +
                            kMaxWarps * sizeof(float);
        check_producer_smem(smem, x.device().index(), smem_name, k);
        const auto stream = at::cuda::getCurrentCUDAStream();
        AT_DISPATCH_SWITCH(x.scalar_type(), "silu_and_mul_quantized_cuda_impl", AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES([&] {
                               const scalar_t *x_ptr = x_2d.data_ptr<scalar_t>();
                               auto *q_ptr = reinterpret_cast<typename QuantPolicy::payload_t *>(q.data_ptr());
                               const int64_t stride_x = x_2d.stride(0);
                               const int64_t stride_q = q.stride(0);
                               // k % kVec 也保证 row + k 的 up 段起点遵守原有 16-byte 对齐前提。
                               const bool vectorized = (k % kVec == 0) && (stride_x % kVec == 0) &&
                                                       (stride_q % kVec == 0) && is_aligned(x_ptr, 16) &&
                                                       is_aligned(q_ptr, 8);
                               if (vectorized) {
                                   auto kernel = silu_mul_quant_kernel<scalar_t, true, QuantPolicy>;
                                   C10_CUDA_CHECK(cudaFuncSetAttribute(
                                       kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
                                   kernel<<<static_cast<int>(m), max_reduce_producer_threads(m), smem, stream>>>(
                                       x_ptr, q_ptr, scale.data_ptr<float>(), k, stride_x, stride_q);
                               } else {
                                   auto kernel = silu_mul_quant_kernel<scalar_t, false, QuantPolicy>;
                                   C10_CUDA_CHECK(cudaFuncSetAttribute(
                                       kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
                                   kernel<<<static_cast<int>(m), max_reduce_producer_threads(m), smem, stream>>>(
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

template <typename QuantPolicy>
std::vector<at::Tensor> attention_gate_quantized_cuda_impl(const at::Tensor &x, const at::Tensor &gate,
                                                            at::ScalarType payload_dtype) {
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

    auto q = at::empty(x.sizes(), x.options().dtype(payload_dtype));
    auto scale = at::empty({m}, x.options().dtype(at::kFloat));
    if (m > 0) {
        const auto stream = at::cuda::getCurrentCUDAStream();
        AT_DISPATCH_SWITCH(
            x.scalar_type(), "attention_gate_quantized_cuda_impl", AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES([&] {
                auto kernel = attention_gate_quant_kernel<scalar_t, QuantPolicy>;
                C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                    static_cast<int>(smem)));
                kernel<<<static_cast<int>(m), max_reduce_producer_threads(m), smem, stream>>>(
                    x.data_ptr<scalar_t>(), gate.data_ptr<scalar_t>(),
                    reinterpret_cast<typename QuantPolicy::payload_t *>(q.data_ptr()), scale.data_ptr<float>(), width,
                    static_cast<int>(d), x.stride(0), x.stride(1), gate.stride(0), gate.stride(1));
            }));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {q, scale};
}

}  // namespace nano_fused_quant::detail
