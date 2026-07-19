// Qwen3.5 Full Attention：sigmoid gate + per-token FP8 量化。
//
//   attention output + gate
//            |
//       sigmoid gate
//            |
//       FP8 quant
//            |
//      (A8, scale)
//            |
//         o_proj
//
// 只融合 attention readout 到 o_proj 的 producer，不改 attention core。kernel 本体模板化在
// producer_kernels.cuh（QuantPolicy=Fp8Policy），与 INT8 版本（attention_gate_quant_int8.cu）
// 共用同一份线程映射与 shared memory 布局；本文件只负责 FP8 host 入口的校验、分配与 dispatch。

#include "producer_kernels.cuh"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>

#include <limits>

namespace nano_fused_quant {
namespace {

constexpr int kGateThreads = 256;

}  // namespace

/// \brief 融合 attention output * sigmoid(gate) 与 token-wide FP8 E4M3 量化。
/// \param x [M,H,D] FP16/BF16 CUDA readout，末维 stride=1，其余 stride 可独立指定。
/// \param gate 与 x 同 shape/dtype/device，末维 stride=1，允许 Q/G split view。
/// \return {q, scale}: 连续 [M,H,D] float8_e4m3fn 与 [M] FP32，不修改输入。
///
/// 当前 CUDA stream 上异步执行；JIT 预热后可 capture，无 host 数据同步。
/// H/D 必须为正，空 M 不 launch；shape、dtype、同卡或 shared-memory 容量不符时显式报错。
/// NaN 不参与 absmax 但保留 payload，Inf 输出饱和，零行 scale=1，与既有 FP8 producer 一致。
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
    const size_t smem = ((width * x.element_size() + 3) & ~size_t(3)) + kMaxWarps * sizeof(float);
    int max_smem = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, x.device().index()));
    TORCH_CHECK(smem <= static_cast<size_t>(max_smem), "attention gate quant needs ", smem,
                " bytes of shared memory but device allows ", max_smem);

    auto q = at::empty(x.sizes(), x.options().dtype(at::kFloat8_e4m3fn));  // [M,H,D]
    auto scale = at::empty({m}, x.options().dtype(at::kFloat));            // [M]
    if (m > 0) {
        const auto stream = at::cuda::getCurrentCUDAStream();
        AT_DISPATCH_SWITCH(
            x.scalar_type(), "attention_gate_quantized_fp8_cuda", AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES([&] {
                auto kernel = attention_gate_quant_kernel<scalar_t, Fp8Policy>;
                C10_CUDA_CHECK(
                    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
                kernel<<<static_cast<int>(m), kGateThreads, smem, stream>>>(
                    x.data_ptr<scalar_t>(), gate.data_ptr<scalar_t>(),
                    reinterpret_cast<__nv_fp8_e4m3 *>(q.data_ptr<c10::Float8_e4m3fn>()), scale.data_ptr<float>(), width,
                    static_cast<int>(d), x.stride(0), x.stride(1), gate.stride(0), gate.stride(1));
            }));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {q, scale};
}

}  // namespace nano_fused_quant
