// Qwen3.5 Full Attention 的 sigmoid gate + per-token FP8 动态量化。
// 仅融合 attention readout 与 o_proj 之间的 producer，不改 attention core。
// 输入为 [M,H,D] FP16/BF16，保留 Q/G split 的 head stride；不物化连续 gate 或 FP gated 输出。
// 复用 reduce.cuh 的量化协议，拒绝非连续末维与超出 shared-memory 容量的 token。

#include "reduce.cuh"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>

#include <limits>

namespace nano_fused_quant {
namespace {

constexpr int kGateThreads = 256;

// Attention gate producer: 一个 CTA 负责一个 token 的所有 heads，共用一个 FP32 scale。
// 线程线性遍历 [H,D]，以独立 token/head stride 读取 x 与 gate，非对齐尾部以循环边界屏蔽。
// sigmoid 与乘法各舍回 model dtype，等价于现有 eager 模型，而非无限精度融合公式。
// 最终 gated 值只留在 shared memory，归约后直接生成可展平交给 GEMM 的 A8。
template <typename scalar_t>
__global__ void attention_gate_quant_fp8_kernel(
    const scalar_t *__restrict__ x, const scalar_t *__restrict__ gate,
    __nv_fp8_e4m3 *__restrict__ q, float *__restrict__ scale,
    int width, int d, int64_t xt, int64_t xh, int64_t gt, int64_t gh) {
    extern __shared__ __align__(16) unsigned char storage[];
    scalar_t *row = reinterpret_cast<scalar_t *>(storage);  // [H*D], model dtype
    float *scratch = reinterpret_cast<float *>(storage + ((width * sizeof(scalar_t) + 3) & ~size_t(3)));
    const int64_t token = blockIdx.x;

    // 阶段 1: FP32 sigmoid -> model dtype -> multiply -> model dtype，按 token 累积 absmax。
    float amax = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        const int head = i / d;
        const int column = i % d;
        const float g = static_cast<float>(gate[token * gt + head * gh + column]);
        const scalar_t sigmoid = static_cast<scalar_t>(1.0f / (1.0f + expf(-g)));
        const scalar_t y = static_cast<scalar_t>(
            static_cast<float>(x[token * xt + head * xh + column]) * static_cast<float>(sigmoid));
        row[i] = y;
        amax = fmaxf(amax, fabsf(static_cast<float>(y)));
    }

    // 阶段 2: block_reduce 内的 barrier 发布 row 与各 warp 的 absmax，量化不能越过此依赖。
    const float s = fp8_scale(block_reduce(amax, 0.0f, scratch, MaxOp{}));
    if (threadIdx.x == 0) {
        scale[token] = s;
    }
    const float inv_scale = 1.0f / s;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        const float y = static_cast<float>(row[i]);
        // 极小 BF16 scale 的 reciprocal 可为 Inf；直接除法避免把零量化成饱和值。
        if (isinf(inv_scale) && isfinite(y)) {
            q[token * width + i] = __nv_fp8_e4m3(fminf(kFp8Max, fmaxf(-kFp8Max, __fdiv_rn(y, s))));
        } else {
            q[token * width + i] = quantize_fp8(y, inv_scale);
        }
    }
}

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
    auto scale = at::empty({m}, x.options().dtype(at::kFloat));          // [M]
    if (m > 0) {
        const auto stream = at::cuda::getCurrentCUDAStream();
        AT_DISPATCH_SWITCH(x.scalar_type(), "attention_gate_quantized_fp8_cuda",
            AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES([&] {
                auto kernel = attention_gate_quant_fp8_kernel<scalar_t>;
                C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                    static_cast<int>(smem)));
                kernel<<<static_cast<int>(m), kGateThreads, smem, stream>>>(
                    x.data_ptr<scalar_t>(), gate.data_ptr<scalar_t>(),
                    reinterpret_cast<__nv_fp8_e4m3 *>(q.data_ptr<c10::Float8_e4m3fn>()),
                    scale.data_ptr<float>(), width, static_cast<int>(d),
                    x.stride(0), x.stride(1), gate.stride(0), gate.stride(1));
            }));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {q, scale};
}

}  // namespace nano_fused_quant
