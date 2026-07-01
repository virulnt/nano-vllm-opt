// 融合 SiLU-and-Mul 与 per-token 对称 INT8 量化。
//
// 输入末维是 2K：前 K 列 gate、后 K 列 up；输出 K 列 INT8 加逐行 scale。
// 一个 block 处理一行。
//
// 为什么 y 能整行放进 shared memory：量化契约本来就要求 y 先舍回模型 dtype 再取 absmax
// （见 pytorch/baseline.py），所以以 scalar_t 缓存 y 是**无损**的，不是为省空间做的近似。
// 这样 gate/up 只从全局读一次，也不需要 spec 里预留的"两遍读输入"退路。
// K=9728（Qwen3-4B 的 intermediate size）时 smem 约 19KB，仍在单 block 限额内。
//
// 数值口径与 Triton backend 对齐：SiLU 用 `gate / (1 + exp(-gate))`，
// 乘 up 后舍回模型 dtype，再算 absmax 与 `rint(y * (1/scale))`。

#include "reduce.cuh"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>

namespace nano_fused_quant {

namespace {

constexpr int kThreads = 256;

template <typename scalar_t>
__global__ void silu_mul_quant_kernel(const scalar_t* __restrict__ x, int8_t* __restrict__ q,
                                      float* __restrict__ scale, int k, int64_t stride_x, int64_t stride_q) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    scalar_t* y_row = reinterpret_cast<scalar_t*>(smem_raw);
    // scratch 放在 y 之后并按 float 对齐；k 为奇数时 y 占的字节数不是 4 的倍数，
    // 这里向上取整到 float 边界，否则 block_reduce 会对未对齐地址做 32 位访问。
    float* scratch = reinterpret_cast<float*>(smem_raw + ((static_cast<size_t>(k) * sizeof(scalar_t) + 3) & ~size_t(3)));

    const int m = blockIdx.x;
    const scalar_t* row = x + static_cast<int64_t>(m) * stride_x;

    float absmax = 0.0f;
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        const float gate = static_cast<float>(row[i]);
        const float up = static_cast<float>(row[k + i]);
        const scalar_t y = static_cast<scalar_t>(gate / (1.0f + expf(-gate)) * up);
        y_row[i] = y;
        absmax = fmaxf(absmax, fabsf(static_cast<float>(y)));
    }
    __syncthreads();

    const float row_absmax = block_reduce(absmax, 0.0f, scratch, MaxOp{});
    const float row_scale = symmetric_scale(row_absmax);
    if (threadIdx.x == 0) {
        scale[m] = row_scale;
    }

    const float inv_scale = 1.0f / row_scale;
    int8_t* q_row = q + static_cast<int64_t>(m) * stride_q;
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        q_row[i] = quantize_symmetric(static_cast<float>(y_row[i]), inv_scale);
    }
}

} // namespace

std::vector<at::Tensor> silu_and_mul_quantized_cuda(const at::Tensor& x) {
    const at::cuda::CUDAGuard guard(x.device());
    TORCH_CHECK(x.is_cuda(), "x must be on CUDA");
    TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16,
                "operators.fused_quant.cuda only supports fp16/bf16, got ", x.scalar_type());
    TORCH_CHECK(x.dim() >= 2, "x must have at least 2 dims");
    TORCH_CHECK(x.stride(-1) == 1, "x must have a contiguous last dimension");
    TORCH_CHECK(x.size(-1) % 2 == 0, "SiluAndMul input last dim must be even");

    const int k = static_cast<int>(x.size(-1) / 2);
    const auto x_2d = x.reshape({-1, 2 * static_cast<int64_t>(k)});
    const int64_t m = x_2d.size(0);

    auto q = at::empty({m, k}, x.options().dtype(at::kChar));
    auto scale = at::empty({m}, x.options().dtype(at::kFloat));

    if (m > 0) {
        const size_t smem =
            ((static_cast<size_t>(k) * x.element_size() + 3) & ~size_t(3)) + kMaxWarps * sizeof(float);
        const int device = x.device().index();
        int max_smem = 0;
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
        TORCH_CHECK(smem <= static_cast<size_t>(max_smem), "operators.fused_quant.cuda silu_and_mul needs ", smem,
                    " bytes of shared memory for K=", k, " but the device allows ", max_smem);

        auto stream = at::cuda::getCurrentCUDAStream();
        AT_DISPATCH_SWITCH(x.scalar_type(), "silu_and_mul_quantized_cuda",
                           AT_DISPATCH_CASE(at::kHalf,
                                            [&] {
                                                auto kernel = silu_mul_quant_kernel<scalar_t>;
                                                C10_CUDA_CHECK(cudaFuncSetAttribute(
                                                    kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                    static_cast<int>(smem)));
                                                kernel<<<static_cast<int>(m), kThreads, smem, stream>>>(
                                                    x_2d.data_ptr<scalar_t>(), q.data_ptr<int8_t>(),
                                                    scale.data_ptr<float>(), k, x_2d.stride(0), q.stride(0));
                                            })
                               AT_DISPATCH_CASE(at::kBFloat16, [&] {
                                   auto kernel = silu_mul_quant_kernel<scalar_t>;
                                   C10_CUDA_CHECK(cudaFuncSetAttribute(
                                       kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
                                   kernel<<<static_cast<int>(m), kThreads, smem, stream>>>(
                                       x_2d.data_ptr<scalar_t>(), q.data_ptr<int8_t>(), scale.data_ptr<float>(), k,
                                       x_2d.stride(0), q.stride(0));
                               }));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    std::vector<int64_t> q_shape(x.sizes().begin(), x.sizes().end() - 1);
    std::vector<int64_t> scale_shape = q_shape;
    q_shape.push_back(k);

    return {q.reshape(q_shape), scale.reshape(scale_shape)};
}

} // namespace nano_fused_quant
