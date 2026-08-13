// per-token 动态对称 INT8 激活量化（native CUDA）。
//
// 线程映射：一个 block 处理一行（一个 token），block 内线程 grid-stride 扫整行 K。
//   grid = M（展平后的 token 数），blockDim 由 host 侧按 K 选，恒为 32 的倍数。
//
// 布局假设：x 是 [M, K] FP16/BF16，K 维连续（stride(-1)==1），行间 stride 由 stride_x
//   给出；q 是 [M, K] int8，同样 K 维连续；scale 是 [M] float32。三者都在 CUDA 上。
//
// 访存策略：两遍读 x，不缓存 y。
//   第一遍求整行 absmax，第二遍量化写回。K 最大到 9728（Qwen3-4B 的 down_proj 输入），
//   把整行缓存进 shared memory 要 19KB 且没有收益——这里不像 fused_quant 那样有
//   producer 计算要复用，x 本来就在 HBM 里，第二遍读基本命中 L2。
//   对齐允许时走 16 字节向量化路径（一次 8 个 16-bit 元素），否则退回标量循环；
//   这不是 fallback 而是同语义的两条访存路径，数值结果逐位相同。
//
// 同步不变式：block_reduce_max 内的 __syncthreads 要求整个 block 无分支到达；
//   本 kernel 的两个循环都用 grid-stride 且不提前 return，尾部元素靠中性初值 0 处理，
//   所以这个前提成立。
//
// 非整除边界：K 不是 blockDim 整数倍由 grid-stride 循环自然处理；K 不是 8 的倍数或
//   指针未对齐时整行走标量路径，不做「向量主体 + 标量尾巴」的混合切分——那样会让
//   两条路径的求和顺序不同，absmax 是 max 归约虽不受影响，但混合切分的收益也接近零。
//
// 数值口径：见 per_token_reduce.cuh 顶部；oracle 是 operators/fused_quant/pytorch/per_token.py。

#include "per_token_reduce.cuh"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>

#include <cstdint>

namespace nano_quant {

namespace {

constexpr int kMaxThreads = 256;
// 16 字节向量化访问对应的 16-bit 元素个数。
constexpr int kVec = 8;

template <typename scalar_t, bool kVectorized>
__global__ void per_token_quant_kernel(const scalar_t *__restrict__ x, int8_t *__restrict__ q,
                                       float *__restrict__ scale, int k, int64_t stride_x, int64_t stride_q) {
    __shared__ float scratch[kMaxWarps];

    const int64_t row = blockIdx.x;
    const scalar_t *x_row = x + row * stride_x;
    int8_t *q_row = q + row * stride_q;

    // Pass 1：求整行 absmax。累加器是 FP32，BF16 输入下不会丢精度。
    float absmax = 0.0f;
    if constexpr (kVectorized) {
        const int num_vec = k / kVec;
        const uint4 *x_vec = reinterpret_cast<const uint4 *>(x_row);
        for (int i = threadIdx.x; i < num_vec; i += blockDim.x) {
            const uint4 packed = x_vec[i];
            const scalar_t *vals = reinterpret_cast<const scalar_t *>(&packed);
#pragma unroll
            for (int j = 0; j < kVec; ++j) {
                absmax = fmaxf(absmax, fabsf(static_cast<float>(vals[j])));
            }
        }
    } else {
        for (int i = threadIdx.x; i < k; i += blockDim.x) {
            absmax = fmaxf(absmax, fabsf(static_cast<float>(x_row[i])));
        }
    }

    const float row_absmax = block_reduce_max(absmax, scratch);
    const float row_scale = symmetric_scale(row_absmax);
    if (threadIdx.x == 0) {
        scale[row] = row_scale;
    }

    // Pass 2：乘倒数而不是逐元素除法，与 Triton backend 同口径。
    const float inv_scale = 1.0f / row_scale;
    if constexpr (kVectorized) {
        const int num_vec = k / kVec;
        const uint4 *x_vec = reinterpret_cast<const uint4 *>(x_row);
        uint2 *q_vec = reinterpret_cast<uint2 *>(q_row);
        for (int i = threadIdx.x; i < num_vec; i += blockDim.x) {
            const uint4 packed = x_vec[i];
            const scalar_t *vals = reinterpret_cast<const scalar_t *>(&packed);
            __align__(8) int8_t out[kVec];
#pragma unroll
            for (int j = 0; j < kVec; ++j) {
                out[j] = quantize_symmetric(static_cast<float>(vals[j]), inv_scale);
            }
            q_vec[i] = *reinterpret_cast<const uint2 *>(out);
        }
    } else {
        for (int i = threadIdx.x; i < k; i += blockDim.x) {
            q_row[i] = quantize_symmetric(static_cast<float>(x_row[i]), inv_scale);
        }
    }
}

// 一行的工作量小于 256 时缩小 blockDim，避免大半个 block 空转在归约上。
int pick_threads(int64_t work_per_row) {
    int threads = kWarpSize;
    while (threads < kMaxThreads && threads < work_per_row) {
        threads *= 2;
    }
    return threads;
}

bool is_aligned(const void *ptr, size_t bytes) {
    return (reinterpret_cast<uintptr_t>(ptr) % bytes) == 0;
}

}  // namespace

/// \brief per-token 动态对称 INT8 量化。
/// \param x [..., K] FP16/BF16 CUDA tensor，最后一维必须连续。
/// \return {q, scale}：q 为 int8 且与 x 同形，scale 为 float32、形状 x.shape[:-1]。
///
/// 全零行返回 scale=1.0 与全零 payload。不做任何 host 同步，可被 CUDA graph 捕获。
std::vector<at::Tensor> quant_per_token_cuda(const at::Tensor &x) {
    const at::cuda::CUDAGuard guard(x.device());
    TORCH_CHECK(x.is_cuda(), "x must be on CUDA");
    TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16,
                "operators.fused_quant.cuda only supports fp16/bf16, got ", x.scalar_type());
    TORCH_CHECK(x.dim() >= 1, "x must have at least 1 dim");
    TORCH_CHECK(x.stride(-1) == 1, "x must have a contiguous last dimension");

    const int k = static_cast<int>(x.size(-1));
    const auto x_2d = x.reshape({-1, static_cast<int64_t>(k)});
    const int64_t m = x_2d.size(0);

    auto q = at::empty({m, static_cast<int64_t>(k)}, x.options().dtype(at::kChar));
    auto scale = at::empty({m}, x.options().dtype(at::kFloat));

    if (m > 0) {
        auto stream = at::cuda::getCurrentCUDAStream();
        AT_DISPATCH_SWITCH(x.scalar_type(), "quant_per_token_cuda", AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES([&] {
                               const scalar_t *x_ptr = x_2d.data_ptr<scalar_t>();
                               int8_t *q_ptr = q.data_ptr<int8_t>();
                               const int64_t stride_x = x_2d.stride(0);
                               const int64_t stride_q = q.stride(0);
                               // 行首地址由 base + row*stride 决定，所以 stride 也要满足对齐。
                               const bool vectorized = (k % kVec == 0) && (stride_x % kVec == 0) &&
                                                       (stride_q % kVec == 0) && is_aligned(x_ptr, 16) &&
                                                       is_aligned(q_ptr, 8);
                               const int threads = pick_threads(vectorized ? k / kVec : k);
                               if (vectorized) {
                                   per_token_quant_kernel<scalar_t, true><<<static_cast<int>(m), threads, 0, stream>>>(
                                       x_ptr, q_ptr, scale.data_ptr<float>(), k, stride_x, stride_q);
                               } else {
                                   per_token_quant_kernel<scalar_t, false><<<static_cast<int>(m), threads, 0, stream>>>(
                                       x_ptr, q_ptr, scale.data_ptr<float>(), k, stride_x, stride_q);
                               }
                           }));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    std::vector<int64_t> scale_shape(x.sizes().begin(), x.sizes().end() - 1);
    return {q.reshape(x.sizes()), scale.reshape(scale_shape)};
}

}  // namespace nano_quant

// operators.fused_quant.cuda 的 PyTorch extension 绑定。
//
// 三个 kernel 都返回 vector<at::Tensor>，Python wrapper 再拆成元组——pybind 对
// std::vector<at::Tensor> 的转换是现成的，比在 C++ 侧拼 tuple 少一层模板。

#include <torch/extension.h>
#include <vector>

namespace nano_fused_quant {

std::vector<at::Tensor> rmsnorm_quantized_cuda(const at::Tensor &x, const at::Tensor &weight, double eps,
                                               const std::optional<at::Tensor> &residual);

std::vector<at::Tensor> silu_and_mul_quantized_cuda(const at::Tensor &x);

std::vector<at::Tensor> rmsnorm_quantized_fp8_cuda(const at::Tensor &x, const at::Tensor &weight, double eps,
                                                   const std::optional<at::Tensor> &residual);

std::vector<at::Tensor> silu_and_mul_quantized_fp8_cuda(const at::Tensor &x);

}  // namespace nano_fused_quant

namespace nano_quant {

std::vector<at::Tensor> quant_per_token_cuda(const at::Tensor &x);
std::vector<at::Tensor> fp8_quant_per_token_cuda(const at::Tensor &x);

}  // namespace nano_quant

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "nano-vllm-opt operators.fused_quant CUDA backend";
    m.def("quant_per_token", &nano_quant::quant_per_token_cuda, py::arg("x"));
    m.def("fp8_quant_per_token", &nano_quant::fp8_quant_per_token_cuda, py::arg("x"));
    m.def("rmsnorm_quantized", &nano_fused_quant::rmsnorm_quantized_cuda, py::arg("x"), py::arg("weight"),
          py::arg("eps"), py::arg("residual") = std::nullopt);
    m.def("silu_and_mul_quantized", &nano_fused_quant::silu_and_mul_quantized_cuda, py::arg("x"));
    m.def("rmsnorm_quantized_fp8", &nano_fused_quant::rmsnorm_quantized_fp8_cuda, py::arg("x"), py::arg("weight"),
          py::arg("eps"), py::arg("residual") = std::nullopt);
    m.def("silu_and_mul_quantized_fp8", &nano_fused_quant::silu_and_mul_quantized_fp8_cuda, py::arg("x"));
}
