// 原生 CUDA 的 per-token INT8/FP8 activation quantization。
//
// 一个 CTA 映射一行 [..., K]：先按既有 vectorized/scalar mapping 求 FP32 absmax，再用
// QuantPolicy 写第二遍 payload。policy 只控制 scale 与 conversion，block 归约来自公共
// block_reduce.cuh；thread count、对齐和 stride 契约保持 standalone kernel 本地定义。
// 非 CUDA FP16/BF16、非连续末维或低秩输入由入口显式拒绝，不提供 backend fallback。

#include "../../common/cuda/activation_quant_policy.cuh"
#include "../../common/cuda/block_reduce.cuh"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>
#include <torch/types.h>

#include <cstdint>
#include <optional>
#include <vector>

namespace nano_quant {

using nano_reduce::block_reduce;
using nano_reduce::kMaxWarps;
using nano_reduce::kWarpSize;
using nano_reduce::MaxOp;

namespace {

constexpr int kMaxThreads = 256;
constexpr int kVec = 8;  // 16-byte input vector access 的 16-bit 元素数。
// vectorized 路径每线程缓存前 kCachedVec 个 uint4（最多 64 B），第二遍直接复用。K=4096、256 线程
// 时每线程只有 2 个向量，整行都不回读；更宽的行超出部分仍按原遍历回读 global。
constexpr int kCachedVec = 4;

static_assert(sizeof(c10::Float8_e4m3fn) == sizeof(__nv_fp8_e4m3),
              "torch 与 CUDA 的 E4M3 标量宽度必须一致，否则 reinterpret_cast 会错位");

// per-token quant 的 execution skeleton。
// 它替代两份只在 payload conversion 上不同的 kernel；一个 block 处理一行，vectorized
// 变体仍使用 uint4/uint2 的既有布局，并把前 kCachedVec 轮输入留在寄存器里供第二遍复用；
// scalar 变体处理 tail 或未对齐行。所有线程都到达 block reduction，尾部由 grid-stride
// 条件屏蔽，数值 policy 不得改变此映射或同步边界。
template <typename scalar_t, bool Vectorized, typename QuantPolicy>
__global__ void per_token_quant_kernel(const scalar_t *__restrict__ x,
                                       typename QuantPolicy::payload_t *__restrict__ q, float *__restrict__ scale,
                                       int k, int64_t stride_x, int64_t stride_q) {
    __shared__ float scratch[kMaxWarps];

    const int64_t row = blockIdx.x;
    const scalar_t *x_row = x + row * stride_x;
    typename QuantPolicy::payload_t *q_row = q + row * stride_q;

    // 阶段 1: 按原 vectorized/scalar 遍历求整行 absmax；fmaxf 跳过 NaN、传播 Inf。
    // 缓存与回读只改变数据来源，每个元素参与 absmax 与量化的值不变；fmaxf 与顺序无关。
    float absmax = 0.0f;
    [[maybe_unused]] uint4 cached[kCachedVec];
    if constexpr (Vectorized) {
        const int num_vec = k / kVec;
        const uint4 *x_vec = reinterpret_cast<const uint4 *>(x_row);
        auto accumulate = [&](const uint4 &packed) {
            const scalar_t *values = reinterpret_cast<const scalar_t *>(&packed);
#pragma unroll
            for (int j = 0; j < kVec; ++j) {
                absmax = fmaxf(absmax, fabsf(static_cast<float>(values[j])));
            }
        };
        // cached 只用编译期下标访问，便于编译器分配到寄存器；不排除 spill，以 ptxas -v 的
        // local memory 报告为准。
#pragma unroll
        for (int c = 0; c < kCachedVec; ++c) {
            const int i = threadIdx.x + c * blockDim.x;
            if (i < num_vec) {
                cached[c] = x_vec[i];
                accumulate(cached[c]);
            }
        }
        for (int i = threadIdx.x + kCachedVec * blockDim.x; i < num_vec; i += blockDim.x) {
            accumulate(x_vec[i]);
        }
    } else {
        for (int i = threadIdx.x; i < k; i += blockDim.x) {
            absmax = fmaxf(absmax, fabsf(static_cast<float>(x_row[i])));
        }
    }

    // 阶段 2: block reduction 发布唯一的 row scale，第二遍所有线程使用同一结果。
    const float row_absmax = block_reduce(absmax, 0.0f, scratch, MaxOp{});
    const float row_scale = QuantPolicy::scale(row_absmax);
    if (threadIdx.x == 0) {
        scale[row] = row_scale;
    }

    // 阶段 3: second pass 保持乘 reciprocal；subnormal overflow 时 policy 内部退回除法。
    const float inv_scale = 1.0f / row_scale;
    if constexpr (Vectorized) {
        const int num_vec = k / kVec;
        const uint4 *x_vec = reinterpret_cast<const uint4 *>(x_row);
        uint2 *q_vec = reinterpret_cast<uint2 *>(q_row);
        auto store = [&](int i, const uint4 &packed) {
            const scalar_t *values = reinterpret_cast<const scalar_t *>(&packed);
            __align__(8) typename QuantPolicy::payload_t out[kVec];
#pragma unroll
            for (int j = 0; j < kVec; ++j) {
                out[j] = QuantPolicy::quantize(static_cast<float>(values[j]), row_scale, inv_scale);
            }
            q_vec[i] = *reinterpret_cast<const uint2 *>(out);
        };
#pragma unroll
        for (int c = 0; c < kCachedVec; ++c) {
            const int i = threadIdx.x + c * blockDim.x;
            if (i < num_vec) {
                store(i, cached[c]);
            }
        }
        for (int i = threadIdx.x + kCachedVec * blockDim.x; i < num_vec; i += blockDim.x) {
            store(i, x_vec[i]);
        }
    } else {
        for (int i = threadIdx.x; i < k; i += blockDim.x) {
            q_row[i] = QuantPolicy::quantize(static_cast<float>(x_row[i]), row_scale, inv_scale);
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

template <typename QuantPolicy>
std::vector<at::Tensor> per_token_quant_cuda_impl(const at::Tensor &x, at::ScalarType payload_dtype,
                                                   const char *unsupported_dtype_message) {
    const at::cuda::CUDAGuard guard(x.device());
    TORCH_CHECK(x.is_cuda(), "x must be on CUDA");
    TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16, unsupported_dtype_message,
                x.scalar_type());
    TORCH_CHECK(x.dim() >= 1, "x must have at least 1 dim");
    TORCH_CHECK(x.stride(-1) == 1, "x must have a contiguous last dimension");

    const int k = static_cast<int>(x.size(-1));
    const auto x_2d = x.reshape({-1, static_cast<int64_t>(k)});
    const int64_t m = x_2d.size(0);
    auto q = at::empty({m, static_cast<int64_t>(k)}, x.options().dtype(payload_dtype));
    auto scale = at::empty({m}, x.options().dtype(at::kFloat));

    if (m > 0) {
        const auto stream = at::cuda::getCurrentCUDAStream();
        AT_DISPATCH_SWITCH(x.scalar_type(), "per_token_quant_cuda_impl", AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES([&] {
                               const scalar_t *x_ptr = x_2d.data_ptr<scalar_t>();
                               auto *q_ptr = reinterpret_cast<typename QuantPolicy::payload_t *>(q.data_ptr());
                               const int64_t stride_x = x_2d.stride(0);
                               const int64_t stride_q = q.stride(0);
                               // 行首是 base + row * stride，既有 vector path 因而同时要求 base 与 stride 对齐。
                               const bool vectorized = (k % kVec == 0) && (stride_x % kVec == 0) &&
                                                       (stride_q % kVec == 0) && is_aligned(x_ptr, 16) &&
                                                       is_aligned(q_ptr, 8);
                               const int threads = pick_threads(vectorized ? k / kVec : k);
                               if (vectorized) {
                                   per_token_quant_kernel<scalar_t, true, QuantPolicy><<<static_cast<int>(m), threads,
                                                                                          0, stream>>>(
                                       x_ptr, q_ptr, scale.data_ptr<float>(), k, stride_x, stride_q);
                               } else {
                                   per_token_quant_kernel<scalar_t, false, QuantPolicy><<<static_cast<int>(m), threads,
                                                                                           0, stream>>>(
                                       x_ptr, q_ptr, scale.data_ptr<float>(), k, stride_x, stride_q);
                               }
                           }));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    std::vector<int64_t> scale_shape(x.sizes().begin(), x.sizes().end() - 1);
    return {q.reshape(x.sizes()), scale.reshape(scale_shape)};
}

}  // namespace

/// \brief per-token 动态对称 INT8 量化。
/// \param x [..., K] FP16/BF16 CUDA tensor，最后一维必须连续。
/// \return {q, scale}：q 为 int8 且与 x 同形，scale 为 float32、形状 x.shape[:-1]。
///
/// 全零行返回 scale=1.0 与全零 payload。不做任何 host 同步，可被 CUDA graph 捕获。
std::vector<at::Tensor> quant_per_token_cuda(const at::Tensor &x) {
    return per_token_quant_cuda_impl<nano_activation_quant::Int8Policy>(
        x, at::kChar, "operators.quant.cuda only supports fp16/bf16, got ");
}

/// \brief per-token 动态对称 FP8 E4M3 量化。
/// \param x [..., K] FP16/BF16 CUDA tensor，最后一维必须连续。
/// \return {q, scale}：q 为 float8_e4m3fn 且与 x 同形，scale 为 float32、形状 x.shape[:-1]。
///
/// 全零行返回 scale=1.0 与全零 payload；+-Inf 饱和到 +-448；NaN 输入原样透传且不污染同行
/// scale。不做任何 host 同步，可被 CUDA graph 捕获。
std::vector<at::Tensor> fp8_quant_per_token_cuda(const at::Tensor &x) {
    return per_token_quant_cuda_impl<nano_activation_quant::Fp8Policy>(
        x, at::kFloat8_e4m3fn, "operators.quant.cuda fp8 only supports fp16/bf16, got ");
}

}  // namespace nano_quant

// operators.quant.cuda 的 PyTorch extension binding。量化 ABI 保持原名称；pybind 由单一
// translation unit 定义，避免合并 INT8/FP8 skeleton 时出现重复的 module initializer。
namespace nano_fused_quant {

std::vector<at::Tensor> rmsnorm_quantized_cuda(const at::Tensor &x, const at::Tensor &weight, double eps,
                                               const std::optional<at::Tensor> &residual, double weight_offset);
std::vector<at::Tensor> silu_and_mul_quantized_cuda(const at::Tensor &x);
std::vector<at::Tensor> rmsnorm_quantized_fp8_cuda(const at::Tensor &x, const at::Tensor &weight, double eps,
                                                   const std::optional<at::Tensor> &residual, double weight_offset);
std::vector<at::Tensor> silu_and_mul_quantized_fp8_cuda(const at::Tensor &x);
std::vector<at::Tensor> attention_gate_quantized_fp8_cuda(const at::Tensor &x, const at::Tensor &gate);
std::vector<at::Tensor> attention_gate_quantized_cuda(const at::Tensor &x, const at::Tensor &gate);

}  // namespace nano_fused_quant

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "nano-vllm-opt operators.quant CUDA backend";
    m.def("quant_per_token", &nano_quant::quant_per_token_cuda, py::arg("x"));
    m.def("fp8_quant_per_token", &nano_quant::fp8_quant_per_token_cuda, py::arg("x"));
    m.def("attention_gate_quantized_fp8", &nano_fused_quant::attention_gate_quantized_fp8_cuda, py::arg("x"),
          py::arg("gate"));
    m.def("attention_gate_quantized", &nano_fused_quant::attention_gate_quantized_cuda, py::arg("x"), py::arg("gate"));
    m.def("rmsnorm_quantized", &nano_fused_quant::rmsnorm_quantized_cuda, py::arg("x"), py::arg("weight"),
          py::arg("eps"), py::arg("residual") = std::nullopt, py::arg("weight_offset") = 0.0);
    m.def("silu_and_mul_quantized", &nano_fused_quant::silu_and_mul_quantized_cuda, py::arg("x"));
    m.def("rmsnorm_quantized_fp8", &nano_fused_quant::rmsnorm_quantized_fp8_cuda, py::arg("x"), py::arg("weight"),
          py::arg("eps"), py::arg("residual") = std::nullopt, py::arg("weight_offset") = 0.0);
    m.def("silu_and_mul_quantized_fp8", &nano_fused_quant::silu_and_mul_quantized_fp8_cuda, py::arg("x"));
}
