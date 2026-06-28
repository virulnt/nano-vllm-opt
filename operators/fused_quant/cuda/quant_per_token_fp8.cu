// per-token 动态对称 FP8 E4M3 激活量化（native CUDA）。
//
// 与同目录 quant_per_token.cu（INT8 版）共享全部结构决策：线程映射、两遍访存、
// 向量化条件、同步不变式和非整除边界处理都一致，此处不重复说明，只记差异。
//
// 与 INT8 版的唯一差异是量化网格：整数 [-127,127] 换成 FP8 E4M3 的浮点网格
// [-448,448]，且非有限输入有各自的口径（Inf 饱和、NaN 透传）。这套口径由
// per_token_reduce.cuh 的 quantize_fp8 集中定义，与 Triton backend 逐条对齐。
//
// 输出向量化宽度是 INT8 版的一半：FP8 与 INT8 同为 1 字节，故 8 个元素仍是 8 字节，
// 与 INT8 版的 uint2 写宽度相同。
//
// 数值口径与 oracle：operators/fused_quant/pytorch/per_token.py 的 FP8 参考实现。

#include "per_token_reduce.cuh"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>

#include <cstdint>

namespace nano_quant {

namespace {

constexpr int kMaxThreadsFp8 = 256;
constexpr int kVecFp8 = 8;

static_assert(sizeof(c10::Float8_e4m3fn) == sizeof(__nv_fp8_e4m3),
              "torch 与 CUDA 的 E4M3 标量宽度必须一致，否则 reinterpret_cast 会错位");

// per-token FP8 量化：与 INT8 版同一 block-per-row 映射和两遍访存，
// 差异只在第二遍的量化网格与非有限值口径（见 quantize_fp8）。
template <typename scalar_t, bool kVectorized>
__global__ void per_token_quant_fp8_kernel(const scalar_t* __restrict__ x,
                                           __nv_fp8_e4m3* __restrict__ q,
                                           float* __restrict__ scale, int k, int64_t stride_x,
                                           int64_t stride_q) {
    __shared__ float scratch[kMaxWarps];

    const int64_t row = blockIdx.x;
    const scalar_t* x_row = x + row * stride_x;
    __nv_fp8_e4m3* q_row = q + row * stride_q;

    // 阶段 1: 求整行 absmax。fmaxf 跳过 NaN、传播 Inf，正是 quantize_fp8 的口径前提。
    float absmax = 0.0f;
    if constexpr (kVectorized) {
        const int num_vec = k / kVecFp8;
        const uint4* x_vec = reinterpret_cast<const uint4*>(x_row);
        for (int i = threadIdx.x; i < num_vec; i += blockDim.x) {
            const uint4 packed = x_vec[i];
            const scalar_t* vals = reinterpret_cast<const scalar_t*>(&packed);
#pragma unroll
            for (int j = 0; j < kVecFp8; ++j) {
                absmax = fmaxf(absmax, fabsf(static_cast<float>(vals[j])));
            }
        }
    } else {
        for (int i = threadIdx.x; i < k; i += blockDim.x) {
            absmax = fmaxf(absmax, fabsf(static_cast<float>(x_row[i])));
        }
    }

    // 阶段 2: block 归约得整行 absmax 并落 scale。block_reduce_max 内含 __syncthreads，
    // 要求整个 block 无分支到达；两个循环都是 grid-stride 不提前 return，前提成立。
    const float row_absmax = block_reduce_max(absmax, scratch);
    const float row_scale = fp8_scale(row_absmax);
    if (threadIdx.x == 0) {
        scale[row] = row_scale;
    }

    // 阶段 3: 量化写回。乘倒数而非逐元素除法，与 Triton backend 同口径。
    const float inv_scale = 1.0f / row_scale;
    if constexpr (kVectorized) {
        const int num_vec = k / kVecFp8;
        const uint4* x_vec = reinterpret_cast<const uint4*>(x_row);
        uint2* q_vec = reinterpret_cast<uint2*>(q_row);
        for (int i = threadIdx.x; i < num_vec; i += blockDim.x) {
            const uint4 packed = x_vec[i];
            const scalar_t* vals = reinterpret_cast<const scalar_t*>(&packed);
            __align__(8) __nv_fp8_e4m3 out[kVecFp8];
#pragma unroll
            for (int j = 0; j < kVecFp8; ++j) {
                out[j] = quantize_fp8(static_cast<float>(vals[j]), inv_scale);
            }
            q_vec[i] = *reinterpret_cast<const uint2*>(out);
        }
    } else {
        for (int i = threadIdx.x; i < k; i += blockDim.x) {
            q_row[i] = quantize_fp8(static_cast<float>(x_row[i]), inv_scale);
        }
    }
}

int pick_threads_fp8(int64_t work_per_row) {
    int threads = kWarpSize;
    while (threads < kMaxThreadsFp8 && threads < work_per_row) {
        threads *= 2;
    }
    return threads;
}

bool is_aligned_fp8(const void* ptr, size_t bytes) {
    return (reinterpret_cast<uintptr_t>(ptr) % bytes) == 0;
}

} // namespace

/// \brief per-token 动态对称 FP8 E4M3 量化。
/// \param x [..., K] FP16/BF16 CUDA tensor，最后一维必须连续。
/// \return {q, scale}：q 为 float8_e4m3fn 且与 x 同形，scale 为 float32、
///         形状 x.shape[:-1]。
///
/// 全零行返回 scale=1.0 与全零 payload；+-Inf 输入饱和到 +-448；NaN 输入原样透传，
/// 不污染同行 scale。不做任何 host 同步，可被 CUDA graph 捕获。
std::vector<at::Tensor> fp8_quant_per_token_cuda(const at::Tensor& x) {
    const at::cuda::CUDAGuard guard(x.device());
    TORCH_CHECK(x.is_cuda(), "x must be on CUDA");
    TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16,
                "operators.fused_quant.cuda fp8 only supports fp16/bf16, got ", x.scalar_type());
    TORCH_CHECK(x.dim() >= 1, "x must have at least 1 dim");
    TORCH_CHECK(x.stride(-1) == 1, "x must have a contiguous last dimension");

    const int k = static_cast<int>(x.size(-1));
    const auto x_2d = x.reshape({-1, static_cast<int64_t>(k)});
    const int64_t m = x_2d.size(0);

    auto q = at::empty({m, static_cast<int64_t>(k)},
                       x.options().dtype(at::kFloat8_e4m3fn));
    auto scale = at::empty({m}, x.options().dtype(at::kFloat));

    if (m > 0) {
        auto stream = at::cuda::getCurrentCUDAStream();
        AT_DISPATCH_SWITCH(
            x.scalar_type(), "fp8_quant_per_token_cuda",
            AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES([&] {
                const scalar_t* x_ptr = x_2d.data_ptr<scalar_t>();
                auto* q_ptr = reinterpret_cast<__nv_fp8_e4m3*>(
                    q.data_ptr<c10::Float8_e4m3fn>());
                const int64_t stride_x = x_2d.stride(0);
                const int64_t stride_q = q.stride(0);
                // 行首地址由 base + row*stride 决定，所以 stride 也要满足对齐。
                const bool vectorized = (k % kVecFp8 == 0) && (stride_x % kVecFp8 == 0) &&
                                        (stride_q % kVecFp8 == 0) && is_aligned_fp8(x_ptr, 16) &&
                                        is_aligned_fp8(q_ptr, 8);
                const int threads = pick_threads_fp8(vectorized ? k / kVecFp8 : k);
                if (vectorized) {
                    per_token_quant_fp8_kernel<scalar_t, true>
                        <<<static_cast<int>(m), threads, 0, stream>>>(
                            x_ptr, q_ptr, scale.data_ptr<float>(), k, stride_x, stride_q);
                } else {
                    per_token_quant_fp8_kernel<scalar_t, false>
                        <<<static_cast<int>(m), threads, 0, stream>>>(
                            x_ptr, q_ptr, scale.data_ptr<float>(), k, stride_x, stride_q);
                }
            }));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    std::vector<int64_t> scale_shape(x.sizes().begin(), x.sizes().end() - 1);
    return {q.reshape(x.sizes()), scale.reshape(scale_shape)};
}

} // namespace nano_quant
