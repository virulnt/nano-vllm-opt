// 独立 per-token 量化和融合 FP8 producer 共用激活量化规则，不改变各自的模型 dtype 舍入。

#include "../../common/cuda/activation_quant_policy.cuh"
#include "../../common/cuda/block_reduce.cuh"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <torch/types.h>

#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

namespace {

using nano_activation_quant::Fp8Policy;

static_assert(sizeof(c10::Float8_e4m3fn) == sizeof(__nv_fp8_e4m3),
              "torch 与 CUDA 的 E4M3 标量宽度必须一致，否则 reinterpret_cast 会错位");

// 向量化路径要求行首地址而非仅张量基址对齐；行首是 base + row * stride，所以 stride
// 也必须是 kVec 的整数倍，调用方需要同时检查两者。
__host__ __device__ __forceinline__ bool is_aligned(const void *ptr, size_t bytes) {
    return (reinterpret_cast<uintptr_t>(ptr) % bytes) == 0;
}

}  // namespace

namespace nano_quant {

using nano_reduce::block_reduce;
using nano_reduce::kMaxWarps;
using nano_reduce::kWarpSize;
using nano_reduce::MaxOp;

namespace {

constexpr int kMaxThreads = 256;
constexpr int kVec = 8;  // 16-byte input vector access 的 16-bit 元素数。
// 每线程缓存前 kCachedVec 个 uint4（最多 64 B），第二遍复用；超出部分回读 global。
constexpr int kCachedVec = 4;

// 一个 CTA = 一行：absmax -> scale -> FP8。
// 对齐路径用 uint4 读、uint2 写并缓存前几轮；标量路径处理尾部/未对齐行。
// 所有线程共同归约，尾元素用循环条件屏蔽，不能提前退出。
template <typename scalar_t, bool Vectorized>
__global__ void per_token_quant_kernel(const scalar_t *__restrict__ x,
                                       Fp8Policy::payload_t *__restrict__ q, float *__restrict__ scale,
                                       int k, int64_t stride_x, int64_t stride_q) {
    __shared__ float scratch[kMaxWarps];

    const int64_t row = blockIdx.x;
    const scalar_t *x_row = x + row * stride_x;
    Fp8Policy::payload_t *q_row = q + row * stride_q;

    // 阶段 1: 求整行 absmax；fmaxf 跳过 NaN、传播 Inf。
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
        // 编译期下标便于寄存器分配；是否 spill 仍以 ptxas 的 local memory 报告为准。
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
    const float row_scale = Fp8Policy::scale(row_absmax);
    if (threadIdx.x == 0) {
        scale[row] = row_scale;
    }

    // 阶段 3: 第二遍乘 reciprocal；倒数溢出（subnormal scale）时 policy 内部改用除法。
    const float inv_scale = 1.0f / row_scale;
    if constexpr (Vectorized) {
        const int num_vec = k / kVec;
        const uint4 *x_vec = reinterpret_cast<const uint4 *>(x_row);
        uint2 *q_vec = reinterpret_cast<uint2 *>(q_row);
        auto store = [&](int i, const uint4 &packed) {
            const scalar_t *values = reinterpret_cast<const scalar_t *>(&packed);
            __align__(8) Fp8Policy::payload_t out[kVec];
#pragma unroll
            for (int j = 0; j < kVec; ++j) {
                out[j] = Fp8Policy::quantize(static_cast<float>(values[j]), row_scale, inv_scale);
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
            q_row[i] = Fp8Policy::quantize(static_cast<float>(x_row[i]), row_scale, inv_scale);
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

}  // namespace

/// \brief per-token 动态对称 FP8 E4M3 量化。
/// \param x [..., K] FP16/BF16 CUDA tensor，最后一维必须连续。
/// \return {q, scale}：q 为 float8_e4m3fn 且与 x 同形，scale 为 float32、形状 x.shape[:-1]。
///
/// 全零行返回 scale=1.0 与全零 payload；+-Inf 饱和到 +-448；NaN 输入原样透传且不污染同行
/// scale。不做任何 host 同步，可被 CUDA graph 捕获。
std::vector<at::Tensor> fp8_quant_per_token_cuda(const at::Tensor &x) {
    const at::cuda::CUDAGuard guard(x.device());
    TORCH_CHECK(x.is_cuda(), "x must be on CUDA");
    TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16,
                "operators.quant.cuda fp8 only supports fp16/bf16, got ", x.scalar_type());
    TORCH_CHECK(x.dim() >= 1, "x must have at least 1 dim");
    TORCH_CHECK(x.stride(-1) == 1, "x must have a contiguous last dimension");

    const int k = static_cast<int>(x.size(-1));
    const auto x_2d = x.reshape({-1, static_cast<int64_t>(k)});
    const int64_t m = x_2d.size(0);
    auto q = at::empty({m, static_cast<int64_t>(k)}, x.options().dtype(at::kFloat8_e4m3fn));
    auto scale = at::empty({m}, x.options().dtype(at::kFloat));

    if (m > 0) {
        const auto stream = at::cuda::getCurrentCUDAStream();
        AT_DISPATCH_SWITCH(x.scalar_type(), "per_token_quant_cuda_impl", AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES([&] {
                               const scalar_t *x_ptr = x_2d.data_ptr<scalar_t>();
                               auto *q_ptr = reinterpret_cast<Fp8Policy::payload_t *>(q.data_ptr());
                               const int64_t stride_x = x_2d.stride(0);
                               const int64_t stride_q = q.stride(0);
                               // 行首是 base + row * stride，vector path 因而同时要求 base 与 stride 对齐。
                               const bool vectorized = (k % kVec == 0) && (stride_x % kVec == 0) &&
                                                       (stride_q % kVec == 0) && is_aligned(x_ptr, 16) &&
                                                       is_aligned(q_ptr, 8);
                               const int threads = pick_threads(vectorized ? k / kVec : k);
                               auto kernel = vectorized ? per_token_quant_kernel<scalar_t, true>
                                                        : per_token_quant_kernel<scalar_t, false>;
                               kernel<<<static_cast<int>(m), threads, 0, stream>>>(
                                   x_ptr, q_ptr, scale.data_ptr<float>(), k, stride_x, stride_q);
                           }));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    std::vector<int64_t> scale_shape(x.sizes().begin(), x.sizes().end() - 1);
    return {q.reshape(x.sizes()), scale.reshape(scale_shape)};
}

}  // namespace nano_quant

namespace nano_fused_quant {
namespace {

// scratch 长度按 kMaxWarps 静态预算。
using nano_reduce::block_reduce;
using nano_reduce::kMaxWarps;
using nano_reduce::MaxOp;
using nano_reduce::SumOp;

// 每次向量访问 16 字节，即 8 个 FP16/BF16；独立量化 kernel 的配置另行维护。
constexpr int kVec = 8;

// 一个 CTA = 一行：x(+residual) -> RMSNorm -> 模型 dtype -> FP8。
// FP32 行经 shared 周转，对齐时向量化；weight_offset=1 表示 Qwen3.5 的 1-centered norm。
template <typename scalar_t, bool kVectorized>
__global__ void rmsnorm_quant_kernel(const scalar_t *__restrict__ x, const scalar_t *__restrict__ weight,
                                     const scalar_t *__restrict__ residual, scalar_t *__restrict__ residual_out,
                                     Fp8Policy::payload_t *__restrict__ q, float *__restrict__ scale,
                                     int k, float eps, float weight_offset, int64_t stride_x, int64_t stride_res,
                                     int64_t stride_res_out, int64_t stride_q, bool has_residual) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    // 前 k 个 float 存这一行 residual-add 之后的 FP32 值；归约的 scratch 紧随其后。
    float *row = reinterpret_cast<float *>(smem_raw);
    float *scratch = row + k;
    // 每组 8 个 FP32 = 两个 float4；组间隔 32 B，smem_raw 保证 16 B 对齐。
    float4 *row_vec = reinterpret_cast<float4 *>(row);

    const int m = blockIdx.x;
    const scalar_t *x_row = x + static_cast<int64_t>(m) * stride_x;

    // 阶段 1: 读入 x(+residual)，同时算 sum(x^2) 并把 residual_out 写回全局。
    float sumsq = 0.0f;
    if constexpr (kVectorized) {
        const int num_vec = k / kVec;
        const uint4 *x_vec = reinterpret_cast<const uint4 *>(x_row);
        // residual 关闭时保持 nullptr，不能对空指针做偏移。
        const uint4 *res_vec =
            has_residual ? reinterpret_cast<const uint4 *>(residual + static_cast<int64_t>(m) * stride_res) : nullptr;
        uint4 *res_out_vec =
            has_residual ? reinterpret_cast<uint4 *>(residual_out + static_cast<int64_t>(m) * stride_res_out) : nullptr;
        for (int i = threadIdx.x; i < num_vec; i += blockDim.x) {
            const uint4 x_packed = x_vec[i];
            const scalar_t *x_vals = reinterpret_cast<const scalar_t *>(&x_packed);
            float vals[kVec];
            if (has_residual) {
                const uint4 res_packed = res_vec[i];
                const scalar_t *res_vals = reinterpret_cast<const scalar_t *>(&res_packed);
                __align__(16) scalar_t out_vals[kVec];
#pragma unroll
                for (int j = 0; j < kVec; ++j) {
                    vals[j] = static_cast<float>(x_vals[j]) + static_cast<float>(res_vals[j]);
                    out_vals[j] = static_cast<scalar_t>(vals[j]);
                }
                res_out_vec[i] = *reinterpret_cast<const uint4 *>(out_vals);
            } else {
#pragma unroll
                for (int j = 0; j < kVec; ++j) {
                    vals[j] = static_cast<float>(x_vals[j]);
                }
            }
            row_vec[2 * i] = make_float4(vals[0], vals[1], vals[2], vals[3]);
            row_vec[2 * i + 1] = make_float4(vals[4], vals[5], vals[6], vals[7]);
#pragma unroll
            for (int j = 0; j < kVec; ++j) {
                sumsq += vals[j] * vals[j];
            }
        }
    } else {
        for (int i = threadIdx.x; i < k; i += blockDim.x) {
            float value = static_cast<float>(x_row[i]);
            if (has_residual) {
                value += static_cast<float>(residual[static_cast<int64_t>(m) * stride_res + i]);
                residual_out[static_cast<int64_t>(m) * stride_res_out + i] = static_cast<scalar_t>(value);
            }
            row[i] = value;
            sumsq += value * value;
        }
    }
    // 保护 row[]：下面的 block_reduce 与阶段 2 都要读别的线程刚写入的那一行。
    __syncthreads();

    const float variance = block_reduce(sumsq, 0.0f, scratch, SumOp{}) / static_cast<float>(k);
    const float inv_rms = rsqrtf(variance + eps);

    // 阶段 2: norm -> 模型 dtype -> absmax；舍入后的值复用 shared，不能直接量化 FP32 结果。
    float absmax = 0.0f;
    if constexpr (kVectorized) {
        const int num_vec = k / kVec;
        const uint4 *w_vec = reinterpret_cast<const uint4 *>(weight);
        for (int i = threadIdx.x; i < num_vec; i += blockDim.x) {
            const uint4 w_packed = w_vec[i];
            const scalar_t *w_vals = reinterpret_cast<const scalar_t *>(&w_packed);
            const float4 lo = row_vec[2 * i];
            const float4 hi = row_vec[2 * i + 1];
            float vals[kVec] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
            for (int j = 0; j < kVec; ++j) {
                const scalar_t y =
                    static_cast<scalar_t>(vals[j] * inv_rms * (static_cast<float>(w_vals[j]) + weight_offset));
                vals[j] = static_cast<float>(y);
                absmax = fmaxf(absmax, fabsf(vals[j]));
            }
            row_vec[2 * i] = make_float4(vals[0], vals[1], vals[2], vals[3]);
            row_vec[2 * i + 1] = make_float4(vals[4], vals[5], vals[6], vals[7]);
        }
    } else {
        for (int i = threadIdx.x; i < k; i += blockDim.x) {
            const scalar_t y =
                static_cast<scalar_t>(row[i] * inv_rms * (static_cast<float>(weight[i]) + weight_offset));
            const float y_f32 = static_cast<float>(y);
            row[i] = y_f32;
            absmax = fmaxf(absmax, fabsf(y_f32));
        }
    }
    // 保护改写后的 row[]：阶段 3 会读别的线程写入的 y。
    __syncthreads();

    const float row_absmax = block_reduce(absmax, 0.0f, scratch, MaxOp{});
    const float row_scale = Fp8Policy::scale(row_absmax);
    if (threadIdx.x == 0) {
        scale[m] = row_scale;
    }

    // 阶段 3: 按公共 Policy 量化；通常乘倒数，倒数溢出时直接除法。
    const float inv_scale = 1.0f / row_scale;
    Fp8Policy::payload_t *q_row = q + static_cast<int64_t>(m) * stride_q;
    if constexpr (kVectorized) {
        const int num_vec = k / kVec;
        uint2 *q_vec = reinterpret_cast<uint2 *>(q_row);
        for (int i = threadIdx.x; i < num_vec; i += blockDim.x) {
            const float4 lo = row_vec[2 * i];
            const float4 hi = row_vec[2 * i + 1];
            const float vals[kVec] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
            __align__(8) Fp8Policy::payload_t out[kVec];
#pragma unroll
            for (int j = 0; j < kVec; ++j) {
                out[j] = Fp8Policy::quantize(vals[j], row_scale, inv_scale);
            }
            q_vec[i] = *reinterpret_cast<const uint2 *>(out);
        }
    } else {
        for (int i = threadIdx.x; i < k; i += blockDim.x) {
            q_row[i] = Fp8Policy::quantize(row[i], row_scale, inv_scale);
        }
    }
}

// 一个 CTA = 一行 [gate|up]：SiLU(gate)*up -> 模型 dtype -> absmax -> FP8。
// shared 缓存舍入后的 y，保持独立算子的量化边界。
template <typename scalar_t, bool kVectorized>
__global__ void silu_mul_quant_kernel(const scalar_t *__restrict__ x, Fp8Policy::payload_t *__restrict__ q,
                                      float *__restrict__ scale, int k, int64_t stride_x, int64_t stride_q) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    scalar_t *y_row = reinterpret_cast<scalar_t *>(smem_raw);
    // 奇数 K 的 y 尾部可能未对齐；scratch 向上取到 4 B 边界，供 float 归约访问。
    float *scratch =
        reinterpret_cast<float *>(smem_raw + ((static_cast<size_t>(k) * sizeof(scalar_t) + 3) & ~size_t(3)));

    const int m = blockIdx.x;
    const scalar_t *row = x + static_cast<int64_t>(m) * stride_x;

    // 阶段 1: 算 y = silu(gate) * up 并求 absmax。
    float absmax = 0.0f;
    if constexpr (kVectorized) {
        const int num_vec = k / kVec;
        const uint4 *gate_vec = reinterpret_cast<const uint4 *>(row);
        const uint4 *up_vec = reinterpret_cast<const uint4 *>(row + k);
        uint4 *y_vec = reinterpret_cast<uint4 *>(y_row);
        for (int i = threadIdx.x; i < num_vec; i += blockDim.x) {
            const uint4 gate_packed = gate_vec[i];
            const uint4 up_packed = up_vec[i];
            const scalar_t *gate_vals = reinterpret_cast<const scalar_t *>(&gate_packed);
            const scalar_t *up_vals = reinterpret_cast<const scalar_t *>(&up_packed);
            __align__(16) scalar_t y_vals[kVec];
#pragma unroll
            for (int j = 0; j < kVec; ++j) {
                const float gate = static_cast<float>(gate_vals[j]);
                const float up = static_cast<float>(up_vals[j]);
                y_vals[j] = static_cast<scalar_t>(gate / (1.0f + expf(-gate)) * up);
                absmax = fmaxf(absmax, fabsf(static_cast<float>(y_vals[j])));
            }
            y_vec[i] = *reinterpret_cast<const uint4 *>(y_vals);
        }
    } else {
        for (int i = threadIdx.x; i < k; i += blockDim.x) {
            const float gate = static_cast<float>(row[i]);
            const float up = static_cast<float>(row[k + i]);
            const scalar_t y = static_cast<scalar_t>(gate / (1.0f + expf(-gate)) * up);
            y_row[i] = y;
            absmax = fmaxf(absmax, fabsf(static_cast<float>(y)));
        }
    }
    // 保护 y_row[]：阶段 2 会读别的线程写入的 y。
    __syncthreads();

    const float row_absmax = block_reduce(absmax, 0.0f, scratch, MaxOp{});
    const float row_scale = Fp8Policy::scale(row_absmax);
    if (threadIdx.x == 0) {
        scale[m] = row_scale;
    }

    // 阶段 2: 量化已舍入的 y；Policy 处理倒数溢出。
    const float inv_scale = 1.0f / row_scale;
    Fp8Policy::payload_t *q_row = q + static_cast<int64_t>(m) * stride_q;
    if constexpr (kVectorized) {
        const int num_vec = k / kVec;
        const uint4 *y_vec = reinterpret_cast<const uint4 *>(y_row);
        uint2 *q_vec = reinterpret_cast<uint2 *>(q_row);
        for (int i = threadIdx.x; i < num_vec; i += blockDim.x) {
            const uint4 packed = y_vec[i];
            const scalar_t *vals = reinterpret_cast<const scalar_t *>(&packed);
            __align__(8) Fp8Policy::payload_t out[kVec];
#pragma unroll
            for (int j = 0; j < kVec; ++j) {
                out[j] = Fp8Policy::quantize(static_cast<float>(vals[j]), row_scale, inv_scale);
            }
            q_vec[i] = *reinterpret_cast<const uint2 *>(out);
        }
    } else {
        for (int i = threadIdx.x; i < k; i += blockDim.x) {
            q_row[i] = Fp8Policy::quantize(static_cast<float>(y_row[i]), row_scale, inv_scale);
        }
    }
}

// 一个 CTA = 一个 token 的全部 heads，共用一个 scale。
//   sigmoid(gate) -> 模型 dtype -> x * gate -> 模型 dtype -> FP8
// x/gate 各自保留 token/head stride；两处模型舍入不能省。
template <typename scalar_t>
__global__ void attention_gate_quant_kernel(const scalar_t *__restrict__ x, const scalar_t *__restrict__ gate,
                                            Fp8Policy::payload_t *__restrict__ q, float *__restrict__ scale,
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
        const scalar_t y =
            static_cast<scalar_t>(static_cast<float>(x[token * xt + head * xh + column]) * static_cast<float>(sigmoid));
        row[i] = y;
        amax = fmaxf(amax, fabsf(static_cast<float>(y)));
    }

    // 阶段 2: block_reduce 内的 barrier 发布 row 与各 warp 的 absmax，量化不能越过此依赖。
    const float s = Fp8Policy::scale(block_reduce(amax, 0.0f, scratch, MaxOp{}));
    if (threadIdx.x == 0) {
        scale[token] = s;
    }
    const float inv_scale = 1.0f / s;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        q[token * width + i] = Fp8Policy::quantize(static_cast<float>(row[i]), s, inv_scale);
    }
}

// 各融合量化入口共用：超过当前设备的动态 shared memory 上限就报错，不切换计算路径。
inline void check_producer_smem(size_t smem, at::DeviceIndex device, const char *what, int k) {
    int max_smem = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    TORCH_CHECK(smem <= static_cast<size_t>(max_smem), "operators.quant.cuda ", what, " needs ", smem,
                " bytes of shared memory for K=", k, " but the device allows ", max_smem);
}

constexpr int kProducerThreads = 256;
// absmax 不受归约顺序影响，SiLU*Mul / attention gate 可按 M 调线程数。
// RMSNorm 平方和的舍入依赖顺序，固定用 kProducerThreads。
inline int max_reduce_producer_threads(int64_t m) { return m <= 512 ? 1024 : kProducerThreads; }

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
                               auto kernel = vectorized ? rmsnorm_quant_kernel<scalar_t, true>
                                                        : rmsnorm_quant_kernel<scalar_t, false>;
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
                               auto kernel = vectorized ? silu_mul_quant_kernel<scalar_t, true>
                                                        : silu_mul_quant_kernel<scalar_t, false>;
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
                auto kernel = attention_gate_quant_kernel<scalar_t>;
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

// Q/K 归一化与 RoPE 不产出 FP8，实现在 qk_norm_rope.cu。
std::vector<at::Tensor> qk_rmsnorm_rope_cuda(const at::Tensor &query, const at::Tensor &key, const at::Tensor &q_weight,
                                             const at::Tensor &k_weight, const at::Tensor &cos_sin_cache,
                                             const at::Tensor &positions, int64_t rotary_dim, double eps);

}  // namespace nano_fused_quant

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "nano-vllm-opt operators.quant CUDA backend";
    m.def("fp8_quant_per_token", &nano_quant::fp8_quant_per_token_cuda, py::arg("x"));
    m.def("attention_gate_quantized_fp8", &nano_fused_quant::attention_gate_quantized_fp8_cuda, py::arg("x"),
          py::arg("gate"));
    m.def("rmsnorm_quantized_fp8", &nano_fused_quant::rmsnorm_quantized_fp8_cuda, py::arg("x"), py::arg("weight"),
          py::arg("eps"), py::arg("residual") = std::nullopt, py::arg("weight_offset") = 0.0);
    m.def("silu_and_mul_quantized_fp8", &nano_fused_quant::silu_and_mul_quantized_fp8_cuda, py::arg("x"));
    m.def("qk_rmsnorm_rope", &nano_fused_quant::qk_rmsnorm_rope_cuda, py::arg("query"), py::arg("key"),
          py::arg("q_weight"), py::arg("k_weight"), py::arg("cos_sin_cache"), py::arg("positions"),
          py::arg("rotary_dim"), py::arg("eps"));
}
