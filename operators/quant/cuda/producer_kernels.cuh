#pragma once

// RMSNorm(+residual) 与 SiLU×Mul 融合 per-token 量化的共用 kernel 模板。
// payload 类型与量化尾段由 QuantPolicy（reduce.cuh 的 Int8Policy / Fp8Policy）注入，
// INT8（rmsnorm_quant.cu / silu_mul_quant.cu）与 FP8（producer_fp8.cu）两条 backend
// 共用同一份线程映射、shared memory 布局和向量化路径，互不作为对方的 fallback。
// 非 CUDA FP16/BF16、非法布局或超出动态 shared-memory 限制由调用方的入口函数显式报错。

#include "reduce.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>

namespace nano_fused_quant {

// RMSNorm(+residual) 融合 per-token 量化：一个 block 处理一行，FP32 行数据经 shared
// memory 周转；对齐时整体使用向量化布局。weight_offset 在 FP32 里加到每个 weight 上，
// 供 Qwen3.5 的 1-centered RMSNorm（y = x * inv_rms * (1 + w)）复用同一 kernel；
// IEEE754 加法下 +0.0 对任意有限值、NaN、Inf 都是恒等操作，INT8 调用方固定传 0，
// 与模板化前逐位相同（含全零行：符号位差异不影响 absmax 或量化结果）。
template <typename scalar_t, bool kVectorized, typename QuantPolicy>
__global__ void rmsnorm_quant_kernel(const scalar_t *__restrict__ x, const scalar_t *__restrict__ weight,
                                     const scalar_t *__restrict__ residual, scalar_t *__restrict__ residual_out,
                                     typename QuantPolicy::payload_t *__restrict__ q, float *__restrict__ scale,
                                     int k, float eps, float weight_offset, int64_t stride_x, int64_t stride_res,
                                     int64_t stride_res_out, int64_t stride_q, bool has_residual) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    // 前 k 个 float 存这一行 residual-add 之后的 FP32 值；归约的 scratch 紧随其后。
    float *row = reinterpret_cast<float *>(smem_raw);
    float *scratch = row + k;
    // 向量化路径按 float4 成对读写这块 smem：每组 kVec=8 个元素占 32 字节，即两个 float4，
    // 组起点的字节偏移是 32 的倍数，故 16 字节对齐由 smem_raw 的 __align__(16) 保证。
    float4 *row_vec = reinterpret_cast<float4 *>(row);

    const int m = blockIdx.x;
    const scalar_t *x_row = x + static_cast<int64_t>(m) * stride_x;

    // 阶段 1: 读入 x(+residual)，同时算 sum(x^2) 并把 residual_out 写回全局。
    float sumsq = 0.0f;
    if constexpr (kVectorized) {
        const int num_vec = k / kVec;
        const uint4 *x_vec = reinterpret_cast<const uint4 *>(x_row);
        // 关掉 residual 时这两个指针是 nullptr，不能参与指针算术；显式取 nullptr 而不是
        // 依赖 host 恰好传了 stride=0。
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

    // 阶段 2: 算 y 并求 absmax。y 立刻舍回模型 dtype 再转 FP32，与生产 opmath 对齐；
    // 结果写回同一块 shared memory，省掉第三次读全局。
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
    const float row_scale = QuantPolicy::scale(row_absmax);
    if (threadIdx.x == 0) {
        scale[m] = row_scale;
    }

    // 阶段 3: 量化写回。除法只做一次，其余乘倒数，与 Triton 同口径。
    const float inv_scale = 1.0f / row_scale;
    typename QuantPolicy::payload_t *q_row = q + static_cast<int64_t>(m) * stride_q;
    if constexpr (kVectorized) {
        const int num_vec = k / kVec;
        uint2 *q_vec = reinterpret_cast<uint2 *>(q_row);
        for (int i = threadIdx.x; i < num_vec; i += blockDim.x) {
            const float4 lo = row_vec[2 * i];
            const float4 hi = row_vec[2 * i + 1];
            const float vals[kVec] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
            __align__(8) typename QuantPolicy::payload_t out[kVec];
#pragma unroll
            for (int j = 0; j < kVec; ++j) {
                out[j] = QuantPolicy::quantize(vals[j], row_scale, inv_scale);
            }
            q_vec[i] = *reinterpret_cast<const uint2 *>(out);
        }
    } else {
        for (int i = threadIdx.x; i < k; i += blockDim.x) {
            q_row[i] = QuantPolicy::quantize(row[i], row_scale, inv_scale);
        }
    }
}

// SiLU-and-Mul 融合 per-token 量化：一个 block 处理 [M, 2K] 的一行；y 以模型 dtype
// 缓存进 shared memory——量化契约本就要求先舍回 dtype 再取 absmax，缓存不引入精度损失。
template <typename scalar_t, bool kVectorized, typename QuantPolicy>
__global__ void silu_mul_quant_kernel(const scalar_t *__restrict__ x, typename QuantPolicy::payload_t *__restrict__ q,
                                      float *__restrict__ scale, int k, int64_t stride_x, int64_t stride_q) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    scalar_t *y_row = reinterpret_cast<scalar_t *>(smem_raw);
    // k 为奇数时 y 占的字节数不是 4 的倍数，向上取整到 float 边界，否则 block_reduce
    // 会对未对齐地址做 32 位访问。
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
    const float row_scale = QuantPolicy::scale(row_absmax);
    if (threadIdx.x == 0) {
        scale[m] = row_scale;
    }

    // 阶段 2: 量化。读回的 y 已是 dtype，直接乘倒数。
    const float inv_scale = 1.0f / row_scale;
    typename QuantPolicy::payload_t *q_row = q + static_cast<int64_t>(m) * stride_q;
    if constexpr (kVectorized) {
        const int num_vec = k / kVec;
        const uint4 *y_vec = reinterpret_cast<const uint4 *>(y_row);
        uint2 *q_vec = reinterpret_cast<uint2 *>(q_row);
        for (int i = threadIdx.x; i < num_vec; i += blockDim.x) {
            const uint4 packed = y_vec[i];
            const scalar_t *vals = reinterpret_cast<const scalar_t *>(&packed);
            __align__(8) typename QuantPolicy::payload_t out[kVec];
#pragma unroll
            for (int j = 0; j < kVec; ++j) {
                out[j] = QuantPolicy::quantize(static_cast<float>(vals[j]), row_scale, inv_scale);
            }
            q_vec[i] = *reinterpret_cast<const uint2 *>(out);
        }
    } else {
        for (int i = threadIdx.x; i < k; i += blockDim.x) {
            q_row[i] = QuantPolicy::quantize(static_cast<float>(y_row[i]), row_scale, inv_scale);
        }
    }
}

// Attention output * sigmoid(gate) 融合 per-token 量化：一个 CTA 负责一个 token 的
// 所有 heads，共用一个 scale。线程线性遍历 [H,D]，以独立 token/head stride 读取 x 与
// gate；sigmoid 与乘法各舍回 model dtype，等价于现有 eager 模型而非无限精度融合公式。
// 量化尾段由 QuantPolicy 注入，INT8/FP8 共用同一份线程映射与 shared memory 布局。
template <typename scalar_t, typename QuantPolicy>
__global__ void attention_gate_quant_kernel(const scalar_t *__restrict__ x, const scalar_t *__restrict__ gate,
                                            typename QuantPolicy::payload_t *__restrict__ q, float *__restrict__ scale,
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
    const float s = QuantPolicy::scale(block_reduce(amax, 0.0f, scratch, MaxOp{}));
    if (threadIdx.x == 0) {
        scale[token] = s;
    }
    const float inv_scale = 1.0f / s;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        q[token * width + i] = QuantPolicy::quantize(static_cast<float>(row[i]), s, inv_scale);
    }
}

// 四个 producer 入口（INT8/FP8 的 RMSNorm/SiLU×Mul、attention gate）共用的动态 shared
// memory 容量检查：超过 sm_89 的 100KB 动态 smem 上限就报错，不能静默换成重读全局的慢
// 路径，否则 benchmark 口径不可比。
inline void check_producer_smem(size_t smem, at::DeviceIndex device, const char *what, int k) {
    int max_smem = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    TORCH_CHECK(smem <= static_cast<size_t>(max_smem), "operators.quant.cuda ", what, " needs ", smem,
                " bytes of shared memory for K=", k, " but the device allows ", max_smem);
}

}  // namespace nano_fused_quant
