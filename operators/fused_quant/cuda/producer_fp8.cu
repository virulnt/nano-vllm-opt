// 融合 RMSNorm(+residual add) / SiLU-and-Mul 与 per-token 对称 FP8 E4M3 量化。
//
// 与同目录 rmsnorm_quant.cu / silu_mul_quant.cu（INT8 版）逐条共享结构决策：
// block-per-row 映射、行数据在 shared memory 里周转、三遍（RMSNorm）或两遍（SiLU）
// 访存、host 侧按对齐静态选向量化路径。那两个文件的文件头已完整说明这些不变式与
// 其数值口径边界，此处不重复，只记 FP8 特有的差异：
//
//   1. 量化网格从整数 [-127,127] 换成 FP8 E4M3 的浮点网格 [-448,448]；
//   2. 非有限值有各自口径（Inf 饱和到 ±448、NaN 原样透传、cast 前必须显式 clamp），
//      集中在 reduce.cuh 的 quantize_fp8；
//   3. absmax 归约用 MaxOp（fmaxf），其跳过 NaN 的语义是第 2 条 "NaN 只污染自己"
//      成立的前提，与 Triton 的 tl.max 一致。
//
// 与 INT8 版共有的关键顺序约束在 FP8 下同样不可省：(normalized * weight) 与
// (silu(gate) * up) 都必须**先舍回模型 dtype**，再由它决定 absmax 与量化结果。
// 省掉那次舍入会让量化结果在网格边界上系统性偏移。
//
// 输出宽度与 INT8 版相同：FP8 与 INT8 同为 1 字节，8 个元素仍写一个 uint2。
//
// oracle：operators/fused_quant/pytorch/producer_fp8.py。

#include "reduce.cuh"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>

namespace nano_fused_quant {

namespace {

constexpr int kThreadsFp8 = 256;

static_assert(sizeof(c10::Float8_e4m3fn) == sizeof(__nv_fp8_e4m3),
              "torch 与 CUDA 的 E4M3 标量宽度必须一致，否则 reinterpret_cast 会错位");

// RMSNorm(+residual) + FP8 量化。映射、smem 布局与同步不变式同 rmsnorm_quant.cu，
// 差异只在量化尾段（fp8_scale / quantize_fp8）与输出 payload 类型。
template <typename scalar_t, bool kVectorized>
__global__ void rmsnorm_quant_fp8_kernel(const scalar_t* __restrict__ x,
                                         const scalar_t* __restrict__ weight,
                                         const scalar_t* __restrict__ residual,
                                         scalar_t* __restrict__ residual_out,
                                         __nv_fp8_e4m3* __restrict__ q, float* __restrict__ scale,
                                         int k, float eps, int64_t stride_x, int64_t stride_res,
                                         int64_t stride_res_out, int64_t stride_q,
                                         bool has_residual) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    float* row = reinterpret_cast<float*>(smem_raw);
    float* scratch = row + k;
    float4* row_vec = reinterpret_cast<float4*>(row);

    const int m = blockIdx.x;
    const scalar_t* x_row = x + static_cast<int64_t>(m) * stride_x;

    // 阶段 1: 读 x(+residual)，算 sum(x^2)，把 residual_out 写回全局。
    float sumsq = 0.0f;
    if constexpr (kVectorized) {
        const int num_vec = k / kVec;
        const uint4* x_vec = reinterpret_cast<const uint4*>(x_row);
        const uint4* res_vec =
            has_residual
                ? reinterpret_cast<const uint4*>(residual + static_cast<int64_t>(m) * stride_res)
                : nullptr;
        uint4* res_out_vec =
            has_residual
                ? reinterpret_cast<uint4*>(residual_out + static_cast<int64_t>(m) * stride_res_out)
                : nullptr;
        for (int i = threadIdx.x; i < num_vec; i += blockDim.x) {
            const uint4 x_packed = x_vec[i];
            const scalar_t* x_vals = reinterpret_cast<const scalar_t*>(&x_packed);
            float vals[kVec];
            if (has_residual) {
                const uint4 res_packed = res_vec[i];
                const scalar_t* res_vals = reinterpret_cast<const scalar_t*>(&res_packed);
                __align__(16) scalar_t out_vals[kVec];
#pragma unroll
                for (int j = 0; j < kVec; ++j) {
                    vals[j] = static_cast<float>(x_vals[j]) + static_cast<float>(res_vals[j]);
                    out_vals[j] = static_cast<scalar_t>(vals[j]);
                }
                res_out_vec[i] = *reinterpret_cast<const uint4*>(out_vals);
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
                residual_out[static_cast<int64_t>(m) * stride_res_out + i] =
                    static_cast<scalar_t>(value);
            }
            row[i] = value;
            sumsq += value * value;
        }
    }
    // 保护 row[]：下面的 block_reduce 与阶段 2 都要读别的线程刚写入的那一行。
    __syncthreads();

    const float variance = block_reduce(sumsq, 0.0f, scratch, SumOp{}) / static_cast<float>(k);
    const float inv_rms = rsqrtf(variance + eps);

    // 阶段 2: 算 y 并求 absmax。y 立刻舍回模型 dtype 再转 FP32，这个顺序决定量化结果。
    float absmax = 0.0f;
    if constexpr (kVectorized) {
        const int num_vec = k / kVec;
        const uint4* w_vec = reinterpret_cast<const uint4*>(weight);
        for (int i = threadIdx.x; i < num_vec; i += blockDim.x) {
            const uint4 w_packed = w_vec[i];
            const scalar_t* w_vals = reinterpret_cast<const scalar_t*>(&w_packed);
            const float4 lo = row_vec[2 * i];
            const float4 hi = row_vec[2 * i + 1];
            float vals[kVec] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
            for (int j = 0; j < kVec; ++j) {
                const scalar_t y =
                    static_cast<scalar_t>(vals[j] * inv_rms * static_cast<float>(w_vals[j]));
                vals[j] = static_cast<float>(y);
                absmax = fmaxf(absmax, fabsf(vals[j]));
            }
            row_vec[2 * i] = make_float4(vals[0], vals[1], vals[2], vals[3]);
            row_vec[2 * i + 1] = make_float4(vals[4], vals[5], vals[6], vals[7]);
        }
    } else {
        for (int i = threadIdx.x; i < k; i += blockDim.x) {
            const scalar_t y =
                static_cast<scalar_t>(row[i] * inv_rms * static_cast<float>(weight[i]));
            const float y_f32 = static_cast<float>(y);
            row[i] = y_f32;
            absmax = fmaxf(absmax, fabsf(y_f32));
        }
    }
    // 保护改写后的 row[]：阶段 3 会读别的线程写入的 y。
    __syncthreads();

    const float row_absmax = block_reduce(absmax, 0.0f, scratch, MaxOp{});
    const float row_scale = fp8_scale(row_absmax);
    if (threadIdx.x == 0) {
        scale[m] = row_scale;
    }

    // 阶段 3: 量化写回。除法只做一次，其余乘倒数，与 Triton 同口径。
    const float inv_scale = 1.0f / row_scale;
    __nv_fp8_e4m3* q_row = q + static_cast<int64_t>(m) * stride_q;
    if constexpr (kVectorized) {
        const int num_vec = k / kVec;
        uint2* q_vec = reinterpret_cast<uint2*>(q_row);
        for (int i = threadIdx.x; i < num_vec; i += blockDim.x) {
            const float4 lo = row_vec[2 * i];
            const float4 hi = row_vec[2 * i + 1];
            const float vals[kVec] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
            __align__(8) __nv_fp8_e4m3 out[kVec];
#pragma unroll
            for (int j = 0; j < kVec; ++j) {
                out[j] = quantize_fp8(vals[j], inv_scale);
            }
            q_vec[i] = *reinterpret_cast<const uint2*>(out);
        }
    } else {
        for (int i = threadIdx.x; i < k; i += blockDim.x) {
            q_row[i] = quantize_fp8(row[i], inv_scale);
        }
    }
}

// SiLU-and-Mul + FP8 量化。映射与 smem 布局同 silu_mul_quant.cu；y 以模型 dtype
// 缓存进 shared memory（量化契约本来就要求先舍回 dtype 再取 absmax，故无精度损失）。
template <typename scalar_t, bool kVectorized>
__global__ void silu_mul_quant_fp8_kernel(const scalar_t* __restrict__ x,
                                          __nv_fp8_e4m3* __restrict__ q,
                                          float* __restrict__ scale, int k, int64_t stride_x,
                                          int64_t stride_q) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    scalar_t* y_row = reinterpret_cast<scalar_t*>(smem_raw);
    // k 为奇数时 y 占的字节数不是 4 的倍数，向上取整到 float 边界，否则 block_reduce
    // 会对未对齐地址做 32 位访问。
    float* scratch = reinterpret_cast<float*>(
        smem_raw + ((static_cast<size_t>(k) * sizeof(scalar_t) + 3) & ~size_t(3)));

    const int m = blockIdx.x;
    const scalar_t* row = x + static_cast<int64_t>(m) * stride_x;

    // 阶段 1: 算 y = silu(gate) * up 并求 absmax。
    float absmax = 0.0f;
    if constexpr (kVectorized) {
        const int num_vec = k / kVec;
        const uint4* gate_vec = reinterpret_cast<const uint4*>(row);
        const uint4* up_vec = reinterpret_cast<const uint4*>(row + k);
        uint4* y_vec = reinterpret_cast<uint4*>(y_row);
        for (int i = threadIdx.x; i < num_vec; i += blockDim.x) {
            const uint4 gate_packed = gate_vec[i];
            const uint4 up_packed = up_vec[i];
            const scalar_t* gate_vals = reinterpret_cast<const scalar_t*>(&gate_packed);
            const scalar_t* up_vals = reinterpret_cast<const scalar_t*>(&up_packed);
            __align__(16) scalar_t y_vals[kVec];
#pragma unroll
            for (int j = 0; j < kVec; ++j) {
                const float gate = static_cast<float>(gate_vals[j]);
                const float up = static_cast<float>(up_vals[j]);
                y_vals[j] = static_cast<scalar_t>(gate / (1.0f + expf(-gate)) * up);
                absmax = fmaxf(absmax, fabsf(static_cast<float>(y_vals[j])));
            }
            y_vec[i] = *reinterpret_cast<const uint4*>(y_vals);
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
    const float row_scale = fp8_scale(row_absmax);
    if (threadIdx.x == 0) {
        scale[m] = row_scale;
    }

    // 阶段 2: 量化。读回的 y 已是 dtype，直接乘倒数。
    const float inv_scale = 1.0f / row_scale;
    __nv_fp8_e4m3* q_row = q + static_cast<int64_t>(m) * stride_q;
    if constexpr (kVectorized) {
        const int num_vec = k / kVec;
        const uint4* y_vec = reinterpret_cast<const uint4*>(y_row);
        uint2* q_vec = reinterpret_cast<uint2*>(q_row);
        for (int i = threadIdx.x; i < num_vec; i += blockDim.x) {
            const uint4 packed = y_vec[i];
            const scalar_t* vals = reinterpret_cast<const scalar_t*>(&packed);
            __align__(8) __nv_fp8_e4m3 out[kVec];
#pragma unroll
            for (int j = 0; j < kVec; ++j) {
                out[j] = quantize_fp8(static_cast<float>(vals[j]), inv_scale);
            }
            q_vec[i] = *reinterpret_cast<const uint2*>(out);
        }
    } else {
        for (int i = threadIdx.x; i < k; i += blockDim.x) {
            q_row[i] = quantize_fp8(static_cast<float>(y_row[i]), inv_scale);
        }
    }
}

void check_smem(size_t smem, at::DeviceIndex device, const char* what, int k) {
    int max_smem = 0;
    C10_CUDA_CHECK(
        cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    TORCH_CHECK(smem <= static_cast<size_t>(max_smem), "operators.fused_quant.cuda ", what,
                " needs ", smem, " bytes of shared memory for K=", k, " but the device allows ",
                max_smem);
}

} // namespace

/// \brief RMSNorm(+residual add) 融合 per-token 对称 FP8 E4M3 量化。
/// \param x [..., K] FP16/BF16 CUDA tensor，最后一维必须连续。
/// \param weight [K]，dtype 与 x 相同且连续。
/// \param eps RMSNorm 方差 epsilon。
/// \param residual 可选，与 x 同形；给出时先做 residual add 并额外返回相加结果。
/// \return {q, scale} 或 {q, scale, residual_out}；q 为 float8_e4m3fn 且与 x 同形，
///         scale 为 float32、形状 x.shape[:-1]。
///
/// 走调用方的当前 CUDA stream，无 host 同步，可被 CUDA graph 捕获。K 过大导致
/// shared memory 需求超过设备上限时显式报错，不静默换成重读全局的实现。
std::vector<at::Tensor> rmsnorm_quantized_fp8_cuda(const at::Tensor& x, const at::Tensor& weight,
                                                   double eps,
                                                   const std::optional<at::Tensor>& residual) {
    const at::cuda::CUDAGuard guard(x.device());
    TORCH_CHECK(x.is_cuda(), "x must be on CUDA");
    TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16,
                "operators.fused_quant.cuda fp8 only supports fp16/bf16, got ", x.scalar_type());
    TORCH_CHECK(x.dim() >= 2, "x must have at least 2 dims");
    TORCH_CHECK(x.stride(-1) == 1, "x must have a contiguous last dimension");

    const int k = static_cast<int>(x.size(-1));
    TORCH_CHECK(weight.sizes() == at::IntArrayRef({k}), "weight must have shape [K]");
    TORCH_CHECK(weight.scalar_type() == x.scalar_type(), "weight dtype must match x");
    TORCH_CHECK(weight.is_contiguous(), "weight must be contiguous");

    const auto x_2d = x.reshape({-1, k});
    const int64_t m = x_2d.size(0);

    at::Tensor residual_2d;
    const bool has_residual = residual.has_value();
    if (has_residual) {
        const auto& res = residual.value();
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
        check_smem(smem, x.device().index(), "rmsnorm fp8", k);

        auto stream = at::cuda::getCurrentCUDAStream();
        AT_DISPATCH_SWITCH(
            x.scalar_type(), "rmsnorm_quantized_fp8_cuda",
            AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES([&] {
                const scalar_t* x_ptr = x_2d.data_ptr<scalar_t>();
                const scalar_t* w_ptr = weight.data_ptr<scalar_t>();
                const scalar_t* res_ptr = has_residual ? residual_2d.data_ptr<scalar_t>() : nullptr;
                scalar_t* res_out_ptr =
                    has_residual ? residual_out_2d.data_ptr<scalar_t>() : nullptr;
                auto* q_ptr = reinterpret_cast<__nv_fp8_e4m3*>(q.data_ptr<c10::Float8_e4m3fn>());
                const int64_t stride_x = x_2d.stride(0);
                const int64_t stride_res = has_residual ? residual_2d.stride(0) : 0;
                const int64_t stride_res_out = has_residual ? residual_out_2d.stride(0) : 0;
                const int64_t stride_q = q.stride(0);
                const bool vectorized =
                    (k % kVec == 0) && (stride_x % kVec == 0) && (stride_q % kVec == 0) &&
                    is_aligned(x_ptr, 16) && is_aligned(w_ptr, 16) && is_aligned(q_ptr, 8) &&
                    (!has_residual || ((stride_res % kVec == 0) && (stride_res_out % kVec == 0) &&
                                       is_aligned(res_ptr, 16) && is_aligned(res_out_ptr, 16)));
                if (vectorized) {
                    auto kernel = rmsnorm_quant_fp8_kernel<scalar_t, true>;
                    C10_CUDA_CHECK(cudaFuncSetAttribute(
                        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                        static_cast<int>(smem)));
                    kernel<<<static_cast<int>(m), kThreadsFp8, smem, stream>>>(
                        x_ptr, w_ptr, res_ptr, res_out_ptr, q_ptr, scale.data_ptr<float>(), k,
                        static_cast<float>(eps), stride_x, stride_res, stride_res_out, stride_q,
                        has_residual);
                } else {
                    auto kernel = rmsnorm_quant_fp8_kernel<scalar_t, false>;
                    C10_CUDA_CHECK(cudaFuncSetAttribute(
                        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                        static_cast<int>(smem)));
                    kernel<<<static_cast<int>(m), kThreadsFp8, smem, stream>>>(
                        x_ptr, w_ptr, res_ptr, res_out_ptr, q_ptr, scale.data_ptr<float>(), k,
                        static_cast<float>(eps), stride_x, stride_res, stride_res_out, stride_q,
                        has_residual);
                }
            }));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    std::vector<int64_t> q_shape(x.sizes().begin(), x.sizes().end());
    std::vector<int64_t> scale_shape(x.sizes().begin(), x.sizes().end() - 1);

    std::vector<at::Tensor> out;
    out.push_back(q.reshape(q_shape));
    out.push_back(scale.reshape(scale_shape));
    if (has_residual) {
        out.push_back(residual_out_2d.reshape(q_shape));
    }
    return out;
}

/// \brief SiLU-and-Mul 融合 per-token 对称 FP8 E4M3 量化。
/// \param x [..., 2K] FP16/BF16 CUDA tensor，前 K 列 gate、后 K 列 up，最后一维连续。
/// \return {q, scale}：q 为 [..., K] float8_e4m3fn，scale 为 float32、形状 x.shape[:-1]。
///
/// 走调用方的当前 CUDA stream，无 host 同步，可被 CUDA graph 捕获。
std::vector<at::Tensor> silu_and_mul_quantized_fp8_cuda(const at::Tensor& x) {
    const at::cuda::CUDAGuard guard(x.device());
    TORCH_CHECK(x.is_cuda(), "x must be on CUDA");
    TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16,
                "operators.fused_quant.cuda fp8 only supports fp16/bf16, got ", x.scalar_type());
    TORCH_CHECK(x.dim() >= 2, "x must have at least 2 dims");
    TORCH_CHECK(x.stride(-1) == 1, "x must have a contiguous last dimension");
    TORCH_CHECK(x.size(-1) % 2 == 0, "SiluAndMul input last dim must be even");

    const int k = static_cast<int>(x.size(-1) / 2);
    const auto x_2d = x.reshape({-1, 2 * static_cast<int64_t>(k)});
    const int64_t m = x_2d.size(0);

    auto q = at::empty({m, k}, x.options().dtype(at::kFloat8_e4m3fn));
    auto scale = at::empty({m}, x.options().dtype(at::kFloat));

    if (m > 0) {
        const size_t smem =
            ((static_cast<size_t>(k) * x.element_size() + 3) & ~size_t(3)) + kMaxWarps * sizeof(float);
        check_smem(smem, x.device().index(), "silu_and_mul fp8", k);

        auto stream = at::cuda::getCurrentCUDAStream();
        AT_DISPATCH_SWITCH(
            x.scalar_type(), "silu_and_mul_quantized_fp8_cuda",
            AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES([&] {
                const scalar_t* x_ptr = x_2d.data_ptr<scalar_t>();
                auto* q_ptr = reinterpret_cast<__nv_fp8_e4m3*>(q.data_ptr<c10::Float8_e4m3fn>());
                const int64_t stride_x = x_2d.stride(0);
                const int64_t stride_q = q.stride(0);
                // k % kVec == 0 同时保证了行内 up 段起点 `row + k` 的 16 字节对齐。
                const bool vectorized = (k % kVec == 0) && (stride_x % kVec == 0) &&
                                        (stride_q % kVec == 0) && is_aligned(x_ptr, 16) &&
                                        is_aligned(q_ptr, 8);
                if (vectorized) {
                    auto kernel = silu_mul_quant_fp8_kernel<scalar_t, true>;
                    C10_CUDA_CHECK(cudaFuncSetAttribute(
                        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                        static_cast<int>(smem)));
                    kernel<<<static_cast<int>(m), kThreadsFp8, smem, stream>>>(
                        x_ptr, q_ptr, scale.data_ptr<float>(), k, stride_x, stride_q);
                } else {
                    auto kernel = silu_mul_quant_fp8_kernel<scalar_t, false>;
                    C10_CUDA_CHECK(cudaFuncSetAttribute(
                        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                        static_cast<int>(smem)));
                    kernel<<<static_cast<int>(m), kThreadsFp8, smem, stream>>>(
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

} // namespace nano_fused_quant
