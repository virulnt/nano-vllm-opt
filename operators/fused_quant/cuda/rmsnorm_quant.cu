// 融合 RMSNorm(+residual) 与 per-token 对称 INT8 量化。
// 复用 reduce.cuh 的归约和量化尾段，不物化中间激活或复用非融合实现。
// 一个 block 处理一行，FP32 行数据经 shared memory 周转；对齐时整体使用向量化布局。
// 非 CUDA FP16/BF16、非法布局或超出动态 shared-memory 限制时显式报错。

#include "reduce.cuh"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>

namespace nano_fused_quant {

namespace {

constexpr int kThreads = 256;

template <typename scalar_t, bool kVectorized>
__global__ void rmsnorm_quant_kernel(const scalar_t *__restrict__ x, const scalar_t *__restrict__ weight,
                                     const scalar_t *__restrict__ residual, scalar_t *__restrict__ residual_out,
                                     int8_t *__restrict__ q, float *__restrict__ scale, int k, float eps,
                                     int64_t stride_x, int64_t stride_res, int64_t stride_res_out, int64_t stride_q,
                                     bool has_residual) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    // 前 k 个 float 存这一行 residual-add 之后的 FP32 值；归约的 scratch 紧随其后。
    float *row = reinterpret_cast<float *>(smem_raw);
    float *scratch = row + k;
    // 向量化路径按 float4 成对读写这块 smem：每组 kVec=8 个元素占 32 字节，即两个 float4，
    // 组起点的字节偏移是 32 的倍数，故 16 字节对齐由 smem_raw 的 __align__(16) 保证。
    float4 *row_vec = reinterpret_cast<float4 *>(row);

    const int m = blockIdx.x;
    const scalar_t *x_row = x + static_cast<int64_t>(m) * stride_x;

    // Pass 1：读入 x(+residual)，同时算 sum(x^2) 并把 residual_out 写回全局。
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
    __syncthreads();

    const float variance = block_reduce(sumsq, 0.0f, scratch, SumOp{}) / static_cast<float>(k);
    const float inv_rms = rsqrtf(variance + eps);

    // Pass 2：算 y 并求 absmax。y 立刻舍回模型 dtype 再转 FP32，与生产 opmath 对齐；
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
                const scalar_t y = static_cast<scalar_t>(vals[j] * inv_rms * static_cast<float>(w_vals[j]));
                vals[j] = static_cast<float>(y);
                absmax = fmaxf(absmax, fabsf(vals[j]));
            }
            row_vec[2 * i] = make_float4(vals[0], vals[1], vals[2], vals[3]);
            row_vec[2 * i + 1] = make_float4(vals[4], vals[5], vals[6], vals[7]);
        }
    } else {
        for (int i = threadIdx.x; i < k; i += blockDim.x) {
            const scalar_t y = static_cast<scalar_t>(row[i] * inv_rms * static_cast<float>(weight[i]));
            const float y_f32 = static_cast<float>(y);
            row[i] = y_f32;
            absmax = fmaxf(absmax, fabsf(y_f32));
        }
    }
    __syncthreads();

    const float row_absmax = block_reduce(absmax, 0.0f, scratch, MaxOp{});
    const float row_scale = symmetric_scale(row_absmax);
    if (threadIdx.x == 0) {
        scale[m] = row_scale;
    }

    // Pass 3：量化。除法只做一次，其余是乘倒数——与 Triton 的 `* (1.0 / scale)` 同口径。
    const float inv_scale = 1.0f / row_scale;
    int8_t *q_row = q + static_cast<int64_t>(m) * stride_q;
    if constexpr (kVectorized) {
        const int num_vec = k / kVec;
        uint2 *q_vec = reinterpret_cast<uint2 *>(q_row);
        for (int i = threadIdx.x; i < num_vec; i += blockDim.x) {
            const float4 lo = row_vec[2 * i];
            const float4 hi = row_vec[2 * i + 1];
            const float vals[kVec] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
            __align__(8) int8_t out[kVec];
#pragma unroll
            for (int j = 0; j < kVec; ++j) {
                out[j] = quantize_symmetric(vals[j], row_scale, inv_scale);
            }
            q_vec[i] = *reinterpret_cast<const uint2 *>(out);
        }
    } else {
        for (int i = threadIdx.x; i < k; i += blockDim.x) {
            q_row[i] = quantize_symmetric(row[i], row_scale, inv_scale);
        }
    }
}

}  // namespace

std::vector<at::Tensor> rmsnorm_quantized_cuda(const at::Tensor &x, const at::Tensor &weight, double eps,
                                               const std::optional<at::Tensor> &residual) {
    const at::cuda::CUDAGuard guard(x.device());
    TORCH_CHECK(x.is_cuda(), "x must be on CUDA");
    TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16,
                "operators.fused_quant.cuda only supports fp16/bf16, got ", x.scalar_type());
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
        const auto &res = residual.value();
        TORCH_CHECK(res.sizes() == x.sizes(), "residual must have the same shape as x");
        TORCH_CHECK(res.scalar_type() == x.scalar_type(), "residual dtype must match x");
        TORCH_CHECK(res.stride(-1) == 1, "residual must have a contiguous last dimension");
        residual_2d = res.reshape({-1, k});
    }

    auto q = at::empty({m, k}, x.options().dtype(at::kChar));
    auto scale = at::empty({m}, x.options().dtype(at::kFloat));
    at::Tensor residual_out_2d;
    if (has_residual) {
        residual_out_2d = at::empty({m, k}, x.options());
    }

    if (m > 0) {
        // shared memory：一行 FP32 + 归约 scratch。上界按 sm_89 的 100KB 动态 smem 算，
        // 超过就报错——静默换成"重读全局"的慢路径会让 benchmark 口径不可比。
        const size_t smem = static_cast<size_t>(k) * sizeof(float) + kMaxWarps * sizeof(float);
        const int device = x.device().index();
        int max_smem = 0;
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
        TORCH_CHECK(smem <= static_cast<size_t>(max_smem), "operators.fused_quant.cuda rmsnorm needs ", smem,
                    " bytes of shared memory for K=", k, " but the device allows ", max_smem);

        auto stream = at::cuda::getCurrentCUDAStream();
        AT_DISPATCH_SWITCH(
            x.scalar_type(), "rmsnorm_quantized_cuda", AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES([&] {
                const scalar_t *x_ptr = x_2d.data_ptr<scalar_t>();
                const scalar_t *w_ptr = weight.data_ptr<scalar_t>();
                const scalar_t *res_ptr = has_residual ? residual_2d.data_ptr<scalar_t>() : nullptr;
                scalar_t *res_out_ptr = has_residual ? residual_out_2d.data_ptr<scalar_t>() : nullptr;
                int8_t *q_ptr = q.data_ptr<int8_t>();
                const int64_t stride_x = x_2d.stride(0);
                const int64_t stride_res = has_residual ? residual_2d.stride(0) : 0;
                const int64_t stride_res_out = has_residual ? residual_out_2d.stride(0) : 0;
                const int64_t stride_q = q.stride(0);
                // 行首地址由 base + row*stride 决定，所以 stride 也要满足对齐。weight 整行
                // 共用，只需基址对齐。residual 那组仅在启用时参与判断——关掉时这两个指针
                // 是 nullptr，kernel 里也不会解引用。
                const bool vectorized = (k % kVec == 0) && (stride_x % kVec == 0) && (stride_q % kVec == 0) &&
                                        is_aligned(x_ptr, 16) && is_aligned(w_ptr, 16) && is_aligned(q_ptr, 8) &&
                                        (!has_residual || ((stride_res % kVec == 0) && (stride_res_out % kVec == 0) &&
                                                           is_aligned(res_ptr, 16) && is_aligned(res_out_ptr, 16)));
                if (vectorized) {
                    auto kernel = rmsnorm_quant_kernel<scalar_t, true>;
                    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                        static_cast<int>(smem)));
                    kernel<<<static_cast<int>(m), kThreads, smem, stream>>>(
                        x_ptr, w_ptr, res_ptr, res_out_ptr, q_ptr, scale.data_ptr<float>(), k, static_cast<float>(eps),
                        stride_x, stride_res, stride_res_out, stride_q, has_residual);
                } else {
                    auto kernel = rmsnorm_quant_kernel<scalar_t, false>;
                    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                        static_cast<int>(smem)));
                    kernel<<<static_cast<int>(m), kThreads, smem, stream>>>(
                        x_ptr, w_ptr, res_ptr, res_out_ptr, q_ptr, scale.data_ptr<float>(), k, static_cast<float>(eps),
                        stride_x, stride_res, stride_res_out, stride_q, has_residual);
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

}  // namespace nano_fused_quant
