// Scale-only FP8 E4M3FN KV fused quantize + paged scatter write.
//
// Grid=(tokens,kv_heads), block=128. 每 CTA 归约一个 K/V 向量的 absmax，再把缩放后的
// FP32 值钳到 E4M3FN 的有限区间并转换写入。缩放页与 payload 用同一个 (slot,head)
// 索引；NaN/Inf 向量统一写 scale=1、payload=0，score_sum 不贡献，避免污染驱逐排序。
// 调用方的当前 CUDA stream 上异步 launch，extension 构建后支持 CUDA graph capture。

#include "reduce.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp8.h>
#include <torch/types.h>

#include <cmath>
#include <cstdint>

namespace nano_kv_cache {
namespace {

constexpr int kFp8Threads = 128;
constexpr int kFp8MaxPerThread = 8;

static_assert(sizeof(c10::Float8_e4m3fn) == sizeof(__nv_fp8_e4m3),
              "PyTorch and CUDA E4M3FN payloads must share a one-byte ABI");

template <typename scalar_t>
__global__ void store_fp8_kernel(
    const scalar_t* __restrict__ key, const scalar_t* __restrict__ value,
    const int32_t* __restrict__ slots, __nv_fp8_e4m3* __restrict__ k_cache,
    __nv_fp8_e4m3* __restrict__ v_cache, float* __restrict__ k_scales,
    float* __restrict__ v_scales, float* __restrict__ score_sum, int kv_heads,
    int head_dim, int64_t stride_kt, int64_t stride_kh, int64_t stride_vt,
    int64_t stride_vh, int cache_block, float qmin, float qmax, float scale_min,
    float score_eps, bool has_score) {
    __shared__ float scratch[kMaxWarps];
    const int token = blockIdx.x, head = blockIdx.y;
    const int32_t slot = slots[token];
    if (slot == -1) return;

    const scalar_t* k_row = key + int64_t(token) * stride_kt + int64_t(head) * stride_kh;
    const scalar_t* v_row = value + int64_t(token) * stride_vt + int64_t(head) * stride_vh;
    float k_values[kFp8MaxPerThread], v_values[kFp8MaxPerThread];
    float k_amax = 0.f, v_amax = 0.f, k_sumsq = 0.f, v_sumsq = 0.f;
    int count = 0;
#pragma unroll
    for (int d = threadIdx.x; d < head_dim; d += kFp8Threads) {
        const float k = static_cast<float>(k_row[d]);
        const float v = static_cast<float>(v_row[d]);
        k_values[count] = k;
        v_values[count++] = v;
        k_amax = isfinite(k) ? fmaxf(k_amax, fabsf(k)) : HUGE_VALF;
        v_amax = isfinite(v) ? fmaxf(v_amax, fabsf(v)) : HUGE_VALF;
        k_sumsq += k * k;
        v_sumsq += v * v;
    }
    k_amax = block_reduce(k_amax, 0.f, scratch, MaxOp{});
    v_amax = block_reduce(v_amax, 0.f, scratch, MaxOp{});
    const bool k_invalid = !isfinite(k_amax), v_invalid = !isfinite(v_amax);
    const float k_scale = k_invalid ? 1.f : fmaxf(__fdiv_rn(k_amax, qmax), scale_min);
    const float v_scale = v_invalid ? 1.f : fmaxf(__fdiv_rn(v_amax, qmax), scale_min);
    if (has_score && !k_invalid && !v_invalid) {
        k_sumsq = block_reduce(k_sumsq, 0.f, scratch, SumOp{});
        v_sumsq = block_reduce(v_sumsq, 0.f, scratch, SumOp{});
        if (threadIdx.x == 0) atomicAdd(score_sum + slot / cache_block, sqrtf(v_sumsq) / (sqrtf(k_sumsq) + score_eps));
    }
    const int64_t payload = (int64_t(slot) * kv_heads + head) * head_dim;
    int index = 0;
#pragma unroll
    for (int d = threadIdx.x; d < head_dim; d += kFp8Threads, ++index) {
        const float k = k_invalid ? 0.f : fminf(fmaxf(__fdiv_rn(k_values[index], k_scale), qmin), qmax);
        const float v = v_invalid ? 0.f : fminf(fmaxf(__fdiv_rn(v_values[index], v_scale), qmin), qmax);
        k_cache[payload + d] = __nv_fp8_e4m3(k);
        v_cache[payload + d] = __nv_fp8_e4m3(v);
    }
    if (threadIdx.x == 0) {
        k_scales[int64_t(slot) * kv_heads + head] = k_scale;
        v_scales[int64_t(slot) * kv_heads + head] = v_scale;
    }
}

void check_fp8(const at::Tensor& key, const at::Tensor& value, const at::Tensor& slots,
               const at::Tensor& k_cache, const at::Tensor& v_cache, const at::Tensor& k_scales,
               const at::Tensor& v_scales, double qmin, double qmax, double score_eps, double scale_min) {
    TORCH_CHECK(key.is_cuda() && value.is_cuda() && slots.is_cuda() && k_cache.is_cuda() && v_cache.is_cuda() &&
                    k_scales.is_cuda() && v_scales.is_cuda(), "store_fp8 requires CUDA tensors");
    TORCH_CHECK(key.scalar_type() == at::kHalf || key.scalar_type() == at::kBFloat16,
                "store_fp8 key/value must be fp16/bf16");
    TORCH_CHECK(value.scalar_type() == key.scalar_type() && key.sizes() == value.sizes() && key.dim() == 3,
                "store_fp8 key/value must share [tokens,kv_heads,head_dim]");
    TORCH_CHECK(key.stride(2) == 1 && value.stride(2) == 1, "store_fp8 key/value last dimension must be contiguous");
    TORCH_CHECK(k_cache.scalar_type() == c10::ScalarType::Float8_e4m3fn &&
                    v_cache.scalar_type() == c10::ScalarType::Float8_e4m3fn &&
                    k_cache.sizes() == v_cache.sizes() && k_cache.dim() == 4 &&
                    k_cache.size(2) == key.size(1) && k_cache.size(3) == key.size(2) &&
                    k_cache.is_contiguous() && v_cache.is_contiguous(),
                "store_fp8 cache must be contiguous E4M3FN [blocks,block,kv_heads,head_dim]");
    TORCH_CHECK(k_scales.scalar_type() == at::kFloat && v_scales.scalar_type() == at::kFloat &&
                    k_scales.sizes() == k_cache.sizes().slice(0, 3) && v_scales.sizes() == k_cache.sizes().slice(0, 3) &&
                    k_scales.is_contiguous() && v_scales.is_contiguous(), "store_fp8 scales must be contiguous float32 payload.shape[:-1]");
    TORCH_CHECK(slots.scalar_type() == at::kInt && slots.dim() == 1 && slots.numel() == key.size(0),
                "store_fp8 slot_mapping must be int32 [tokens]");
    TORCH_CHECK(std::isfinite(qmin) && std::isfinite(qmax) && qmin < qmax && std::isfinite(score_eps) && score_eps > 0 &&
                    std::isfinite(scale_min) && scale_min > 0, "store_fp8 received invalid quantization constants");
    TORCH_CHECK(key.device() == value.device() && key.device() == slots.device() && key.device() == k_cache.device() &&
                    key.device() == v_cache.device() && key.device() == k_scales.device() && key.device() == v_scales.device(),
                "store_fp8 requires one CUDA device");
}

}  // namespace

/// \brief Quantize FP16/BF16 K/V to E4M3FN paged payload plus FP32 scales.
void store_fp8_cuda(const at::Tensor& key, const at::Tensor& value, const at::Tensor& slots,
                    at::Tensor& k_cache, at::Tensor& v_cache, at::Tensor& k_scales, at::Tensor& v_scales,
                    const c10::optional<at::Tensor>& score_sum, double qmin, double qmax,
                    double score_eps, double scale_min) {
    const at::cuda::CUDAGuard guard(key.device());
    check_fp8(key, value, slots, k_cache, v_cache, k_scales, v_scales, qmin, qmax, score_eps, scale_min);
    TORCH_CHECK(key.size(2) <= kFp8Threads * kFp8MaxPerThread, "store_fp8 head_dim exceeds register limit");
    at::Tensor score;
    if (score_sum.has_value()) {
        score = score_sum.value();
        TORCH_CHECK(score.scalar_type() == at::kFloat && score.dim() == 1 && score.is_contiguous() &&
                        score.numel() == k_cache.size(0) && score.device() == key.device(), "store_fp8 score_sum must be float32 [blocks]");
    }
    if (key.size(0) == 0) return;
    const auto stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_SWITCH(key.scalar_type(), "store_fp8_cuda", AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES([&] {
        store_fp8_kernel<scalar_t><<<dim3(key.size(0), key.size(1)), kFp8Threads, 0, stream>>>(
            key.data_ptr<scalar_t>(), value.data_ptr<scalar_t>(), slots.data_ptr<int32_t>(),
            reinterpret_cast<__nv_fp8_e4m3*>(k_cache.data_ptr<c10::Float8_e4m3fn>()),
            reinterpret_cast<__nv_fp8_e4m3*>(v_cache.data_ptr<c10::Float8_e4m3fn>()), k_scales.data_ptr<float>(),
            v_scales.data_ptr<float>(), score_sum.has_value() ? score.data_ptr<float>() : nullptr,
            key.size(1), key.size(2), key.stride(0), key.stride(1), value.stride(0), value.stride(1), k_cache.size(1),
            qmin, qmax, scale_min, score_eps, score_sum.has_value());
    }));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace nano_kv_cache
