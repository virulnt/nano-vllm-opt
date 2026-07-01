// scale-only FP8 E4M3FN KV 融合量化与分页 scatter 写入。
//
// 这是本仓的原生 CUDA 实现；它与 PyTorch/Triton oracle 只共享量化契约，不复用其 kernel。
// 仅服务显式选择的 CUDA backend：不支持的 device、dtype、shape、layout 或量化常量由
// TORCH_CHECK 拒绝，绝不切换到另一 backend。
//
// grid=(tokens,kv_heads)。head_dim 是 64 的倍数时，一个 32-thread warp 负责一个
// (token, kv_head)，每 lane 连续认领 head_dim/32 个元素；输入与 FP8 payload 的访问宽度
// 由 lane_vector.cuh 按运行期实际地址对齐自选（1~16 byte），不按元素数推断。absmax 与
// 可选 sumsq 归约仅用 warp shuffle，没有 shared scratch 或 __syncthreads。其余形状
// （包括 head_dim=17）走同数学语义的 128-thread scalar 分支以覆盖尾元素，并非 backend
// fallback。缩放页与 payload 使用同一 (slot,head) 索引；含 NaN/Inf 的向量统一写
// scale=1、payload=0，score 条目贡献为零，避免污染驱逐排序。launch 异步使用调用方当前
// CUDA stream；extension 构建后支持 CUDA graph capture。

#include "lane_vector.cuh"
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

constexpr int kFp8WarpThreads = 32;
constexpr int kFp8MaxPerWarpLane = 32;

// warp 路径。max 与顺序无关，因此该映射保持 FP32 缩放页不变；FP8 payload 仍按既有 ULP
// 契约判定，score_sum 则继续容忍浮点归约与 atomic 的次序差异。
template <typename scalar_t, bool IsFirstLayer>
__global__ void store_fp8_warp_kernel(const scalar_t *__restrict__ key, const scalar_t *__restrict__ value,
                                      const int32_t *__restrict__ slots, __nv_fp8_e4m3 *__restrict__ k_cache,
                                      __nv_fp8_e4m3 *__restrict__ v_cache, float *__restrict__ k_scales,
                                      float *__restrict__ v_scales, float *__restrict__ score_sum, int kv_heads,
                                      int head_dim, int64_t stride_kt, int64_t stride_kh, int64_t stride_vt,
                                      int64_t stride_vh, float qmin, float qmax, float scale_min, float score_eps,
                                      bool has_score) {
    const int token = blockIdx.x, head = blockIdx.y, lane = threadIdx.x;
    const int32_t slot = slots[token];
    if (slot == -1) return;
    const int count = head_dim / kFp8WarpThreads;
    const scalar_t *k_row = key + int64_t(token) * stride_kt + int64_t(head) * stride_kh;
    const scalar_t *v_row = value + int64_t(token) * stride_vt + int64_t(head) * stride_vh;
    const int offset = lane * count;
    // (count,) 只前 count 项有效
    alignas(16) scalar_t k_values[kFp8MaxPerWarpLane], v_values[kFp8MaxPerWarpLane];
    copy_lane_vector<scalar_t>(k_values, k_row + offset, count);
    copy_lane_vector<scalar_t>(v_values, v_row + offset, count);
    float k_amax = 0.f, v_amax = 0.f, k_sumsq = 0.f, v_sumsq = 0.f;
#pragma unroll
    for (int i = 0; i < kFp8MaxPerWarpLane; ++i) {
        if (i < count) {
            const float k = static_cast<float>(k_values[i]), v = static_cast<float>(v_values[i]);
            k_amax = isfinite(k) ? fmaxf(k_amax, fabsf(k)) : HUGE_VALF;
            v_amax = isfinite(v) ? fmaxf(v_amax, fabsf(v)) : HUGE_VALF;
            k_sumsq += k * k;
            v_sumsq += v * v;
        }
    }
    k_amax = warp_reduce(k_amax, MaxOp{});
    v_amax = warp_reduce(v_amax, MaxOp{});
    const bool k_invalid = !isfinite(k_amax), v_invalid = !isfinite(v_amax);
    const float k_scale = k_invalid ? 1.f : fmaxf(__fdiv_rn(k_amax, qmax), scale_min);
    const float v_scale = v_invalid ? 1.f : fmaxf(__fdiv_rn(v_amax, qmax), scale_min);
    if (has_score) {
        float score = 0.0f;
        if (!k_invalid && !v_invalid) {
            k_sumsq = 0.0f;
            v_sumsq = 0.0f;
#pragma unroll
            for (int i = 0; i < kFp8MaxPerWarpLane; ++i) {
                if (i < count) {
                    const float k_scaled = k_amax > 0.0f ? static_cast<float>(k_values[i]) / k_amax : 0.0f;
                    const float v_scaled = v_amax > 0.0f ? static_cast<float>(v_values[i]) / v_amax : 0.0f;
                    k_sumsq += k_scaled * k_scaled;
                    v_sumsq += v_scaled * v_scaled;
                }
            }
            k_sumsq = warp_reduce(k_sumsq, SumOp{});
            v_sumsq = warp_reduce(v_sumsq, SumOp{});
            score = score_ratio(k_amax, v_amax, sqrtf(k_sumsq), sqrtf(v_sumsq), score_eps);
        }
        if (lane == 0) {
            const int64_t score_index = int64_t(slot) * kv_heads + head;
            if constexpr (IsFirstLayer) {
                score_sum[score_index] = score;
            } else {
                atomic_add_score(score_sum + score_index, score);
            }
        }
    }
    // (count,) 只前 count 项有效
    alignas(16) __nv_fp8_e4m3 k_out[kFp8MaxPerWarpLane], v_out[kFp8MaxPerWarpLane];
#pragma unroll
    for (int i = 0; i < kFp8MaxPerWarpLane; ++i) {
        if (i < count) {
            const float k =
                k_invalid ? 0.f : fminf(fmaxf(__fdiv_rn(static_cast<float>(k_values[i]), k_scale), qmin), qmax);
            const float v =
                v_invalid ? 0.f : fminf(fmaxf(__fdiv_rn(static_cast<float>(v_values[i]), v_scale), qmin), qmax);
            k_out[i] = __nv_fp8_e4m3(k);
            v_out[i] = __nv_fp8_e4m3(v);
        }
    }
    const int64_t payload = (int64_t(slot) * kv_heads + head) * head_dim + offset;
    copy_lane_vector<__nv_fp8_e4m3>(k_cache + payload, k_out, count);
    copy_lane_vector<__nv_fp8_e4m3>(v_cache + payload, v_out, count);
    if (lane == 0) {
        k_scales[int64_t(slot) * kv_heads + head] = k_scale;
        v_scales[int64_t(slot) * kv_heads + head] = v_scale;
    }
}

// 标量路径：为无法均分到 lane 的维度保留改造前的尾部安全映射。
template <typename scalar_t, bool IsFirstLayer>
__global__ void store_fp8_scalar_kernel(const scalar_t *__restrict__ key, const scalar_t *__restrict__ value,
                                        const int32_t *__restrict__ slots, __nv_fp8_e4m3 *__restrict__ k_cache,
                                        __nv_fp8_e4m3 *__restrict__ v_cache, float *__restrict__ k_scales,
                                        float *__restrict__ v_scales, float *__restrict__ score_sum, int kv_heads,
                                        int head_dim, int64_t stride_kt, int64_t stride_kh, int64_t stride_vt,
                                        int64_t stride_vh, float qmin, float qmax, float scale_min, float score_eps,
                                        bool has_score) {
    __shared__ float scratch[kMaxWarps];
    const int token = blockIdx.x, head = blockIdx.y;
    const int32_t slot = slots[token];
    if (slot == -1) return;
    const scalar_t *k_row = key + int64_t(token) * stride_kt + int64_t(head) * stride_kh;
    const scalar_t *v_row = value + int64_t(token) * stride_vt + int64_t(head) * stride_vh;
    float k_values[kFp8MaxPerThread], v_values[kFp8MaxPerThread];
    float k_amax = 0.f, v_amax = 0.f, k_sumsq = 0.f, v_sumsq = 0.f;
    int count = 0;
#pragma unroll
    for (int d = threadIdx.x; d < head_dim; d += kFp8Threads) {
        const float k = static_cast<float>(k_row[d]), v = static_cast<float>(v_row[d]);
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
    if (has_score) {
        float score = 0.0f;
        if (!k_invalid && !v_invalid) {
            k_sumsq = 0.0f;
            v_sumsq = 0.0f;
#pragma unroll
            for (int i = 0; i < kFp8MaxPerThread; ++i) {
                if (i < count) {
                    const float k_scaled = k_amax > 0.0f ? k_values[i] / k_amax : 0.0f;
                    const float v_scaled = v_amax > 0.0f ? v_values[i] / v_amax : 0.0f;
                    k_sumsq += k_scaled * k_scaled;
                    v_sumsq += v_scaled * v_scaled;
                }
            }
            k_sumsq = block_reduce(k_sumsq, 0.f, scratch, SumOp{});
            v_sumsq = block_reduce(v_sumsq, 0.f, scratch, SumOp{});
            score = score_ratio(k_amax, v_amax, sqrtf(k_sumsq), sqrtf(v_sumsq), score_eps);
        }
        if (threadIdx.x == 0) {
            const int64_t score_index = int64_t(slot) * kv_heads + head;
            if constexpr (IsFirstLayer) {
                score_sum[score_index] = score;
            } else {
                atomic_add_score(score_sum + score_index, score);
            }
        }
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

void check_fp8(const at::Tensor &key, const at::Tensor &value, const at::Tensor &slots, const at::Tensor &k_cache,
               const at::Tensor &v_cache, const at::Tensor &k_scales, const at::Tensor &v_scales, double qmin,
               double qmax, double score_eps, double scale_min) {
    TORCH_CHECK(key.is_cuda() && value.is_cuda() && slots.is_cuda() && k_cache.is_cuda() && v_cache.is_cuda() &&
                    k_scales.is_cuda() && v_scales.is_cuda(),
                "store_fp8 requires CUDA tensors");
    TORCH_CHECK(key.scalar_type() == at::kHalf || key.scalar_type() == at::kBFloat16,
                "store_fp8 key/value must be fp16/bf16");
    TORCH_CHECK(value.scalar_type() == key.scalar_type() && key.sizes() == value.sizes() && key.dim() == 3,
                "store_fp8 key/value must share [tokens,kv_heads,head_dim]");
    TORCH_CHECK(key.stride(2) == 1 && value.stride(2) == 1, "store_fp8 key/value last dimension must be contiguous");
    TORCH_CHECK(k_cache.scalar_type() == c10::ScalarType::Float8_e4m3fn &&
                    v_cache.scalar_type() == c10::ScalarType::Float8_e4m3fn && k_cache.sizes() == v_cache.sizes() &&
                    k_cache.dim() == 4 && k_cache.size(2) == key.size(1) && k_cache.size(3) == key.size(2) &&
                    k_cache.is_contiguous() && v_cache.is_contiguous(),
                "store_fp8 cache must be contiguous E4M3FN [blocks,block,kv_heads,head_dim]");
    TORCH_CHECK(k_scales.scalar_type() == at::kFloat && v_scales.scalar_type() == at::kFloat &&
                    k_scales.sizes() == k_cache.sizes().slice(0, 3) &&
                    v_scales.sizes() == k_cache.sizes().slice(0, 3) && k_scales.is_contiguous() &&
                    v_scales.is_contiguous(),
                "store_fp8 scales must be contiguous float32 payload.shape[:-1]");
    TORCH_CHECK(slots.scalar_type() == at::kInt && slots.dim() == 1 && slots.numel() == key.size(0),
                "store_fp8 slot_mapping must be int32 [tokens]");
    TORCH_CHECK(std::isfinite(qmin) && std::isfinite(qmax) && qmin < qmax && std::isfinite(score_eps) &&
                    score_eps > 0 && std::isfinite(scale_min) && scale_min > 0,
                "store_fp8 received invalid quantization constants");
    TORCH_CHECK(key.device() == value.device() && key.device() == slots.device() && key.device() == k_cache.device() &&
                    key.device() == v_cache.device() && key.device() == k_scales.device() &&
                    key.device() == v_scales.device(),
                "store_fp8 requires one CUDA device");
}

}  // namespace

/// \brief 将 FP16/BF16 K/V 量化并 scatter 到 scale-only E4M3FN 分页存储。
/// \param key/value 是末维连续的 CUDA [tokens,kv_heads,head_dim]。
/// \param slots 是 CUDA int32 [tokens]；-1 不修改对应的 payload、scale 与 score。
/// \param k_cache/v_cache 是连续 E4M3FN [blocks,block,kv_heads,head_dim]，原地修改。
/// \param k_scales/v_scales 是连续 FP32 payload.shape[:-1]，按相同 payload slot 原地修改。
/// \param score_sum 是可选连续 FP32 [blocks,block,kv_heads]；layer 0 覆盖、后续层累加。
///     qmin/qmax/score_eps/scale_min 是由共享量化契约传入的有限 host 常量。
/// \throws device、dtype、shape、stride、同卡或寄存器上限契约不合法时由 TORCH_CHECK 报错。
/// launch 使用调用方当前 CUDA stream、没有 host 同步，且可被 CUDA graph 捕获。
void store_fp8_cuda(const at::Tensor &key, const at::Tensor &value, const at::Tensor &slots, at::Tensor &k_cache,
                    at::Tensor &v_cache, at::Tensor &k_scales, at::Tensor &v_scales,
                    const c10::optional<at::Tensor> &score_sum, double qmin, double qmax, double score_eps,
                    double scale_min, bool is_first_layer) {
    const at::cuda::CUDAGuard guard(key.device());
    check_fp8(key, value, slots, k_cache, v_cache, k_scales, v_scales, qmin, qmax, score_eps, scale_min);
    TORCH_CHECK(key.size(2) <= kFp8Threads * kFp8MaxPerThread, "store_fp8 head_dim exceeds register limit");
    at::Tensor score;
    if (score_sum.has_value()) {
        score = score_sum.value();
        TORCH_CHECK(score.scalar_type() == at::kFloat && score.dim() == 3 && score.is_contiguous() &&
                        score.size(0) == k_cache.size(0) && score.size(1) == k_cache.size(1) &&
                        score.size(2) == k_cache.size(2) && score.device() == key.device(),
                    "store_fp8 score_sum must be contiguous float32 [blocks,block,kv_heads]");
    }
    if (key.size(0) == 0) return;
    const auto stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_SWITCH(
        key.scalar_type(), "store_fp8_cuda", AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES([&] {
            const auto grid = dim3(key.size(0), key.size(1));
            auto *k_payload = reinterpret_cast<__nv_fp8_e4m3 *>(k_cache.data_ptr<c10::Float8_e4m3fn>());
            auto *v_payload = reinterpret_cast<__nv_fp8_e4m3 *>(v_cache.data_ptr<c10::Float8_e4m3fn>());
            // 与 store_int8.cu 同一套推导：把所有会加进 lane 读/写地址的量按字节或起来，末尾
            // 零位数即全 grid 公共的对齐位数；不满足级联所需宽度就整体改走 scalar kernel。
            const int count = static_cast<int>(key.size(2)) / kFp8WarpThreads;
            const auto elem = static_cast<uintptr_t>(sizeof(scalar_t));
            const int load_bytes = lane_vector_bytes(
                reinterpret_cast<uintptr_t>(key.data_ptr<scalar_t>()) |
                reinterpret_cast<uintptr_t>(value.data_ptr<scalar_t>()) | elem * static_cast<uintptr_t>(key.stride(0)) |
                elem * static_cast<uintptr_t>(key.stride(1)) | elem * static_cast<uintptr_t>(value.stride(0)) |
                elem * static_cast<uintptr_t>(value.stride(1)) | elem * static_cast<uintptr_t>(count));
            const int store_bytes =
                lane_vector_bytes(reinterpret_cast<uintptr_t>(k_payload) | reinterpret_cast<uintptr_t>(v_payload) |
                                  static_cast<uintptr_t>(key.size(2)) | static_cast<uintptr_t>(count));
            const bool use_warp_vector_path =
                key.size(2) % kFp8WarpThreads == 0 && count >= 2 && (count & (count - 1)) == 0 &&
                load_bytes >= lane_vector_required_bytes(count, static_cast<int>(sizeof(scalar_t))) &&
                store_bytes >= lane_vector_required_bytes(count, 1);
            auto launch_warp = [&](auto first_layer_tag) {
                constexpr bool kIsFirstLayer = decltype(first_layer_tag)::value;
                store_fp8_warp_kernel<scalar_t, kIsFirstLayer><<<grid, kFp8WarpThreads, 0, stream>>>(
                    key.data_ptr<scalar_t>(), value.data_ptr<scalar_t>(), slots.data_ptr<int32_t>(), k_payload,
                    v_payload, k_scales.data_ptr<float>(), v_scales.data_ptr<float>(),
                    score_sum.has_value() ? score.data_ptr<float>() : nullptr, key.size(1), key.size(2), key.stride(0),
                    key.stride(1), value.stride(0), value.stride(1), qmin, qmax, scale_min, score_eps,
                    score_sum.has_value());
            };
            auto launch_scalar = [&](auto first_layer_tag) {
                constexpr bool kIsFirstLayer = decltype(first_layer_tag)::value;
                store_fp8_scalar_kernel<scalar_t, kIsFirstLayer><<<grid, kFp8Threads, 0, stream>>>(
                    key.data_ptr<scalar_t>(), value.data_ptr<scalar_t>(), slots.data_ptr<int32_t>(), k_payload,
                    v_payload, k_scales.data_ptr<float>(), v_scales.data_ptr<float>(),
                    score_sum.has_value() ? score.data_ptr<float>() : nullptr, key.size(1), key.size(2), key.stride(0),
                    key.stride(1), value.stride(0), value.stride(1), qmin, qmax, scale_min, score_eps,
                    score_sum.has_value());
            };
            if (use_warp_vector_path) {
                is_first_layer ? launch_warp(std::true_type{}) : launch_warp(std::false_type{});
            } else {
                is_first_layer ? launch_scalar(std::true_type{}) : launch_scalar(std::false_type{});
            }
        }));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace nano_kv_cache
