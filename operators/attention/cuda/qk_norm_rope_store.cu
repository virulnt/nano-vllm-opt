// Qwen3-4B decode 融合 Q/K RMSNorm、NeoX RoPE 与 scale-only INT8/FP8 分页 KV 写入。
// 每 token 5 个 CTA、每 CTA 8 个 warp：logical head 0..31 原地写回 Q，32..39 写对应 K/V；slot=-1 仅跳过 KV 与 scale。
// FP32 归约和 Python 传入的量化边界决定数值口径；仅接受 sm_89、tp=1、32/8/128 head 配置、block_size=16、无 bias 的 FP16/BF16 QKV。

// score_ratio / atomic_add_score / block_reduce 与 KV store kernel 共用同一实现，通过 include path 指向 operators/kv/cuda。
#include "kv_quant_policy.cuh"
#include "reduce.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp8.h>
#include <torch/extension.h>
#include <torch/types.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

namespace nano_attention_preprocess {
namespace {

using nano_kv_cache::atomic_add_score;
using nano_kv_cache::block_reduce;
using nano_kv_cache::kMaxWarps;
using nano_kv_cache::kWarpSize;
using nano_kv_cache::MaxOp;
using nano_kv_cache::score_ratio;
using nano_kv_cache::SumOp;
using nano_kv_cache::warp_reduce;

constexpr int kHeadDim = 128;
constexpr int kNumQHeads = 32;
constexpr int kNumKvHeads = 8;
constexpr int kQSize = kNumQHeads * kHeadDim;
constexpr int kKvSize = kNumKvHeads * kHeadDim;
constexpr int kQkvWidth = kQSize + 2 * kKvSize;
constexpr int kBlockSize = 16;
constexpr int kWarpsPerBlock = 8;
constexpr int kThreads = kWarpsPerBlock * kWarpSize;
constexpr int kHeadGroups = (kNumQHeads + kNumKvHeads) / kWarpsPerBlock;
constexpr int kValuesPerLane = kHeadDim / kWarpSize;

static_assert(sizeof(c10::Float8_e4m3fn) == sizeof(__nv_fp8_e4m3),
              "PyTorch and CUDA E4M3FN payloads must share a one-byte ABI");

template <typename T>
struct TypeTag {
    using type = T;
};

template <typename payload_t>
__device__ __forceinline__ payload_t quantize_payload(float value, float scale, float qmin, float qmax, bool invalid);
template <typename payload_t>
__device__ __forceinline__ float payload_scale(float absmax, float qmax, float scale_min, bool invalid);

template <>
__device__ __forceinline__ int8_t quantize_payload<int8_t>(float value, float scale, float qmin, float qmax,
                                                           bool invalid) {
    return nano_kv_cache::KVInt8Policy::quantize(value, scale, qmin, qmax, invalid);
}
template <>
__device__ __forceinline__ float payload_scale<int8_t>(float absmax, float qmax, float scale_min, bool invalid) {
    return nano_kv_cache::KVInt8Policy::scale(absmax, qmax, scale_min, invalid);
}

template <>
__device__ __forceinline__ __nv_fp8_e4m3 quantize_payload<__nv_fp8_e4m3>(float value, float scale, float qmin,
                                                                         float qmax, bool invalid) {
    return nano_kv_cache::KVFp8Policy::quantize(value, scale, qmin, qmax, invalid);
}
template <>
__device__ __forceinline__ float payload_scale<__nv_fp8_e4m3>(float absmax, float qmax, float scale_min, bool invalid) {
    return nano_kv_cache::KVFp8Policy::scale(absmax, qmax, scale_min, invalid);
}

/// QK decode preprocessing v1：一个 warp 负责一个 Q 或 KV head，lane 连续持有 4 个元素。
/// 每 CTA 先把同一 token 的 FP32 cos/sin 行搬进 shared；之后所有 norm、RoPE、量化
/// 归约均为 warp-local。两次 scalar_t 往返固定生产舍入边界，K/V 不物化中间 tensor。
template <typename scalar_t, typename payload_t, bool HasScore, bool IsFirstLayer>
__global__ void fused_qk_norm_rope_quant_store_kernel(
    scalar_t *__restrict__ qkv, const int64_t *__restrict__ positions, const scalar_t *__restrict__ q_weight,
    const scalar_t *__restrict__ k_weight, float eps, const float *__restrict__ cos_sin_cache,
    const int32_t *__restrict__ slots, payload_t *__restrict__ k_cache, payload_t *__restrict__ v_cache,
    float *__restrict__ k_scales, float *__restrict__ v_scales, float *__restrict__ score_sum, float qmin, float qmax,
    float scale_min, float score_eps) {
    __shared__ float cos_sin[kHeadDim];         // (head_dim,) = (cos[64], sin[64])
    __shared__ scalar_t norm_weight[kHeadDim];  // CTA 内 8 个同类 head 复用 Q 或 K weight

    const int token = blockIdx.x / kHeadGroups;
    const int head_group = blockIdx.x % kHeadGroups;
    const int warp = threadIdx.x / kWarpSize;
    const int lane = threadIdx.x % kWarpSize;
    const int logical_head = head_group * kWarpsPerBlock + warp;

    // 阶段 1: CTA 共用同一 position，把 512 B 预计算 RoPE 行搬到 shared。
    if (threadIdx.x < kHeadDim / 4) {
        const int64_t position = positions[token];
        reinterpret_cast<float4 *>(cos_sin)[threadIdx.x] =
            reinterpret_cast<const float4 *>(cos_sin_cache + position * kHeadDim)[threadIdx.x];
    }
    if (threadIdx.x < kHeadDim) {
        norm_weight[threadIdx.x] = (head_group < kHeadGroups - 1 ? q_weight : k_weight)[threadIdx.x];
    }
    __syncthreads();  // 保护 cos/sin 与 norm weight producer 到全部 head warp 的可见性。

    const int element = lane * kValuesPerLane;
    const int64_t token_base = static_cast<int64_t>(token) * kQkvWidth;

    if (logical_head < kNumQHeads) {
        // 阶段 2Q: FP32 RMS 归约后乘 weight，再舍回模型 dtype；该舍回值参与 RoPE。
        const int64_t head_base = token_base + logical_head * kHeadDim;
        float raw[kValuesPerLane];
        float local_sumsq = 0.0f;
#pragma unroll
        for (int i = 0; i < kValuesPerLane; ++i) {
            raw[i] = static_cast<float>(qkv[head_base + element + i]);
            local_sumsq += raw[i] * raw[i];
        }
        const float sumsq = warp_reduce(local_sumsq, SumOp{});
        const float rstd = rsqrtf(sumsq / static_cast<float>(kHeadDim) + eps);
        float norm[kValuesPerLane];
#pragma unroll
        for (int i = 0; i < kValuesPerLane; ++i) {
            const scalar_t rounded =
                static_cast<scalar_t>(raw[i] * rstd * static_cast<float>(norm_weight[element + i]));
            norm[i] = static_cast<float>(rounded);
        }

        // 阶段 3Q: lane^16 交换 NeoX 半区配对值，FP32 旋转后第二次舍回并原地写 Q。
#pragma unroll
        for (int i = 0; i < kValuesPerLane; ++i) {
            const float paired = __shfl_xor_sync(0xffffffffu, norm[i], 16);
            const int frequency = (element + i) & 63;
            const float cosine = cos_sin[frequency];
            const float sine = cos_sin[64 + frequency];
            const float rotated = lane < 16 ? norm[i] * cosine - paired * sine : norm[i] * cosine + paired * sine;
            qkv[head_base + element + i] = static_cast<scalar_t>(rotated);
        }
        return;
    }

    const int kv_head = logical_head - kNumQHeads;
    const int32_t slot = slots[token];
    if (slot == -1) return;

    // 阶段 2KV: K 做同一 RMSNorm/RoPE；V 保持 projection 的模型 dtype 原值。
    const int64_t k_base = token_base + kQSize + kv_head * kHeadDim;
    const int64_t v_base = token_base + kQSize + kKvSize + kv_head * kHeadDim;
    float k_raw[kValuesPerLane];
    scalar_t v_values[kValuesPerLane];
    float local_sumsq = 0.0f;
#pragma unroll
    for (int i = 0; i < kValuesPerLane; ++i) {
        k_raw[i] = static_cast<float>(qkv[k_base + element + i]);
        v_values[i] = qkv[v_base + element + i];
        local_sumsq += k_raw[i] * k_raw[i];
    }
    const float sumsq = warp_reduce(local_sumsq, SumOp{});
    const float rstd = rsqrtf(sumsq / static_cast<float>(kHeadDim) + eps);
    float k_norm[kValuesPerLane];
#pragma unroll
    for (int i = 0; i < kValuesPerLane; ++i) {
        const scalar_t rounded = static_cast<scalar_t>(k_raw[i] * rstd * static_cast<float>(norm_weight[element + i]));
        k_norm[i] = static_cast<float>(rounded);
    }

    scalar_t k_values[kValuesPerLane];
    float k_absmax = 0.0f;
    float v_absmax = 0.0f;
#pragma unroll
    for (int i = 0; i < kValuesPerLane; ++i) {
        const float paired = __shfl_xor_sync(0xffffffffu, k_norm[i], 16);
        const int frequency = (element + i) & 63;
        const float cosine = cos_sin[frequency];
        const float sine = cos_sin[64 + frequency];
        const float rotated = lane < 16 ? k_norm[i] * cosine - paired * sine : k_norm[i] * cosine + paired * sine;
        k_values[i] = static_cast<scalar_t>(rotated);
        const float key = static_cast<float>(k_values[i]);
        const float value = static_cast<float>(v_values[i]);
        k_absmax = isfinite(key) ? fmaxf(k_absmax, fabsf(key)) : HUGE_VALF;
        v_absmax = isfinite(value) ? fmaxf(v_absmax, fabsf(value)) : HUGE_VALF;
    }

    // 阶段 3KV: K/V 独立归约 scale；任一侧 nonfinite 只清零该侧，不互相污染。
    k_absmax = warp_reduce(k_absmax, MaxOp{});
    v_absmax = warp_reduce(v_absmax, MaxOp{});
    const bool k_invalid = !isfinite(k_absmax);
    const bool v_invalid = !isfinite(v_absmax);
    const float k_scale = payload_scale<payload_t>(k_absmax, qmax, scale_min, k_invalid);
    const float v_scale = payload_scale<payload_t>(v_absmax, qmax, scale_min, v_invalid);

    // 阶段 4KV: score 消费量化前、第二次舍回后的 K 与原始 V；无效任一侧贡献 0。
    if constexpr (HasScore) {
        float score = 0.0f;
        if (!k_invalid && !v_invalid) {
            float k_sumsq = 0.0f;
            float v_sumsq = 0.0f;
#pragma unroll
            for (int i = 0; i < kValuesPerLane; ++i) {
                const float key_scaled = k_absmax > 0.0f ? static_cast<float>(k_values[i]) / k_absmax : 0.0f;
                const float value_scaled = v_absmax > 0.0f ? static_cast<float>(v_values[i]) / v_absmax : 0.0f;
                k_sumsq += key_scaled * key_scaled;
                v_sumsq += value_scaled * value_scaled;
            }
            k_sumsq = warp_reduce(k_sumsq, SumOp{});
            v_sumsq = warp_reduce(v_sumsq, SumOp{});
            score = score_ratio(k_absmax, v_absmax, sqrtf(k_sumsq), sqrtf(v_sumsq), score_eps);
        }
        if (lane == 0) {
            const int64_t score_index = static_cast<int64_t>(slot) * kNumKvHeads + kv_head;
            if constexpr (IsFirstLayer) {
                score_sum[score_index] = score;
            } else {
                atomic_add_score(score_sum + score_index, score);
            }
        }
    }

    // 阶段 5KV: 按 payload 格式量化并写物理 slot，不触碰 block table。
    const int64_t payload_base = (static_cast<int64_t>(slot) * kNumKvHeads + kv_head) * kHeadDim + element;
#pragma unroll
    for (int i = 0; i < kValuesPerLane; ++i) {
        k_cache[payload_base + i] =
            quantize_payload<payload_t>(static_cast<float>(k_values[i]), k_scale, qmin, qmax, k_invalid);
        v_cache[payload_base + i] =
            quantize_payload<payload_t>(static_cast<float>(v_values[i]), v_scale, qmin, qmax, v_invalid);
    }
    if (lane == 0) {
        const int64_t scale_index = static_cast<int64_t>(slot) * kNumKvHeads + kv_head;
        k_scales[scale_index] = k_scale;
        v_scales[scale_index] = v_scale;
    }
}

void check_same_device(const at::Tensor &reference, const at::Tensor &tensor, const char *name) {
    TORCH_CHECK(tensor.is_cuda() && tensor.device() == reference.device(), name, " 必须与 qkv 位于同一 CUDA device");
}

}  // namespace

/// \brief 融合 Qwen3 decode Q/K RMSNorm、NeoX RoPE 与 scale-only INT8/FP8 KV scatter。
/// \param qkv 连续 CUDA FP16/BF16 [M,6144]；Q 段原地改写，K/V 段保持不变。
/// \param positions 连续 CUDA int64 [M]；索引 FP32 [max_position,1,128] cos_sin_cache。
/// \param q_weight/k_weight 连续、与 qkv 同 dtype/device 的 [128]。
/// \param slots 连续 CUDA int32 [M]；-1 仅屏蔽该 token 的 cache/scale 写入。
/// \param k_cache/v_cache 连续同 dtype INT8/E4M3FN [blocks,16,8,128]，原地写入。
/// \param k_scales/v_scales 连续 FP32 [blocks,16,8]，与 payload 同 slot 生命周期。
/// \param score_sum 可选连续 FP32 [blocks,16,8]；layer 0 覆盖，后续层累加。
/// \return 与 qkv 共享 storage 的 [M,32,128] Q view。
/// \throws 非 sm_89、非冻结 geometry/dtype/layout/device 或非法量化常量时 TORCH_CHECK。
/// 当前 stream 异步 launch；M=0 不 launch；无 host tensor 读取或动态 workspace，可 graph capture。
at::Tensor fused_qk_norm_rope_quant_store_cuda(at::Tensor &qkv, const at::Tensor &positions, const at::Tensor &q_weight,
                                               const at::Tensor &k_weight, double eps, const at::Tensor &cos_sin_cache,
                                               const at::Tensor &slots, at::Tensor &k_cache, at::Tensor &v_cache,
                                               at::Tensor &k_scales, at::Tensor &v_scales,
                                               const c10::optional<at::Tensor> &score_sum, double qmin, double qmax,
                                               double scale_min, double score_eps, bool is_first_layer) {
    TORCH_CHECK(qkv.is_cuda(), "qkv 必须在 CUDA 上");
    const at::cuda::CUDAGuard guard(qkv.device());
    const auto *properties = at::cuda::getDeviceProperties(qkv.get_device());
    TORCH_CHECK(properties->major == 8 && properties->minor == 9, "fused QK preprocess v1 只支持 sm_89，当前 sm_",
                properties->major, properties->minor);
    TORCH_CHECK(qkv.scalar_type() == at::kHalf || qkv.scalar_type() == at::kBFloat16, "qkv 必须为 FP16 或 BF16");
    TORCH_CHECK(qkv.dim() == 2 && qkv.size(1) == kQkvWidth && qkv.is_contiguous(), "qkv 必须为连续 [M,6144]");
    const int64_t tokens = qkv.size(0);

    check_same_device(qkv, positions, "positions");
    check_same_device(qkv, q_weight, "q_weight");
    check_same_device(qkv, k_weight, "k_weight");
    check_same_device(qkv, cos_sin_cache, "cos_sin_cache");
    check_same_device(qkv, slots, "slot_mapping");
    check_same_device(qkv, k_cache, "k_cache");
    check_same_device(qkv, v_cache, "v_cache");
    check_same_device(qkv, k_scales, "k_scales");
    check_same_device(qkv, v_scales, "v_scales");
    if (score_sum.has_value()) check_same_device(qkv, score_sum.value(), "score_sum");

    TORCH_CHECK(positions.scalar_type() == at::kLong && positions.dim() == 1 && positions.numel() == tokens &&
                    positions.is_contiguous(),
                "positions 必须为连续 int64 [M]");
    TORCH_CHECK(slots.scalar_type() == at::kInt && slots.dim() == 1 && slots.numel() == tokens && slots.is_contiguous(),
                "slot_mapping 必须为连续 int32 [M]");
    TORCH_CHECK(q_weight.scalar_type() == qkv.scalar_type() && q_weight.dim() == 1 && q_weight.numel() == kHeadDim &&
                    q_weight.is_contiguous(),
                "q_weight 必须为与 qkv 同 dtype 的连续 [128]");
    TORCH_CHECK(k_weight.scalar_type() == qkv.scalar_type() && k_weight.dim() == 1 && k_weight.numel() == kHeadDim &&
                    k_weight.is_contiguous(),
                "k_weight 必须为与 qkv 同 dtype 的连续 [128]");
    TORCH_CHECK(cos_sin_cache.scalar_type() == at::kFloat && cos_sin_cache.dim() == 3 && cos_sin_cache.size(1) == 1 &&
                    cos_sin_cache.size(2) == kHeadDim && cos_sin_cache.is_contiguous(),
                "cos_sin_cache 必须为连续 FP32 [max_position,1,128]");
    const bool is_int8 = k_cache.scalar_type() == at::kChar;
    const bool is_fp8 = k_cache.scalar_type() == c10::ScalarType::Float8_e4m3fn;
    TORCH_CHECK((is_int8 || is_fp8) && v_cache.scalar_type() == k_cache.scalar_type() && k_cache.dim() == 4 &&
                    k_cache.sizes() == v_cache.sizes() && k_cache.size(1) == kBlockSize &&
                    k_cache.size(2) == kNumKvHeads && k_cache.size(3) == kHeadDim && k_cache.is_contiguous() &&
                    v_cache.is_contiguous(),
                "量化 cache 必须为连续同 dtype [blocks,16,8,128] INT8/E4M3FN");
    TORCH_CHECK(k_scales.scalar_type() == at::kFloat && v_scales.scalar_type() == at::kFloat && k_scales.dim() == 3 &&
                    k_scales.sizes() == v_scales.sizes() && k_scales.size(0) == k_cache.size(0) &&
                    k_scales.size(1) == kBlockSize && k_scales.size(2) == kNumKvHeads && k_scales.is_contiguous() &&
                    v_scales.is_contiguous(),
                "scale cache 必须为连续 FP32 [blocks,16,8]");
    TORCH_CHECK(std::isfinite(eps) && eps > 0.0, "eps 必须为正有限数");
    TORCH_CHECK(std::isfinite(qmin) && std::isfinite(qmax) && qmin < qmax, "qmin/qmax 必须有限且 qmin < qmax");
    TORCH_CHECK(std::isfinite(scale_min) && scale_min > 0.0, "scale_min 必须为正有限数");
    at::Tensor score;
    if (score_sum.has_value()) {
        // score_eps 只在分数页存在时进入 kernel；主线写入固定传 0，不能因此拒绝。
        TORCH_CHECK(std::isfinite(score_eps) && score_eps > 0.0, "score_eps 必须为正有限数");
        score = score_sum.value();
        TORCH_CHECK(score.scalar_type() == at::kFloat && score.dim() == 3 && score.sizes() == k_scales.sizes() &&
                        score.is_contiguous(),
                    "score_sum 必须为连续 FP32 [blocks,16,8]");
    }

    at::Tensor query = qkv.narrow(1, 0, kQSize).view({tokens, kNumQHeads, kHeadDim});
    if (tokens == 0) return query;

    const dim3 grid(static_cast<unsigned int>(tokens * kHeadGroups));
    const auto stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_SWITCH(
        qkv.scalar_type(), "fused_qk_norm_rope_quant_store_cuda", AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES([&] {
            auto launch = [&](auto payload_tag, auto score_tag, auto first_layer_tag) {
                using payload_t = typename decltype(payload_tag)::type;
                constexpr bool kHasScore = decltype(score_tag)::value;
                constexpr bool kIsFirstLayer = decltype(first_layer_tag)::value;
                auto *k_payload = reinterpret_cast<payload_t *>(k_cache.data_ptr());
                auto *v_payload = reinterpret_cast<payload_t *>(v_cache.data_ptr());
                fused_qk_norm_rope_quant_store_kernel<scalar_t, payload_t, kHasScore, kIsFirstLayer>
                    <<<grid, kThreads, 0, stream>>>(
                        qkv.data_ptr<scalar_t>(), positions.data_ptr<int64_t>(), q_weight.data_ptr<scalar_t>(),
                        k_weight.data_ptr<scalar_t>(), static_cast<float>(eps), cos_sin_cache.data_ptr<float>(),
                        slots.data_ptr<int32_t>(), k_payload, v_payload, k_scales.data_ptr<float>(),
                        v_scales.data_ptr<float>(), score_sum.has_value() ? score.data_ptr<float>() : nullptr,
                        static_cast<float>(qmin), static_cast<float>(qmax), static_cast<float>(scale_min),
                        static_cast<float>(score_eps));
            };
            auto launch_payload = [&](auto payload_tag) {
                if (score_sum.has_value()) {
                    is_first_layer ? launch(payload_tag, std::true_type{}, std::true_type{})
                                   : launch(payload_tag, std::true_type{}, std::false_type{});
                } else {
                    launch(payload_tag, std::false_type{}, std::true_type{});
                }
            };
            is_int8 ? launch_payload(TypeTag<int8_t>{}) : launch_payload(TypeTag<__nv_fp8_e4m3>{});
        }));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return query;
}

}  // namespace nano_attention_preprocess

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "nano-vllm-opt fused Qwen3 decode Q/K norm + RoPE + quantized KV store";
    m.def("fused_qk_norm_rope_quant_store", &nano_attention_preprocess::fused_qk_norm_rope_quant_store_cuda,
          py::arg("qkv"), py::arg("positions"), py::arg("q_weight"), py::arg("k_weight"), py::arg("eps"),
          py::arg("cos_sin_cache"), py::arg("slot_mapping"), py::arg("k_cache"), py::arg("v_cache"),
          py::arg("k_scales"), py::arg("v_scales"), py::arg("score_sum") = py::none(), py::arg("qmin"),
          py::arg("qmax"), py::arg("scale_min"), py::arg("score_eps"), py::arg("is_first_layer") = true);
}
