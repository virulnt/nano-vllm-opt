// 在显式 CUDA backend 上将 FP16/BF16 K/V 融合量化为 scale-only INT8 / FP8 E4M3FN 并 scatter 到分页 payload。
// grid=(tokens, kv_heads)：可均分且对齐时一个 warp 处理一个 (token, kv_head)，否则 128-thread scalar 路径覆盖尾元素；scale 与 payload 共用 (slot, head)。
// INT8 与 FP8 共用同一份 kernel 模板、线程映射与校验，只有 KVInt8Policy / KVFp8Policy 决定 scale 与 payload 转换，互不作为对方的 fallback。
// 两路径的 payload 与 scale 按构造逐位相等（同一 absmax、同一 Policy 公式），FP8 payload 的测试按既有 ULP 契约判定；
// score 保留归约/atomic 次序容差；slot=-1 不写，非有限向量写 scale=1、payload=0 且 score 贡献为零。
// 仅接受校验过的 CUDA device、dtype、shape、layout 与量化常量；不支持的配置 TORCH_CHECK 拒绝，不切换 backend。

#include "kv_quant_policy.cuh"
#include "lane_vector.cuh"
#include "reduce.cuh"
#include "score_mode.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp8.h>
#include <torch/types.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace nano_kv_cache {

namespace {

constexpr int kScalarThreads = 128;
constexpr int kMaxPerScalarThread = 8;
constexpr int kWarpThreads = 32;
constexpr int kMaxPerWarpLane = 32;

static_assert(sizeof(c10::Float8_e4m3fn) == sizeof(__nv_fp8_e4m3),
              "PyTorch and CUDA E4M3FN payloads must share a one-byte ABI");
static_assert(sizeof(KVInt8Policy::payload_t) == 1 && sizeof(KVFp8Policy::payload_t) == 1,
              "warp 路径的 store 对齐按 1 字节 payload 推导");

// warp 路径：一个满 warp 负责一个 (token, kv_head)，归约全部是 warp shuffle，因此既不需要
// shared memory 也不需要 CTA barrier。ScoreMode::None 经 if constexpr 删除 score reduction 与 score
// page 访问；max 重排不改变 absmax，因此 payload 与缩放页按构造与标量路径逐位相等（FP8 payload 的
// 测试仍按既有 ULP 契约判定）；score_sum 沿用浮点容差判据——它的归约与 atomic 次序本就不是逐位契约。
template <typename scalar_t, typename Policy, ScoreMode Mode>
__global__ void store_quantized_warp_kernel(const scalar_t *__restrict__ key, const scalar_t *__restrict__ value,
                                            const int32_t *__restrict__ slot_mapping,
                                            typename Policy::payload_t *__restrict__ k_cache,
                                            typename Policy::payload_t *__restrict__ v_cache,
                                            float *__restrict__ k_scales, float *__restrict__ v_scales,
                                            float *__restrict__ score_sum, int num_kv_heads, int head_dim,
                                            int64_t stride_kt, int64_t stride_kh, int64_t stride_vt, int64_t stride_vh,
                                            float qmin, float qmax, float scale_min, float score_eps) {
    using payload_t = typename Policy::payload_t;
    const int token = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int lane = threadIdx.x;
    const int32_t slot = slot_mapping[token];
    if (slot == -1) return;

    // 阶段 1: lane l 按 lane_vector 契约搬运 [l*count, (l+1)*count) 到寄存器。
    const int count = head_dim / kWarpThreads;
    const scalar_t *key_row = key + static_cast<int64_t>(token) * stride_kt + static_cast<int64_t>(kv_head) * stride_kh;
    const scalar_t *value_row =
        value + static_cast<int64_t>(token) * stride_vt + static_cast<int64_t>(kv_head) * stride_vh;
    const int offset = lane * count;
    alignas(16) scalar_t key_local[kMaxPerWarpLane];    // (count,) 只前 count 项有效
    alignas(16) scalar_t value_local[kMaxPerWarpLane];  // 同 key_local
    copy_lane_vector<scalar_t>(key_local, key_row + offset, count);
    copy_lane_vector<scalar_t>(value_local, value_row + offset, count);

    // 阶段 2: absmax 与 scale。fmaxf 对 NaN 是 ignore-NaN 语义，会悄悄丢弃 NaN 而只让含它的那个
    // lane 在 clamp 后错误收敛到 qmin；先用 isfinite 把 NaN/Inf 转成 +HUGE_VALF 再进 fmaxf，使整条
    // (token, kv_head) 向量一起判定为非有限（真实发生过的缺陷）。
    float key_absmax = 0.0f, value_absmax = 0.0f;
#pragma unroll
    for (int i = 0; i < kMaxPerWarpLane; ++i) {
        if (i < count) {
            const float key_value = static_cast<float>(key_local[i]);
            const float value_value = static_cast<float>(value_local[i]);
            key_absmax = isfinite(key_value) ? fmaxf(key_absmax, fabsf(key_value)) : HUGE_VALF;
            value_absmax = isfinite(value_value) ? fmaxf(value_absmax, fabsf(value_value)) : HUGE_VALF;
        }
    }
    key_absmax = warp_reduce(key_absmax, MaxOp{});
    value_absmax = warp_reduce(value_absmax, MaxOp{});
    // 非有限向量整体收敛到 scale=1, payload=0，与 baseline.py、store_per_token_head.py 同一定义。
    const bool key_invalid = !isfinite(key_absmax);
    const bool value_invalid = !isfinite(value_absmax);
    const float key_scale = Policy::scale(key_absmax, qmax, scale_min, key_invalid);
    const float value_scale = Policy::scale(value_absmax, qmax, scale_min, value_invalid);

    // 阶段 3: 可选驱逐分数。
    if constexpr (Mode != ScoreMode::None) {
        float score = 0.0f;
        if (!key_invalid && !value_invalid) {
            // 分数用按 absmax 归一后的 rms，不是原始 sumsq：见 reduce.cuh::score_ratio。
            float key_sumsq = 0.0f;
            float value_sumsq = 0.0f;
#pragma unroll
            for (int i = 0; i < kMaxPerWarpLane; ++i) {
                if (i < count) {
                    const float key_scaled = key_absmax > 0.0f ? static_cast<float>(key_local[i]) / key_absmax : 0.0f;
                    const float value_scaled =
                        value_absmax > 0.0f ? static_cast<float>(value_local[i]) / value_absmax : 0.0f;
                    key_sumsq += key_scaled * key_scaled;
                    value_sumsq += value_scaled * value_scaled;
                }
            }
            key_sumsq = warp_reduce(key_sumsq, SumOp{});
            value_sumsq = warp_reduce(value_sumsq, SumOp{});
            score = score_ratio(key_absmax, value_absmax, sqrtf(key_sumsq), sqrtf(value_sumsq), score_eps);
        }
        if (lane == 0) {
            const int64_t score_index = static_cast<int64_t>(slot) * num_kv_heads + kv_head;
            if constexpr (Mode == ScoreMode::Overwrite) {
                score_sum[score_index] = score;
            } else {
                atomic_add_score(&score_sum[score_index], score);
            }
        }
    }

    // 阶段 4: 量化并写回。qmin/qmax 由 Python wrapper 按 quant_bounds() 传入，不在本文件重复
    // 硬编码区间常量；舍入与饱和口径由 Policy 决定（见 kv_quant_policy.cuh）。
    alignas(16) payload_t key_quantized[kMaxPerWarpLane];    // (count,) 只前 count 项有效
    alignas(16) payload_t value_quantized[kMaxPerWarpLane];  // 同 key_quantized
#pragma unroll
    for (int i = 0; i < kMaxPerWarpLane; ++i) {
        if (i < count) {
            key_quantized[i] = Policy::quantize(static_cast<float>(key_local[i]), key_scale, qmin, qmax, key_invalid);
            value_quantized[i] =
                Policy::quantize(static_cast<float>(value_local[i]), value_scale, qmin, qmax, value_invalid);
        }
    }
    const int64_t payload_base = (static_cast<int64_t>(slot) * num_kv_heads + kv_head) * head_dim + offset;
    copy_lane_vector<payload_t>(k_cache + payload_base, key_quantized, count);
    copy_lane_vector<payload_t>(v_cache + payload_base, value_quantized, count);
    if (lane == 0) {
        const int64_t scale_offset = static_cast<int64_t>(slot) * num_kv_heads + kv_head;
        k_scales[scale_offset] = key_scale;
        v_scales[scale_offset] = value_scale;
    }
}

// 标量/尾部路径：head_dim 不是 32 的倍数或对齐不足时 lane 无法均分（典型是 head_dim=17）。
// 128 线程按 d += blockDim 轮转并在寄存器缓存本线程的值；阶段划分与数值口径同 warp kernel，
// 只把 warp shuffle 换成 block_reduce。
template <typename scalar_t, typename Policy, ScoreMode Mode>
__global__ void store_quantized_scalar_kernel(
    const scalar_t *__restrict__ key, const scalar_t *__restrict__ value, const int32_t *__restrict__ slot_mapping,
    typename Policy::payload_t *__restrict__ k_cache, typename Policy::payload_t *__restrict__ v_cache,
    float *__restrict__ k_scales, float *__restrict__ v_scales, float *__restrict__ score_sum, int num_kv_heads,
    int head_dim, int64_t stride_kt, int64_t stride_kh, int64_t stride_vt, int64_t stride_vh, float qmin, float qmax,
    float scale_min, float score_eps) {
    __shared__ float scratch[kMaxWarps];
    const int token = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int32_t slot = slot_mapping[token];
    if (slot == -1) return;
    const scalar_t *key_row = key + static_cast<int64_t>(token) * stride_kt + static_cast<int64_t>(kv_head) * stride_kh;
    const scalar_t *value_row =
        value + static_cast<int64_t>(token) * stride_vt + static_cast<int64_t>(kv_head) * stride_vh;

    // 阶段 1-2: 载入并求 absmax；NaN 转 +HUGE_VALF 的理由见 warp kernel。
    float key_local[kMaxPerScalarThread], value_local[kMaxPerScalarThread];
    int local_count = 0;
    float key_absmax = 0.0f, value_absmax = 0.0f;
#pragma unroll
    for (int d = threadIdx.x; d < head_dim; d += kScalarThreads) {
        const float key_value = static_cast<float>(key_row[d]);
        const float value_value = static_cast<float>(value_row[d]);
        key_local[local_count] = key_value;
        value_local[local_count] = value_value;
        ++local_count;
        key_absmax = isfinite(key_value) ? fmaxf(key_absmax, fabsf(key_value)) : HUGE_VALF;
        value_absmax = isfinite(value_value) ? fmaxf(value_absmax, fabsf(value_value)) : HUGE_VALF;
    }
    key_absmax = block_reduce(key_absmax, 0.0f, scratch, MaxOp{});
    value_absmax = block_reduce(value_absmax, 0.0f, scratch, MaxOp{});
    const bool key_invalid = !isfinite(key_absmax), value_invalid = !isfinite(value_absmax);
    const float key_scale = Policy::scale(key_absmax, qmax, scale_min, key_invalid);
    const float value_scale = Policy::scale(value_absmax, qmax, scale_min, value_invalid);

    // 阶段 3: 可选驱逐分数；四次 block_reduce 共用 scratch，覆盖安全性见 reduce.cuh。
    if constexpr (Mode != ScoreMode::None) {
        float score = 0.0f;
        if (!key_invalid && !value_invalid) {
            float key_sumsq = 0.0f;
            float value_sumsq = 0.0f;
#pragma unroll
            for (int i = 0; i < kMaxPerScalarThread; ++i) {
                if (i < local_count) {
                    const float key_scaled = key_absmax > 0.0f ? key_local[i] / key_absmax : 0.0f;
                    const float value_scaled = value_absmax > 0.0f ? value_local[i] / value_absmax : 0.0f;
                    key_sumsq += key_scaled * key_scaled;
                    value_sumsq += value_scaled * value_scaled;
                }
            }
            key_sumsq = block_reduce(key_sumsq, 0.0f, scratch, SumOp{});
            value_sumsq = block_reduce(value_sumsq, 0.0f, scratch, SumOp{});
            score = score_ratio(key_absmax, value_absmax, sqrtf(key_sumsq), sqrtf(value_sumsq), score_eps);
        }
        if (threadIdx.x == 0) {
            const int64_t score_index = static_cast<int64_t>(slot) * num_kv_heads + kv_head;
            if constexpr (Mode == ScoreMode::Overwrite) {
                score_sum[score_index] = score;
            } else {
                atomic_add_score(&score_sum[score_index], score);
            }
        }
    }

    // 阶段 4: 量化并写回。
    const int64_t payload_base = (static_cast<int64_t>(slot) * num_kv_heads + kv_head) * head_dim;
    const int64_t scale_offset = static_cast<int64_t>(slot) * num_kv_heads + kv_head;
    int index = 0;
#pragma unroll
    for (int d = threadIdx.x; d < head_dim; d += kScalarThreads, ++index) {
        k_cache[payload_base + d] = Policy::quantize(key_local[index], key_scale, qmin, qmax, key_invalid);
        v_cache[payload_base + d] = Policy::quantize(value_local[index], value_scale, qmin, qmax, value_invalid);
    }
    if (threadIdx.x == 0) {
        k_scales[scale_offset] = key_scale;
        v_scales[scale_offset] = value_scale;
    }
}

// INT8/FP8 入口共用的 host skeleton：校验、score 模式与 warp/scalar dispatch 只随 Policy 与
// payload dtype 变化。`name`、`label` 与 `payload_name` 只用于报错信息。
template <typename Policy>
void store_quantized_cuda_impl(const char *name, const char *label, at::ScalarType payload_dtype,
                               const char *payload_name, const at::Tensor &key, const at::Tensor &value,
                               const at::Tensor &slot_mapping, at::Tensor &k_cache, at::Tensor &v_cache,
                               at::Tensor &k_scales, at::Tensor &v_scales, const c10::optional<at::Tensor> &score_sum,
                               double qmin, double qmax, double score_eps, double scale_min, bool is_first_layer) {
    using payload_t = typename Policy::payload_t;
    const at::cuda::CUDAGuard guard(key.device());

    TORCH_CHECK(key.is_cuda() && value.is_cuda() && slot_mapping.is_cuda() && k_cache.is_cuda() && v_cache.is_cuda() &&
                    k_scales.is_cuda() && v_scales.is_cuda(),
                name, ": 所有输入必须在 CUDA 上");
    TORCH_CHECK(key.device() == value.device() && key.device() == slot_mapping.device() &&
                    key.device() == k_cache.device() && key.device() == v_cache.device() &&
                    key.device() == k_scales.device() && key.device() == v_scales.device(),
                name, ": 所有输入必须位于同一 CUDA device");
    TORCH_CHECK(std::isfinite(qmin) && std::isfinite(qmax) && qmin < qmax, name,
                ": qmin/qmax 必须是有限数且 qmin < qmax");
    TORCH_CHECK(key.scalar_type() == at::kHalf || key.scalar_type() == at::kBFloat16, name,
                ": key/value 必须同为 FP16 或 BF16");
    TORCH_CHECK(value.scalar_type() == key.scalar_type(), name, ": key/value dtype 必须一致");
    TORCH_CHECK(key.sizes() == value.sizes() && key.dim() == 3, name,
                ": key/value 必须同 shape 且为 [tokens, heads, dim]");
    TORCH_CHECK(key.stride(-1) == 1 && value.stride(-1) == 1, name, ": key/value 最后一维必须连续");
    TORCH_CHECK(k_cache.scalar_type() == payload_dtype && v_cache.scalar_type() == payload_dtype, name, ": ", label,
                " KV payload 必须为 ", payload_name);
    TORCH_CHECK(k_cache.sizes() == v_cache.sizes() && k_cache.dim() == 4, name, ": K/V payload 必须同 shape 且为四维");
    TORCH_CHECK(k_cache.size(2) == key.size(1) && k_cache.size(3) == key.size(2), name,
                ": key/value 的 heads、dim 必须匹配 payload");
    TORCH_CHECK(k_cache.is_contiguous() && v_cache.is_contiguous(), name, ": ", label, " KV payload 必须连续");
    const auto scale_shape = k_cache.sizes().slice(0, 3);
    TORCH_CHECK(k_scales.sizes() == scale_shape, name, ": k_scales shape 必须等于 payload.shape[:-1]");
    TORCH_CHECK(v_scales.sizes() == scale_shape, name, ": v_scales shape 必须等于 payload.shape[:-1]");
    TORCH_CHECK(k_scales.scalar_type() == at::kFloat && v_scales.scalar_type() == at::kFloat &&
                    k_scales.is_contiguous() && v_scales.is_contiguous(),
                name, ": K/V 缩放页必须连续且为 float32");
    // kernel 按元素序索引 slot_mapping（不接受 stride），非连续视图会取到相邻 token 的槽位。
    TORCH_CHECK(slot_mapping.scalar_type() == at::kInt && slot_mapping.dim() == 1 &&
                    slot_mapping.numel() == key.size(0) && slot_mapping.is_contiguous(),
                name, ": slot_mapping 必须为长度等于 token 数的连续 int32 tensor");
    TORCH_CHECK(std::isfinite(scale_min) && scale_min > 0.0, name, ": scale_min 必须是正有限数");

    const int num_tokens = static_cast<int>(key.size(0));
    const int num_kv_heads = static_cast<int>(key.size(1));
    const int head_dim = static_cast<int>(key.size(2));
    TORCH_CHECK(head_dim <= kScalarThreads * kMaxPerScalarThread, name, ": head_dim=", head_dim,
                " 超出 CUDA backend 单线程寄存器缓存上限 ", kScalarThreads * kMaxPerScalarThread);

    const bool has_score = score_sum.has_value();
    at::Tensor score_sum_tensor;
    if (has_score) {
        // score_eps 只在分数页存在时进入 kernel；主线写入固定传 0，不能因此拒绝。
        TORCH_CHECK(std::isfinite(score_eps) && score_eps > 0.0, name, ": score_eps 必须是正有限数");
        score_sum_tensor = score_sum.value();
        TORCH_CHECK(score_sum_tensor.scalar_type() == at::kFloat, name, ": score_sum 必须为 float32");
        TORCH_CHECK(score_sum_tensor.is_contiguous() && score_sum_tensor.sizes() == scale_shape, name,
                    ": score_sum 必须为连续 [num_blocks, block_size, kv_heads]");
        TORCH_CHECK(score_sum_tensor.device() == key.device(), name, ": score_sum 必须与输入位于同一 CUDA device");
    }
    if (num_tokens == 0) {
        return;
    }

    const dim3 grid(num_tokens, num_kv_heads);
    const auto stream = at::cuda::getCurrentCUDAStream();
    auto *k_payload = reinterpret_cast<payload_t *>(k_cache.data_ptr());
    auto *v_payload = reinterpret_cast<payload_t *>(v_cache.data_ptr());

    AT_DISPATCH_SWITCH(
        key.scalar_type(), "store_quantized_cuda_impl", AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES([&] {
            // warp 路径要求 head_dim 能被 32 整除、每 lane 的 count 是 2 的幂（否则分块级联
            // 会降到更窄的宽度，与下面校验的需求不是同一个数），且读写两侧的实际地址都对齐
            // 到级联会用到的宽度。非连续输入或形状不满足时整体改走 scalar kernel——两条路径
            // 逐位等价（见 lane_vector.cuh），不是精度或格式上的降级。
            const int count = head_dim / kWarpThreads;
            const auto elem = static_cast<uintptr_t>(sizeof(scalar_t));
            // lane 读地址是 base + (token*stride_kt + head*stride_kh + l*count) 个元素，
            // 写地址是 cache + ((slot*heads + head)*head_dim + l*count) 个字节。
            const int load_bytes = lane_vector_bytes(
                reinterpret_cast<uintptr_t>(key.data_ptr<scalar_t>()) |
                reinterpret_cast<uintptr_t>(value.data_ptr<scalar_t>()) | elem * static_cast<uintptr_t>(key.stride(0)) |
                elem * static_cast<uintptr_t>(key.stride(1)) | elem * static_cast<uintptr_t>(value.stride(0)) |
                elem * static_cast<uintptr_t>(value.stride(1)) | elem * static_cast<uintptr_t>(count));
            const int store_bytes =
                lane_vector_bytes(reinterpret_cast<uintptr_t>(k_payload) | reinterpret_cast<uintptr_t>(v_payload) |
                                  static_cast<uintptr_t>(head_dim) | static_cast<uintptr_t>(count));
            const bool use_warp_vector_path =
                head_dim % kWarpThreads == 0 && count >= 2 && (count & (count - 1)) == 0 &&
                load_bytes >= lane_vector_required_bytes(count, static_cast<int>(sizeof(scalar_t))) &&
                store_bytes >= lane_vector_required_bytes(count, static_cast<int>(sizeof(payload_t)));
            auto launch = [&](auto mode_tag) {
                constexpr ScoreMode Mode = decltype(mode_tag)::value;
                float *score_ptr = nullptr;
                if constexpr (Mode != ScoreMode::None) {
                    score_ptr = score_sum_tensor.data_ptr<float>();
                }
                if (use_warp_vector_path) {
                    store_quantized_warp_kernel<scalar_t, Policy, Mode><<<grid, kWarpThreads, 0, stream>>>(
                        key.data_ptr<scalar_t>(), value.data_ptr<scalar_t>(), slot_mapping.data_ptr<int32_t>(),
                        k_payload, v_payload, k_scales.data_ptr<float>(), v_scales.data_ptr<float>(), score_ptr,
                        num_kv_heads, head_dim, key.stride(0), key.stride(1), value.stride(0), value.stride(1),
                        static_cast<float>(qmin), static_cast<float>(qmax), static_cast<float>(scale_min),
                        static_cast<float>(score_eps));
                } else {
                    store_quantized_scalar_kernel<scalar_t, Policy, Mode><<<grid, kScalarThreads, 0, stream>>>(
                        key.data_ptr<scalar_t>(), value.data_ptr<scalar_t>(), slot_mapping.data_ptr<int32_t>(),
                        k_payload, v_payload, k_scales.data_ptr<float>(), v_scales.data_ptr<float>(), score_ptr,
                        num_kv_heads, head_dim, key.stride(0), key.stride(1), value.stride(0), value.stride(1),
                        static_cast<float>(qmin), static_cast<float>(qmax), static_cast<float>(scale_min),
                        static_cast<float>(score_eps));
                }
            };
            const auto mode =
                has_score ? (is_first_layer ? ScoreMode::Overwrite : ScoreMode::Accumulate) : ScoreMode::None;
            switch (mode) {
                case ScoreMode::None:
                    launch(std::integral_constant<ScoreMode, ScoreMode::None>{});
                    break;
                case ScoreMode::Overwrite:
                    launch(std::integral_constant<ScoreMode, ScoreMode::Overwrite>{});
                    break;
                case ScoreMode::Accumulate:
                    launch(std::integral_constant<ScoreMode, ScoreMode::Accumulate>{});
                    break;
            }
        }));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

/// \brief 融合量化 key/value 并按 slot_mapping 写入对称 INT8 payload 与 FP32 缩放页。
/// \param key (tokens, kv_heads, head_dim) fp16/bf16, 最后一维连续。
/// \param value 同 key 的 shape/dtype/连续性要求。
/// \param slot_mapping (tokens) int32, 连续, -1 表示跳过 token。
/// \param k_cache (num_blocks, block_size, kv_heads, head_dim) signed int8, 连续, 原地修改。
/// \param v_cache 同 k_cache 的 shape/dtype/连续性要求。
/// \param k_scales payload.shape[:-1] float32, 连续, 按相同 payload slot 原地修改。
/// \param v_scales 同 k_scales 的 shape/dtype/连续性要求。
/// \param score_sum 可选连续 float32 (num_blocks, block_size, kv_heads) 分数表。
/// \param qmin 逻辑量化区间下界, 必须与 Triton/PyTorch oracle 同源
///     (myvllm.engine.kv.quant.quant_bounds)。
/// \param qmax 逻辑量化区间上界, 同上。
/// \param score_eps 驱逐分母下限, 仅 score_sum 存在时校验并使用。
/// \param scale_min 对称量化 scale 下限, 必须与 Triton/PyTorch oracle 一致。
/// \param is_first_layer 为 true 时覆盖 score_sum，否则累加本层贡献。
///
/// payload=clamp(floor(x/scale+0.5), qmin, qmax)，__fdiv_rn 强制 IEEE round-to-nearest。
/// 在当前 CUDA stream 异步执行; 非有限 key/value 向量写 scale=1、payload=0, wrapper 不做
/// launch 前的主机同步拒绝, 因而可以被 CUDA graph 捕获。所有输入须位于同一 CUDA device。
void store_int8_cuda(const at::Tensor &key, const at::Tensor &value, const at::Tensor &slot_mapping,
                     at::Tensor &k_cache, at::Tensor &v_cache, at::Tensor &k_scales, at::Tensor &v_scales,
                     const c10::optional<at::Tensor> &score_sum, double qmin, double qmax, double score_eps,
                     double scale_min, bool is_first_layer) {
    store_quantized_cuda_impl<KVInt8Policy>("store_int8", "INT8", at::kChar, "signed torch.int8", key, value,
                                            slot_mapping, k_cache, v_cache, k_scales, v_scales, score_sum, qmin, qmax,
                                            score_eps, scale_min, is_first_layer);
}

/// \brief 将 FP16/BF16 K/V 量化并 scatter 到 scale-only E4M3FN 分页存储。
/// \param k_cache/v_cache 连续 E4M3FN (num_blocks, block_size, kv_heads, head_dim)，原地修改。
///
/// 其余参数、错误条件与 CUDA graph 口径同 store_int8_cuda；payload 为
/// clamp(x/scale, qmin, qmax) 后经 __nv_fp8_e4m3 构造转换（见 KVFp8Policy）。
void store_fp8_cuda(const at::Tensor &key, const at::Tensor &value, const at::Tensor &slot_mapping, at::Tensor &k_cache,
                    at::Tensor &v_cache, at::Tensor &k_scales, at::Tensor &v_scales,
                    const c10::optional<at::Tensor> &score_sum, double qmin, double qmax, double score_eps,
                    double scale_min, bool is_first_layer) {
    store_quantized_cuda_impl<KVFp8Policy>("store_fp8", "FP8", at::kFloat8_e4m3fn, "torch.float8_e4m3fn", key, value,
                                           slot_mapping, k_cache, v_cache, k_scales, v_scales, score_sum, qmin, qmax,
                                           score_eps, scale_min, is_first_layer);
}

}  // namespace nano_kv_cache
