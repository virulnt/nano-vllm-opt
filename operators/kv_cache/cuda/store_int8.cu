//
// 线程映射有两条同数学、逐位等价的路径，grid 都是 (tokens, kv_heads)：
//   - warp 路径：每 lane 认领 count = head_dim/32 个连续元素，一个 CTA 恰为一个 warp 负责
//     一个 (token, kv_head)。访问宽度由固定的分块级联决定，host 先按基址、stride 与 count
//     校验对齐，只有 count 为 2 的幂且地址真正对齐时才走这里（见 lane_vector.cuh）。
//     absmax 与可选 sumsq 都只用 warp shuffle 归约，不使用 shared scratch 或 __syncthreads。
//   - 标量路径：128 线程按 grid-stride 覆盖 head_dim。head_dim=17 这类不能均分到 lane 的
//     形状、head_dim=192 这类 count 非 2 的幂（奇数 lane 只对齐到 4 字节）的形状，以及
//     行 stride 为奇数的非连续输入，全部走这里。
// 两条路径都把 K/V 只读一次到寄存器，host 显式拒绝 head_dim > 1024。
//
// 布局: key/value=(tokens, kv_heads, head_dim) fp16/bf16, head_dim 连续;
// k_cache/v_cache=(num_blocks, block_size, kv_heads, head_dim) signed int8, 连续;
// k_scales/v_scales=payload.shape[:-1] float32; slot_mapping=(tokens,) int32, -1
// 表示不写入 padding token；score_sum 可选为
// (num_blocks, block_size, kv_heads) float32。
//
// 访存与同步: warp fast path 的 K/V 只从 global memory 读一次到 lane-local
// 寄存器，纯 shuffle 完成 absmax 和可选 sumsq，整个 kernel 没有 shared memory 或
// __syncthreads。scalar tail path 保留 block_reduce 的 shared scratch 与同步；所有线程
// 只在 slot==-1 时于任意归约之前共同退出，d < head_dim 排除尾元素。
//
// 数值口径: 与 operators/kv_cache/pytorch/baseline.py::quantize_symmetric_int8
// 和 operators/kv_cache/triton/store_per_token_head.py 对齐: scale=max(absmax/qmax,
// KV_SCALE_MIN), payload=clamp(floor(x/scale+0.5), qmin, qmax). qmin/qmax 由
// Python wrapper 按 myvllm.engine.kv_quant.quant_bounds() 传入 (INT8 为
// (-127, 127)), 不在本文件重复硬编码逻辑区间常量。__fdiv_rn 强制 IEEE FP32
// round-to-nearest, 防止编译器倒数近似改变 half-up 边界。
//
// 非有限输入: key/value 某个 (token, kv_head) 向量内任一元素为 NaN/Inf 时,
// 该向量整体收敛到 scale=1, payload=0 (与 PyTorch oracle、Triton 写核同一定义)。
// `fmaxf` 对 NaN 是 ignore-NaN (minNum/maxNum) 语义, 逐元素累加 absmax 时必须先
// 用 isfinite 把 NaN 转成 +Inf 再参与 fmaxf, 否则 NaN 会被 fmaxf 悄悄丢弃、
// 只有对应 lane 的 payload 在 clamp 后变成 qmin 而其余 lane 仍按错误的有限
// scale 计算 (真实发生过的缺陷)。Python wrapper 不再做
// launch 前的主机同步拒绝, 因而本 backend 可以被 CUDA graph capture。
//
// 性能取舍: 每 block 写两个 INT8 payload 向量和两个 FP32 scale, 不物化反量化
// 临时张量；不得由单点冒烟推断端到端性能。

#include "lane_vector.cuh"
#include "reduce.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace nano_kv_cache {

namespace {

constexpr int kScalarThreads = 128;
constexpr int kMaxPerScalarThread = 8;
constexpr int kWarpThreads = 32;
constexpr int kMaxPerWarpLane = 32;

// warp 路径：一个满 warp 负责一个 (token, kv_head)，归约全部是 warp shuffle，因此既不需要
// shared memory 也不需要 CTA barrier。max 重排不改变 absmax，payload 与缩放页对标量路径
// 逐位相等；score_sum 沿用既有的浮点容差判据——它的归约次序与 atomic 次序本就不是逐位契约。
template <typename scalar_t, bool IsFirstLayer>
__global__ void store_int8_warp_kernel(const scalar_t *__restrict__ key, const scalar_t *__restrict__ value,
                                       const int32_t *__restrict__ slot_mapping, int8_t *__restrict__ k_cache,
                                       int8_t *__restrict__ v_cache, float *__restrict__ k_scales,
                                       float *__restrict__ v_scales, float *__restrict__ score_sum, int num_kv_heads,
                                       int head_dim, int64_t stride_kt, int64_t stride_kh, int64_t stride_vt,
                                       int64_t stride_vh, float qmin, float qmax, float scale_min, float score_eps,
                                       bool has_score) {
    const int token = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int lane = threadIdx.x;
    const int32_t slot = slot_mapping[token];
    if (slot == -1) return;

    const int count = head_dim / kWarpThreads;
    const scalar_t *key_row = key + static_cast<int64_t>(token) * stride_kt + static_cast<int64_t>(kv_head) * stride_kh;
    const scalar_t *value_row =
        value + static_cast<int64_t>(token) * stride_vt + static_cast<int64_t>(kv_head) * stride_vh;
    const int offset = lane * count;
    alignas(16) scalar_t key_local[kMaxPerWarpLane];    // (count,) 只前 count 项有效
    alignas(16) scalar_t value_local[kMaxPerWarpLane];  // 同 key_local
    copy_lane_vector<scalar_t>(key_local, key_row + offset, count);
    copy_lane_vector<scalar_t>(value_local, value_row + offset, count);

    float key_absmax = 0.0f, value_absmax = 0.0f, key_sumsq = 0.0f, value_sumsq = 0.0f;
#pragma unroll
    for (int i = 0; i < kMaxPerWarpLane; ++i) {
        if (i < count) {
            const float key_value = static_cast<float>(key_local[i]);
            const float value_value = static_cast<float>(value_local[i]);
            key_absmax = isfinite(key_value) ? fmaxf(key_absmax, fabsf(key_value)) : HUGE_VALF;
            value_absmax = isfinite(value_value) ? fmaxf(value_absmax, fabsf(value_value)) : HUGE_VALF;
            key_sumsq += key_value * key_value;
            value_sumsq += value_value * value_value;
        }
    }
    key_absmax = warp_reduce(key_absmax, MaxOp{});
    value_absmax = warp_reduce(value_absmax, MaxOp{});
    const bool key_invalid = !isfinite(key_absmax);
    const bool value_invalid = !isfinite(value_absmax);
    const float key_scale = key_invalid ? 1.0f : fmaxf(__fdiv_rn(key_absmax, qmax), scale_min);
    const float value_scale = value_invalid ? 1.0f : fmaxf(__fdiv_rn(value_absmax, qmax), scale_min);

    if (has_score) {
        float score = 0.0f;
        if (!key_invalid && !value_invalid) {
            key_sumsq = 0.0f;
            value_sumsq = 0.0f;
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
            if constexpr (IsFirstLayer) {
                score_sum[score_index] = score;
            } else {
                atomic_add_score(&score_sum[score_index], score);
            }
        }
    }

    alignas(16) int8_t key_quantized[kMaxPerWarpLane];    // (count,) 只前 count 项有效
    alignas(16) int8_t value_quantized[kMaxPerWarpLane];  // 同 key_quantized
#pragma unroll
    for (int i = 0; i < kMaxPerWarpLane; ++i) {
        if (i < count) {
            float key_q = key_invalid ? 0.0f : floorf(__fdiv_rn(static_cast<float>(key_local[i]), key_scale) + 0.5f);
            float value_q =
                value_invalid ? 0.0f : floorf(__fdiv_rn(static_cast<float>(value_local[i]), value_scale) + 0.5f);
            key_quantized[i] = static_cast<int8_t>(fminf(fmaxf(key_q, qmin), qmax));
            value_quantized[i] = static_cast<int8_t>(fminf(fmaxf(value_q, qmin), qmax));
        }
    }
    const int64_t payload_base = (static_cast<int64_t>(slot) * num_kv_heads + kv_head) * head_dim + offset;
    copy_lane_vector<int8_t>(k_cache + payload_base, key_quantized, count);
    copy_lane_vector<int8_t>(v_cache + payload_base, value_quantized, count);
    if (lane == 0) {
        const int64_t scale_offset = static_cast<int64_t>(slot) * num_kv_heads + kv_head;
        k_scales[scale_offset] = key_scale;
        v_scales[scale_offset] = value_scale;
    }
}

// 标量/尾部路径：head_dim 不是 32 的倍数时 lane 无法均分（典型是 head_dim=17）。
// 它逐字保留改造前的 block 级映射与尾部处理。
template <typename scalar_t, bool IsFirstLayer>
__global__ void store_int8_scalar_kernel(const scalar_t *__restrict__ key, const scalar_t *__restrict__ value,
                                         const int32_t *__restrict__ slot_mapping, int8_t *__restrict__ k_cache,
                                         int8_t *__restrict__ v_cache, float *__restrict__ k_scales,
                                         float *__restrict__ v_scales, float *__restrict__ score_sum, int num_kv_heads,
                                         int head_dim, int64_t stride_kt, int64_t stride_kh, int64_t stride_vt,
                                         int64_t stride_vh, float qmin, float qmax, float scale_min, float score_eps,
                                         bool has_score) {
    __shared__ float scratch[kMaxWarps];
    const int token = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int32_t slot = slot_mapping[token];
    if (slot == -1) return;
    const scalar_t *key_row = key + static_cast<int64_t>(token) * stride_kt + static_cast<int64_t>(kv_head) * stride_kh;
    const scalar_t *value_row =
        value + static_cast<int64_t>(token) * stride_vt + static_cast<int64_t>(kv_head) * stride_vh;
    float key_local[kMaxPerScalarThread], value_local[kMaxPerScalarThread];
    int local_count = 0;
    float key_absmax = 0.0f, value_absmax = 0.0f, key_sumsq = 0.0f, value_sumsq = 0.0f;
#pragma unroll
    for (int d = threadIdx.x; d < head_dim; d += kScalarThreads) {
        const float key_value = static_cast<float>(key_row[d]);
        const float value_value = static_cast<float>(value_row[d]);
        key_local[local_count] = key_value;
        value_local[local_count] = value_value;
        ++local_count;
        key_absmax = isfinite(key_value) ? fmaxf(key_absmax, fabsf(key_value)) : HUGE_VALF;
        value_absmax = isfinite(value_value) ? fmaxf(value_absmax, fabsf(value_value)) : HUGE_VALF;
        key_sumsq += key_value * key_value;
        value_sumsq += value_value * value_value;
    }
    key_absmax = block_reduce(key_absmax, 0.0f, scratch, MaxOp{});
    value_absmax = block_reduce(value_absmax, 0.0f, scratch, MaxOp{});
    const bool key_invalid = !isfinite(key_absmax), value_invalid = !isfinite(value_absmax);
    const float key_scale = key_invalid ? 1.0f : fmaxf(__fdiv_rn(key_absmax, qmax), scale_min);
    const float value_scale = value_invalid ? 1.0f : fmaxf(__fdiv_rn(value_absmax, qmax), scale_min);
    if (has_score) {
        float score = 0.0f;
        if (!key_invalid && !value_invalid) {
            key_sumsq = 0.0f;
            value_sumsq = 0.0f;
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
            if constexpr (IsFirstLayer) {
                score_sum[score_index] = score;
            } else {
                atomic_add_score(&score_sum[score_index], score);
            }
        }
    }
    const int64_t payload_base = (static_cast<int64_t>(slot) * num_kv_heads + kv_head) * head_dim;
    const int64_t scale_offset = static_cast<int64_t>(slot) * num_kv_heads + kv_head;
    int index = 0;
#pragma unroll
    for (int d = threadIdx.x; d < head_dim; d += kScalarThreads, ++index) {
        float key_q = key_invalid ? 0.0f : floorf(__fdiv_rn(key_local[index], key_scale) + 0.5f);
        float value_q = value_invalid ? 0.0f : floorf(__fdiv_rn(value_local[index], value_scale) + 0.5f);
        k_cache[payload_base + d] = static_cast<int8_t>(fminf(fmaxf(key_q, qmin), qmax));
        v_cache[payload_base + d] = static_cast<int8_t>(fminf(fmaxf(value_q, qmin), qmax));
    }
    if (threadIdx.x == 0) {
        k_scales[scale_offset] = key_scale;
        v_scales[scale_offset] = value_scale;
    }
}

}  // namespace

/// \brief 融合量化 key/value 并按 slot_mapping 写入对称 INT8 payload 与 FP32 缩放页。
/// \param key (tokens, kv_heads, head_dim) fp16/bf16, 最后一维连续。
/// \param value 同 key 的 shape/dtype/连续性要求。
/// \param slot_mapping (tokens) int32, -1 表示跳过 token。
/// \param k_cache (num_blocks, block_size, kv_heads, head_dim) signed int8, 连续。
/// \param v_cache 同 k_cache 的 shape/dtype/连续性要求。
/// \param k_scales payload.shape[:-1] float32, 连续。
/// \param v_scales 同 k_scales 的 shape/dtype/连续性要求。
/// \param score_sum 可选连续 float32 (num_blocks, block_size, kv_heads) 分数表。
/// \param is_first_layer 为 true 时覆盖最近写入，否则累加本轮层贡献。
/// \param qmin 逻辑量化区间下界, 必须与 Triton/PyTorch oracle 同源
///     (myvllm.engine.kv_quant.quant_bounds)。
/// \param qmax 逻辑量化区间上界, 同上。
/// \param score_eps 驱逐分母下限, 必须与 Triton/PyTorch oracle 一致。
/// \param scale_min 对称量化 scale 下限, 必须与 Triton/PyTorch oracle 一致。
///
/// extension 调用本身在当前 CUDA stream 异步执行; kernel 内部已定义非有限
/// key/value 的行为 (scale=1, payload=0, 见文件头), wrapper 不再做 launch 前的
/// 主机同步拒绝, 因而可以被 CUDA graph 捕获。
void store_int8_cuda(const at::Tensor &key, const at::Tensor &value, const at::Tensor &slot_mapping,
                     at::Tensor &k_cache, at::Tensor &v_cache, at::Tensor &k_scales, at::Tensor &v_scales,
                     const c10::optional<at::Tensor> &score_sum, double qmin, double qmax, double score_eps,
                     double scale_min, bool is_first_layer) {
    const at::cuda::CUDAGuard guard(key.device());

    TORCH_CHECK(key.is_cuda() && value.is_cuda() && slot_mapping.is_cuda() && k_cache.is_cuda() && v_cache.is_cuda() &&
                    k_scales.is_cuda() && v_scales.is_cuda(),
                "所有输入必须在 CUDA 上");
    TORCH_CHECK(std::isfinite(qmin) && std::isfinite(qmax) && qmin < qmax, "qmin/qmax 必须是有限数且 qmin < qmax");
    TORCH_CHECK(key.scalar_type() == at::kHalf || key.scalar_type() == at::kBFloat16,
                "key/value 必须同为 FP16 或 BF16");
    TORCH_CHECK(value.scalar_type() == key.scalar_type(), "key/value dtype 必须一致");
    TORCH_CHECK(key.sizes() == value.sizes() && key.dim() == 3, "key/value 必须同 shape 且为 [tokens, heads, dim]");
    TORCH_CHECK(key.stride(-1) == 1 && value.stride(-1) == 1, "key/value 最后一维必须连续");
    TORCH_CHECK(k_cache.scalar_type() == at::kChar && v_cache.scalar_type() == at::kChar,
                "INT8 KV payload 必须为 signed torch.int8");
    TORCH_CHECK(k_cache.sizes() == v_cache.sizes() && k_cache.dim() == 4, "K/V payload 必须同 shape 且为四维");
    TORCH_CHECK(k_cache.size(2) == key.size(1) && k_cache.size(3) == key.size(2),
                "key/value 的 heads、dim 必须匹配 payload");
    TORCH_CHECK(k_cache.is_contiguous() && v_cache.is_contiguous(), "INT8 KV payload 必须连续");
    auto expect_scale_shape = [&](const at::Tensor &scales, const char *name) {
        TORCH_CHECK(scales.dim() == 3 && scales.size(0) == k_cache.size(0) && scales.size(1) == k_cache.size(1) &&
                        scales.size(2) == k_cache.size(2),
                    name, " shape 必须等于 payload.shape[:-1]");
    };
    expect_scale_shape(k_scales, "k_scales");
    expect_scale_shape(v_scales, "v_scales");
    TORCH_CHECK(k_scales.scalar_type() == at::kFloat && v_scales.scalar_type() == at::kFloat &&
                    k_scales.is_contiguous() && v_scales.is_contiguous(),
                "K/V 缩放页必须连续且为 float32");
    TORCH_CHECK(slot_mapping.scalar_type() == at::kInt && slot_mapping.numel() == key.size(0),
                "slot_mapping 必须为长度等于 token 数的 int32 tensor");
    TORCH_CHECK(std::isfinite(score_eps) && score_eps > 0.0, "score_eps 必须是正有限数");
    TORCH_CHECK(std::isfinite(scale_min) && scale_min > 0.0, "scale_min 必须是正有限数");

    const int num_tokens = static_cast<int>(key.size(0));
    const int num_kv_heads = static_cast<int>(key.size(1));
    const int head_dim = static_cast<int>(key.size(2));
    TORCH_CHECK(head_dim <= kScalarThreads * kMaxPerScalarThread, "head_dim=", head_dim,
                " 超出 CUDA backend 单线程寄存器缓存上限 ", kScalarThreads * kMaxPerScalarThread);

    const bool has_score = score_sum.has_value();
    at::Tensor score_sum_tensor;
    if (has_score) {
        score_sum_tensor = score_sum.value();
        TORCH_CHECK(score_sum_tensor.scalar_type() == at::kFloat, "score_sum 必须为 float32");
        TORCH_CHECK(score_sum_tensor.dim() == 3 && score_sum_tensor.is_contiguous() &&
                        score_sum_tensor.size(0) == k_cache.size(0) && score_sum_tensor.size(1) == k_cache.size(1) &&
                        score_sum_tensor.size(2) == k_cache.size(2),
                    "score_sum 必须为连续 [num_blocks, block_size, kv_heads]");
        TORCH_CHECK(score_sum_tensor.device() == key.device(), "score_sum 必须与输入位于同一 CUDA device");
    }
    if (num_tokens == 0) {
        return;
    }

    const dim3 grid(num_tokens, num_kv_heads);
    const auto stream = at::cuda::getCurrentCUDAStream();

    AT_DISPATCH_SWITCH(
        key.scalar_type(), "store_int8_cuda", AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES([&] {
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
            const int store_bytes = lane_vector_bytes(reinterpret_cast<uintptr_t>(k_cache.data_ptr<int8_t>()) |
                                                      reinterpret_cast<uintptr_t>(v_cache.data_ptr<int8_t>()) |
                                                      static_cast<uintptr_t>(head_dim) | static_cast<uintptr_t>(count));
            const bool use_warp_vector_path =
                head_dim % kWarpThreads == 0 && count >= 2 && (count & (count - 1)) == 0 &&
                load_bytes >= lane_vector_required_bytes(count, static_cast<int>(sizeof(scalar_t))) &&
                store_bytes >= lane_vector_required_bytes(count, 1);
            auto launch_warp = [&](auto first_layer_tag) {
                constexpr bool kIsFirstLayer = decltype(first_layer_tag)::value;
                store_int8_warp_kernel<scalar_t, kIsFirstLayer><<<grid, kWarpThreads, 0, stream>>>(
                    key.data_ptr<scalar_t>(), value.data_ptr<scalar_t>(), slot_mapping.data_ptr<int32_t>(),
                    k_cache.data_ptr<int8_t>(), v_cache.data_ptr<int8_t>(), k_scales.data_ptr<float>(),
                    v_scales.data_ptr<float>(), has_score ? score_sum_tensor.data_ptr<float>() : nullptr, num_kv_heads,
                    head_dim, key.stride(0), key.stride(1), value.stride(0), value.stride(1), static_cast<float>(qmin),
                    static_cast<float>(qmax), static_cast<float>(scale_min), static_cast<float>(score_eps), has_score);
            };
            auto launch_scalar = [&](auto first_layer_tag) {
                constexpr bool kIsFirstLayer = decltype(first_layer_tag)::value;
                store_int8_scalar_kernel<scalar_t, kIsFirstLayer><<<grid, kScalarThreads, 0, stream>>>(
                    key.data_ptr<scalar_t>(), value.data_ptr<scalar_t>(), slot_mapping.data_ptr<int32_t>(),
                    k_cache.data_ptr<int8_t>(), v_cache.data_ptr<int8_t>(), k_scales.data_ptr<float>(),
                    v_scales.data_ptr<float>(), has_score ? score_sum_tensor.data_ptr<float>() : nullptr, num_kv_heads,
                    head_dim, key.stride(0), key.stride(1), value.stride(0), value.stride(1), static_cast<float>(qmin),
                    static_cast<float>(qmax), static_cast<float>(scale_min), static_cast<float>(score_eps), has_score);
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

// operators.kv_cache.cuda 的 PyTorch extension 绑定。

#include <torch/extension.h>

namespace nano_kv_cache {

/// \brief Materialize int8/E4M3FN paged KV plus scales to fp16/bf16 contiguous blocks.
std::tuple<at::Tensor, at::Tensor> materialize_quantized_cuda(const at::Tensor &k_cache, const at::Tensor &v_cache,
                                                              const at::Tensor &k_scales, const at::Tensor &v_scales,
                                                              const at::Tensor &block_table, at::ScalarType out_dtype);

/// \brief Scatter FP16/BF16 K/V 到分页 KV cache。
/// \param key/value (tokens, kv_heads, head_dim) fp16/bf16。
/// \param slot_mapping (tokens) int32, -1 表示不写入。
/// \param k_cache/v_cache (num_blocks, block_size, kv_heads, head_dim)，与 key/value 同 dtype。
void store_fp16_cuda(const at::Tensor &key, const at::Tensor &value, const at::Tensor &slot_mapping,
                     at::Tensor &k_cache, at::Tensor &v_cache, const c10::optional<at::Tensor> &score_sum,
                     double score_eps, bool is_first_layer);

/// \brief 融合量化 K/V 到 scale-only FP8 E4M3FN 分页 KV cache。
void store_fp8_cuda(const at::Tensor &key, const at::Tensor &value, const at::Tensor &slot_mapping, at::Tensor &k_cache,
                    at::Tensor &v_cache, at::Tensor &k_scales, at::Tensor &v_scales,
                    const c10::optional<at::Tensor> &score_sum, double qmin, double qmax, double score_eps,
                    double scale_min, bool is_first_layer);

/// \brief 融合 Qwen3 decode Q/K Norm、RoPE 与 INT8 KV 写入，返回原地 Q view。
at::Tensor fused_qk_norm_rope_quant_store_cuda(at::Tensor &qkv, const at::Tensor &positions, const at::Tensor &q_weight,
                                               const at::Tensor &k_weight, double eps, const at::Tensor &cos_sin_cache,
                                               const at::Tensor &slots, at::Tensor &k_cache, at::Tensor &v_cache,
                                               at::Tensor &k_scales, at::Tensor &v_scales,
                                               const c10::optional<at::Tensor> &score_sum, double qmin, double qmax,
                                               double scale_min, double score_eps, bool is_first_layer);

/// \brief 融合量化 K/V 到 scale-only 对称 INT8 分页 KV cache。
/// \param key/value (tokens, kv_heads, head_dim) fp16/bf16。
/// \param slot_mapping (tokens) int32, -1 表示不写入。
/// \param k_cache/v_cache (num_blocks, block_size, kv_heads, head_dim) signed int8。
/// \param k_scales/v_scales payload.shape[:-1] float32。
/// \param score_sum 可选 float32 驱逐分数目标。
/// \param qmin 逻辑量化区间下界，由 Python 侧 myvllm.engine.kv_quant.quant_bounds()
///     传入，本文件不重复硬编码。
/// \param qmax 逻辑量化区间上界，同上。
/// \param score_eps 驱逐分母下限。
/// \param scale_min 对称量化 scale 下限。
void store_int8_cuda(const at::Tensor &key, const at::Tensor &value, const at::Tensor &slot_mapping,
                     at::Tensor &k_cache, at::Tensor &v_cache, at::Tensor &k_scales, at::Tensor &v_scales,
                     const c10::optional<at::Tensor> &score_sum, double qmin, double qmax, double score_eps,
                     double scale_min, bool is_first_layer);

}  // namespace nano_kv_cache

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "nano-vllm-opt native KV store and fused Qwen3 decode preprocessing backend";
    m.def("materialize_quantized", &nano_kv_cache::materialize_quantized_cuda, py::arg("k_cache"), py::arg("v_cache"),
          py::arg("k_scales"), py::arg("v_scales"), py::arg("block_table"), py::arg("out_dtype"));
    m.def("store_fp16", &nano_kv_cache::store_fp16_cuda, py::arg("key"), py::arg("value"), py::arg("slot_mapping"),
          py::arg("k_cache"), py::arg("v_cache"), py::arg("score_sum") = py::none(), py::arg("score_eps") = 1e-6,
          py::arg("is_first_layer") = true);
    m.def("store_fp8", &nano_kv_cache::store_fp8_cuda, py::arg("key"), py::arg("value"), py::arg("slot_mapping"),
          py::arg("k_cache"), py::arg("v_cache"), py::arg("k_scales"), py::arg("v_scales"),
          py::arg("score_sum") = py::none(), py::arg("qmin"), py::arg("qmax"), py::arg("score_eps"),
          py::arg("scale_min"), py::arg("is_first_layer") = true);
    m.def("fused_qk_norm_rope_quant_store", &nano_kv_cache::fused_qk_norm_rope_quant_store_cuda, py::arg("qkv"),
          py::arg("positions"), py::arg("q_weight"), py::arg("k_weight"), py::arg("eps"), py::arg("cos_sin_cache"),
          py::arg("slot_mapping"), py::arg("k_cache"), py::arg("v_cache"), py::arg("k_scales"), py::arg("v_scales"),
          py::arg("score_sum") = py::none(), py::arg("qmin"), py::arg("qmax"), py::arg("scale_min"),
          py::arg("score_eps"), py::arg("is_first_layer") = true);
    m.def("store_int8", &nano_kv_cache::store_int8_cuda, py::arg("key"), py::arg("value"), py::arg("slot_mapping"),
          py::arg("k_cache"), py::arg("v_cache"), py::arg("k_scales"), py::arg("v_scales"),
          py::arg("score_sum") = py::none(), py::arg("qmin"), py::arg("qmax"), py::arg("score_eps"),
          py::arg("scale_min"), py::arg("is_first_layer") = true);
}
