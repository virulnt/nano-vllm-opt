// K/V 量化并写入分页缓存。
//
//   K/V (token, head) --+-> absmax -> scale --+
//                      |                    +-> 量化 payload
//                      +--------------------+
//
// payload 与 scale 按同一个 (slot, head) 写入分页缓存。
//
// 对齐且可均分时用一个 warp，否则用 128 线程处理尾元素；两者 payload/scale 逐位相同，
// FP8 的数值规则由 KVFp8Policy 决定。
// slot=-1 不写；非有限向量写 scale=1、payload=0。不支持的输入报错。

#include "kv_quant_policy.cuh"
#include "lane_vector.cuh"
#include "../../common/cuda/block_reduce.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp8.h>
#include <torch/types.h>

#include <cmath>
#include <cstdint>

namespace nano_kv_cache {

namespace {

using nano_reduce::block_reduce;
using nano_reduce::kMaxWarps;
using nano_reduce::MaxOp;
using nano_reduce::warp_reduce;

constexpr int kScalarThreads = 128;
constexpr int kMaxPerScalarThread = 8;
constexpr int kWarpThreads = 32;
constexpr int kMaxPerWarpLane = 32;

static_assert(sizeof(c10::Float8_e4m3fn) == sizeof(__nv_fp8_e4m3),
              "PyTorch and CUDA E4M3FN payloads must share a one-byte ABI");
static_assert(sizeof(KVFp8Policy::payload_t) == 1,
              "warp 路径的 store 对齐按 1 字节 payload 推导");

// warp 路径：一个满 warp = 一个 (token,kv_head)，只用 shuffle，无 shared/barrier。
template <typename scalar_t, typename Policy>
__global__ void store_quantized_warp_kernel(const scalar_t *__restrict__ key, const scalar_t *__restrict__ value,
                                            const int32_t *__restrict__ slot_mapping,
                                            typename Policy::payload_t *__restrict__ k_cache,
                                            typename Policy::payload_t *__restrict__ v_cache,
                                            float *__restrict__ k_scales, float *__restrict__ v_scales,
                                            int num_kv_heads, int head_dim,
                                            int64_t stride_kt, int64_t stride_kh, int64_t stride_vt, int64_t stride_vh,
                                            float qmin, float qmax, float scale_min) {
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

    // 阶段 2: absmax -> scale；NaN/Inf 置 +Inf 哨兵，拒绝整个向量。
    float key_absmax = 0.0f, value_absmax = 0.0f;
#pragma unroll
    for (int i = 0; i < kMaxPerWarpLane; ++i) {
        if (i < count) {
            const float key_value = static_cast<float>(key_local[i]);
            const float value_value = static_cast<float>(value_local[i]);
            key_absmax = absmax_with_nonfinite(key_absmax, key_value);
            value_absmax = absmax_with_nonfinite(value_absmax, value_value);
        }
    }
    key_absmax = warp_reduce(key_absmax, MaxOp{});
    value_absmax = warp_reduce(value_absmax, MaxOp{});
    // invalid 向量统一编码为 scale=1、payload=0。
    const bool key_invalid = !isfinite(key_absmax);
    const bool value_invalid = !isfinite(value_absmax);
    const float key_scale = Policy::scale(key_absmax, qmax, scale_min, key_invalid);
    const float value_scale = Policy::scale(value_absmax, qmax, scale_min, value_invalid);

    // 阶段 3: 按 Policy 量化写页；qmin/qmax 由 wrapper 的 quant_bounds() 提供。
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

// 标量路径：处理无法均分或未对齐的 head，128 线程轮转各维度并缓存输入。
// 数值同 warp 路径，只把 shuffle 换成 block_reduce。
template <typename scalar_t, typename Policy>
__global__ void store_quantized_scalar_kernel(
    const scalar_t *__restrict__ key, const scalar_t *__restrict__ value, const int32_t *__restrict__ slot_mapping,
    typename Policy::payload_t *__restrict__ k_cache, typename Policy::payload_t *__restrict__ v_cache,
    float *__restrict__ k_scales, float *__restrict__ v_scales, int num_kv_heads,
    int head_dim, int64_t stride_kt, int64_t stride_kh, int64_t stride_vt, int64_t stride_vh, float qmin, float qmax,
    float scale_min) {
    __shared__ float scratch[kMaxWarps];
    const int token = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int32_t slot = slot_mapping[token];
    if (slot == -1) return;
    const scalar_t *key_row = key + static_cast<int64_t>(token) * stride_kt + static_cast<int64_t>(kv_head) * stride_kh;
    const scalar_t *value_row =
        value + static_cast<int64_t>(token) * stride_vt + static_cast<int64_t>(kv_head) * stride_vh;

    // 阶段 1-2: 载入并求 absmax；非有限判定同 warp kernel。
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
        key_absmax = absmax_with_nonfinite(key_absmax, key_value);
        value_absmax = absmax_with_nonfinite(value_absmax, value_value);
    }
    key_absmax = block_reduce(key_absmax, 0.0f, scratch, MaxOp{});
    value_absmax = block_reduce(value_absmax, 0.0f, scratch, MaxOp{});
    const bool key_invalid = !isfinite(key_absmax), value_invalid = !isfinite(value_absmax);
    const float key_scale = Policy::scale(key_absmax, qmax, scale_min, key_invalid);
    const float value_scale = Policy::scale(value_absmax, qmax, scale_min, value_invalid);

    // 阶段 3: 量化并写回。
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

// host 入口：校验 -> 按对齐和维度选择 warp/标量路径。
template <typename Policy>
void store_quantized_cuda_impl(const char *name, const char *label, at::ScalarType payload_dtype,
                               const char *payload_name, const at::Tensor &key, const at::Tensor &value,
                               const at::Tensor &slot_mapping, at::Tensor &k_cache, at::Tensor &v_cache,
                               at::Tensor &k_scales, at::Tensor &v_scales,
                               double qmin, double qmax, double scale_min) {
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
    // slot_mapping 按连续元素寻址，不能接受带 stride 的视图。
    TORCH_CHECK(slot_mapping.scalar_type() == at::kInt && slot_mapping.dim() == 1 &&
                    slot_mapping.numel() == key.size(0) && slot_mapping.is_contiguous(),
                name, ": slot_mapping 必须为长度等于 token 数的连续 int32 tensor");
    TORCH_CHECK(std::isfinite(scale_min) && scale_min > 0.0, name, ": scale_min 必须是正有限数");

    const int num_tokens = static_cast<int>(key.size(0));
    const int num_kv_heads = static_cast<int>(key.size(1));
    const int head_dim = static_cast<int>(key.size(2));
    TORCH_CHECK(head_dim <= kScalarThreads * kMaxPerScalarThread, name, ": head_dim=", head_dim,
                " 超出 CUDA backend 单线程寄存器缓存上限 ", kScalarThreads * kMaxPerScalarThread);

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
            auto kernel = use_warp_vector_path ? store_quantized_warp_kernel<scalar_t, Policy>
                                               : store_quantized_scalar_kernel<scalar_t, Policy>;
            const int threads = use_warp_vector_path ? kWarpThreads : kScalarThreads;
            kernel<<<grid, threads, 0, stream>>>(
                key.data_ptr<scalar_t>(), value.data_ptr<scalar_t>(), slot_mapping.data_ptr<int32_t>(),
                k_payload, v_payload, k_scales.data_ptr<float>(), v_scales.data_ptr<float>(),
                num_kv_heads, head_dim, key.stride(0), key.stride(1), value.stride(0), value.stride(1),
                static_cast<float>(qmin), static_cast<float>(qmax), static_cast<float>(scale_min));
        }));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace


/// \brief 将 FP16/BF16 K/V 量化并 scatter 到 scale-only E4M3FN 分页存储。
/// \param k_cache/v_cache 连续 E4M3FN (num_blocks, block_size, kv_heads, head_dim)，原地修改。
///
/// 当前 CUDA stream 异步执行，可被 CUDA graph 捕获；payload 为
/// clamp(x/scale, qmin, qmax) 后经 __nv_fp8_e4m3 构造转换（见 KVFp8Policy）。
void store_fp8_cuda(const at::Tensor &key, const at::Tensor &value, const at::Tensor &slot_mapping, at::Tensor &k_cache,
                    at::Tensor &v_cache, at::Tensor &k_scales, at::Tensor &v_scales,
                    double qmin, double qmax,
                    double scale_min) {
    store_quantized_cuda_impl<KVFp8Policy>("store_fp8", "FP8", at::kFloat8_e4m3fn, "torch.float8_e4m3fn", key, value,
                                           slot_mapping, k_cache, v_cache, k_scales, v_scales, qmin, qmax,
                                           scale_min);
}

}  // namespace nano_kv_cache
