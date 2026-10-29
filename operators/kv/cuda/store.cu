// KV 原精度 scatter 与 FP8 量化写入共用一个 CUDA extension。

#include "../../common/cuda/block_reduce.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <torch/types.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace nano_kv_cache {
namespace {

constexpr int kThreads = 256;

// 一个 CTA = 一个 token，每线程轮转行内元素。
// 原样 scatter，不量化、不归约；输入保留 token stride，目标行连续。
template <typename scalar_t>
__global__ void store_fp16_kernel(const scalar_t *__restrict__ key, const scalar_t *__restrict__ value,
                                  const int32_t *__restrict__ slot_mapping, scalar_t *__restrict__ k_cache,
                                  scalar_t *__restrict__ v_cache, int64_t key_stride_t, int64_t value_stride_t,
                                  int row_width) {
    const int token = blockIdx.x;
    const int32_t slot = slot_mapping[token];
    if (slot == -1) return;
    const int64_t src_k = static_cast<int64_t>(token) * key_stride_t;
    const int64_t src_v = static_cast<int64_t>(token) * value_stride_t;
    const int64_t dst = static_cast<int64_t>(slot) * row_width;
    for (int offset = threadIdx.x; offset < row_width; offset += blockDim.x) {
        k_cache[dst + offset] = key[src_k + offset];
        v_cache[dst + offset] = value[src_v + offset];
    }
}

void check_store_fp16_inputs(const at::Tensor &key, const at::Tensor &value, const at::Tensor &slot_mapping,
                             const at::Tensor &k_cache, const at::Tensor &v_cache) {
    TORCH_CHECK(key.is_cuda() && value.is_cuda() && slot_mapping.is_cuda() && k_cache.is_cuda() && v_cache.is_cuda(),
                "operators.kv.cuda.store_fp16 requires CUDA tensors");
    TORCH_CHECK(key.device() == value.device() && key.device() == slot_mapping.device() &&
                    key.device() == k_cache.device() && key.device() == v_cache.device(),
                "operators.kv.cuda.store_fp16 requires all tensors on one CUDA device");
    TORCH_CHECK(key.scalar_type() == at::kHalf || key.scalar_type() == at::kBFloat16,
                "operators.kv.cuda.store_fp16 only supports fp16/bf16 key/value");
    TORCH_CHECK(value.scalar_type() == key.scalar_type() && k_cache.scalar_type() == key.scalar_type() &&
                    v_cache.scalar_type() == key.scalar_type(),
                "operators.kv.cuda.store_fp16 requires key/value/cache to share dtype");
    TORCH_CHECK(key.dim() == 3 && value.sizes() == key.sizes(),
                "key/value must share [tokens, kv_heads, head_dim] shape");
    TORCH_CHECK(k_cache.dim() == 4 && v_cache.sizes() == k_cache.sizes(),
                "k_cache/v_cache must share [blocks, block_size, kv_heads, head_dim] shape");
    TORCH_CHECK(k_cache.size(2) == key.size(1) && k_cache.size(3) == key.size(2),
                "cache kv_heads/head_dim must match key/value");
    TORCH_CHECK(
        key.stride(2) == 1 && key.stride(1) == key.size(2) && value.stride(2) == 1 && value.stride(1) == value.size(2),
        "key/value token rows must have contiguous [kv_heads, head_dim] layout");
    TORCH_CHECK(k_cache.is_contiguous() && v_cache.is_contiguous(),
                "operators.kv.cuda.store_fp16 requires contiguous caches");
    // slot_mapping 按连续元素寻址，不能接受带 stride 的视图。
    TORCH_CHECK(slot_mapping.scalar_type() == at::kInt && slot_mapping.dim() == 1 &&
                    slot_mapping.numel() == key.size(0) && slot_mapping.is_contiguous(),
                "slot_mapping must be contiguous int32 [tokens]");
}

}  // namespace

/// \brief 在当前 CUDA stream 将 FP16/BF16 K/V scatter 到连续分页 payload。
/// \param key/value 同卡 CUDA [tokens, kv_heads, head_dim] FP16/BF16，head_dim 连续。
/// \param slot_mapping 同卡 CUDA int32 [tokens]，-1 不写。
/// \param k_cache/v_cache 同卡连续 [blocks, block_size, kv_heads, head_dim]，原地修改。
/// \throws 输入的 device、dtype、shape 或 stride 不合法时 TORCH_CHECK；不切换 backend。
void store_fp16_cuda(const at::Tensor &key, const at::Tensor &value, const at::Tensor &slot_mapping,
                     at::Tensor &k_cache, at::Tensor &v_cache) {
    const at::cuda::CUDAGuard guard(key.device());
    check_store_fp16_inputs(key, value, slot_mapping, k_cache, v_cache);
    if (key.size(0) == 0) return;
    const int row_width = static_cast<int>(key.size(1) * key.size(2));
    const auto stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_SWITCH(
        key.scalar_type(), "store_fp16_cuda", AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES([&] {
            store_fp16_kernel<scalar_t><<<key.size(0), kThreads, 0, stream>>>(
                key.data_ptr<scalar_t>(), value.data_ptr<scalar_t>(), slot_mapping.data_ptr<int32_t>(),
                k_cache.data_ptr<scalar_t>(), v_cache.data_ptr<scalar_t>(), key.stride(0), value.stride(0), row_width);
        }));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {

// 按同一个 (slot, head) 写 FP8 payload 与 FP32 scale，两条写入路径使用同一量化规则。
using payload_t = __nv_fp8_e4m3;

/// \brief 向量 absmax 的逐元素累积：非有限元素把结果置为 +inf，调用方据此判定整条向量 invalid。
///
/// fmaxf 对 NaN 是 ignore-NaN 语义，直接累积会丢掉 NaN，只让含它的元素在 clamp 后错误收敛到 qmin。
__device__ __forceinline__ float absmax_with_nonfinite(float absmax, float value) {
    return isfinite(value) ? fmaxf(absmax, fabsf(value)) : HUGE_VALF;
}

__device__ __forceinline__ float fp8_scale(float absmax, float qmax, float scale_min, bool invalid) {
    return invalid ? 1.0f : fmaxf(__fdiv_rn(absmax, qmax), scale_min);
}

__device__ __forceinline__ payload_t quantize_fp8(float value, float scale, float qmin, float qmax, bool invalid) {
    const float quantized = invalid ? 0.0f : fminf(fmaxf(__fdiv_rn(value, scale), qmin), qmax);
    return __nv_fp8_e4m3(quantized);
}

// FP8 warp store 的向量搬运：lane l 独占 [l*count,(l+1)*count)。
// host 检查共同对齐 -> 选 16/8/4/2 B 拷贝，不改变内容。
// count 须为 2 的幂；不满足长度或对齐条件时，调用方不能选择 warp 路径。

/// \brief 基址、stride 字节数与 lane 字节数按位或；末尾零位给出共同对齐，最多 16 B。
inline int lane_vector_bytes(uintptr_t mask) {
    if ((mask & 15u) == 0u) return 16;
    if ((mask & 7u) == 0u) return 8;
    if ((mask & 3u) == 0u) return 4;
    if ((mask & 1u) == 0u) return 2;
    return 1;
}

/// \brief count 为 2 的幂时，整段拷贝所需的对齐字节数，最多 16 B；调用方校验 count。
inline int lane_vector_required_bytes(int count, int elem_bytes) {
    return std::min(16, count * elem_bytes);
}

/// \brief 按 16/8/4/2 B 级联拷贝 count 个 T，不改变内容。
/// count 须为 2 的幂且总长至少 2 B（不支持单字节拷贝）。
/// src/dst 均按 lane_vector_required_bytes 对齐；至少一侧是 alignas(16) 的 lane 局部数组。
template <typename T>
__device__ __forceinline__ void copy_lane_vector(T *dst, const T *src, int count) {
    constexpr int kPerU4 = 16 / static_cast<int>(sizeof(T));
    constexpr int kPerU2 = 8 / static_cast<int>(sizeof(T));
    constexpr int kPerU32 = 4 / static_cast<int>(sizeof(T));
    constexpr int kPerU16 = 2 / static_cast<int>(sizeof(T));
    char *out = reinterpret_cast<char *>(dst);
    const char *in = reinterpret_cast<const char *>(src);

    int i = 0;
    for (; i + kPerU4 <= count; i += kPerU4) {
        *reinterpret_cast<uint4 *>(out + i * sizeof(T)) = *reinterpret_cast<const uint4 *>(in + i * sizeof(T));
    }
    if (i + kPerU2 <= count) {
        *reinterpret_cast<uint2 *>(out + i * sizeof(T)) = *reinterpret_cast<const uint2 *>(in + i * sizeof(T));
        i += kPerU2;
    }
    if (i + kPerU32 <= count) {
        *reinterpret_cast<uint32_t *>(out + i * sizeof(T)) = *reinterpret_cast<const uint32_t *>(in + i * sizeof(T));
        i += kPerU32;
    }
    if (kPerU16 >= 1 && i + kPerU16 <= count) {
        *reinterpret_cast<uint16_t *>(out + i * sizeof(T)) = *reinterpret_cast<const uint16_t *>(in + i * sizeof(T));
    }
}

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
static_assert(sizeof(payload_t) == 1,
              "warp 路径的 store 对齐按 1 字节 payload 推导");

// warp 路径：一个满 warp = 一个 (token,kv_head)，只用 shuffle，无 shared/barrier。
template <typename scalar_t>
__global__ void store_quantized_warp_kernel(const scalar_t *__restrict__ key, const scalar_t *__restrict__ value,
                                            const int32_t *__restrict__ slot_mapping,
                                            payload_t *__restrict__ k_cache,
                                            payload_t *__restrict__ v_cache,
                                            float *__restrict__ k_scales, float *__restrict__ v_scales,
                                            int num_kv_heads, int head_dim,
                                            int64_t stride_kt, int64_t stride_kh, int64_t stride_vt, int64_t stride_vh,
                                            float qmin, float qmax, float scale_min) {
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
    const float key_scale = fp8_scale(key_absmax, qmax, scale_min, key_invalid);
    const float value_scale = fp8_scale(value_absmax, qmax, scale_min, value_invalid);

    // 阶段 3: 量化写页；qmin/qmax 由 wrapper 的 quant_bounds() 提供。
    alignas(16) payload_t key_quantized[kMaxPerWarpLane];    // (count,) 只前 count 项有效
    alignas(16) payload_t value_quantized[kMaxPerWarpLane];  // 同 key_quantized
#pragma unroll
    for (int i = 0; i < kMaxPerWarpLane; ++i) {
        if (i < count) {
            key_quantized[i] = quantize_fp8(static_cast<float>(key_local[i]), key_scale, qmin, qmax, key_invalid);
            value_quantized[i] =
                quantize_fp8(static_cast<float>(value_local[i]), value_scale, qmin, qmax, value_invalid);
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
template <typename scalar_t>
__global__ void store_quantized_scalar_kernel(
    const scalar_t *__restrict__ key, const scalar_t *__restrict__ value, const int32_t *__restrict__ slot_mapping,
    payload_t *__restrict__ k_cache, payload_t *__restrict__ v_cache,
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
    const float key_scale = fp8_scale(key_absmax, qmax, scale_min, key_invalid);
    const float value_scale = fp8_scale(value_absmax, qmax, scale_min, value_invalid);

    // 阶段 3: 量化并写回。
    const int64_t payload_base = (static_cast<int64_t>(slot) * num_kv_heads + kv_head) * head_dim;
    const int64_t scale_offset = static_cast<int64_t>(slot) * num_kv_heads + kv_head;
    int index = 0;
#pragma unroll
    for (int d = threadIdx.x; d < head_dim; d += kScalarThreads, ++index) {
        k_cache[payload_base + d] = quantize_fp8(key_local[index], key_scale, qmin, qmax, key_invalid);
        v_cache[payload_base + d] = quantize_fp8(value_local[index], value_scale, qmin, qmax, value_invalid);
    }
    if (threadIdx.x == 0) {
        k_scales[scale_offset] = key_scale;
        v_scales[scale_offset] = value_scale;
    }
}

}  // namespace

/// \brief 将 FP16/BF16 K/V 量化并 scatter 到 scale-only E4M3FN 分页存储。
/// \param k_cache/v_cache 连续 E4M3FN (num_blocks, block_size, kv_heads, head_dim)，原地修改。
///
/// 当前 CUDA stream 异步执行，可被 CUDA graph 捕获；payload 为
/// clamp(x/scale, qmin, qmax) 后经 __nv_fp8_e4m3 构造转换。
void store_fp8_cuda(const at::Tensor &key, const at::Tensor &value, const at::Tensor &slot_mapping, at::Tensor &k_cache,
                    at::Tensor &v_cache, at::Tensor &k_scales, at::Tensor &v_scales,
                    double qmin, double qmax, double scale_min) {
    constexpr auto name = "store_fp8";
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
    TORCH_CHECK(k_cache.scalar_type() == at::kFloat8_e4m3fn && v_cache.scalar_type() == at::kFloat8_e4m3fn, name,
                ": FP8 KV payload 必须为 torch.float8_e4m3fn");
    TORCH_CHECK(k_cache.sizes() == v_cache.sizes() && k_cache.dim() == 4, name, ": K/V payload 必须同 shape 且为四维");
    TORCH_CHECK(k_cache.size(2) == key.size(1) && k_cache.size(3) == key.size(2), name,
                ": key/value 的 heads、dim 必须匹配 payload");
    TORCH_CHECK(k_cache.is_contiguous() && v_cache.is_contiguous(), name, ": FP8 KV payload 必须连续");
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
        key.scalar_type(), "store_fp8", AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES([&] {
            // warp 路径要求 head_dim 能被 32 整除、每 lane 的 count 是 2 的幂（否则分块级联
            // 会降到更窄的宽度，与下面校验的需求不是同一个数），且读写两侧的实际地址都对齐
            // 到级联会用到的宽度。非连续输入或形状不满足时整体改走 scalar kernel——两条路径
            // 逐位等价，不是精度或格式上的降级。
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
            auto kernel = use_warp_vector_path ? store_quantized_warp_kernel<scalar_t>
                                              : store_quantized_scalar_kernel<scalar_t>;
            const int threads = use_warp_vector_path ? kWarpThreads : kScalarThreads;
            kernel<<<grid, threads, 0, stream>>>(
                key.data_ptr<scalar_t>(), value.data_ptr<scalar_t>(), slot_mapping.data_ptr<int32_t>(),
                k_payload, v_payload, k_scales.data_ptr<float>(), v_scales.data_ptr<float>(),
                num_kv_heads, head_dim, key.stride(0), key.stride(1), value.stride(0), value.stride(1),
                static_cast<float>(qmin), static_cast<float>(qmax), static_cast<float>(scale_min));
        }));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace nano_kv_cache

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "nano-vllm-opt native paged KV store backend";
    m.def("store_fp16", &nano_kv_cache::store_fp16_cuda, py::arg("key"), py::arg("value"), py::arg("slot_mapping"),
          py::arg("k_cache"), py::arg("v_cache"));
    m.def("store_fp8", &nano_kv_cache::store_fp8_cuda, py::arg("key"), py::arg("value"), py::arg("slot_mapping"),
          py::arg("k_cache"), py::arg("v_cache"), py::arg("k_scales"), py::arg("v_scales"),
          py::arg("qmin"), py::arg("qmax"), py::arg("scale_min"));
}
