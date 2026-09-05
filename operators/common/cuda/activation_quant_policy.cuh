#pragma once

// Activation INT8/FP8 的数值 policy。
//
// 此文件只定义 scale 与 payload conversion 的数值契约；block/warp 归约见同目录
// block_reduce.cuh，线程映射与 shared-memory 布局由各 producer 或 standalone quant kernel
// 保持本地控制。它不适用于 KV quantization：KV 的 rounding、最小 scale 与 non-finite
// collapse 是独立契约。

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace nano_activation_quant {

// BF16 subnormal 行的 scale 可使 reciprocal 溢出。此时必须直接除法，避免 0 * Inf
// 进入后续 clamp，同时保持小值的正确舍入比例。
__device__ __forceinline__ float quant_ratio(float value, float scale, float inv_scale) {
    return isfinite(inv_scale) ? value * inv_scale : __fdiv_rn(value, scale);
}

constexpr float kSymmetricInt8Max = 127.0f;

// 全零 activation 行使用 unit scale，避免低精度 epsilon 下溢后产生 Inf。
__device__ __forceinline__ float symmetric_scale(float absmax) {
    return absmax == 0.0f ? 1.0f : absmax / kSymmetricInt8Max;
}

__device__ __forceinline__ int8_t quantize_symmetric(float value, float scale, float inv_scale) {
    const float q = fminf(fmaxf(rintf(quant_ratio(value, scale, inv_scale)), -kSymmetricInt8Max), kSymmetricInt8Max);
    return static_cast<int8_t>(q);
}

constexpr float kFp8E4M3Max = 448.0f;

// 使用 __fdiv_rn 固定 scale 的正确舍入口径，不能由编译器替换为倒数乘法。
__device__ __forceinline__ float fp8_scale(float absmax) {
    return absmax == 0.0f ? 1.0f : __fdiv_rn(absmax, kFp8E4M3Max);
}

// NaN 保留给 E4M3 conversion；+-Inf 饱和为 E4M3 的最大有限值，不参与 scale 的 NaN
// 污染由各 execution primitive 的 absmax reduction 以 fmaxf 保证。
__device__ __forceinline__ __nv_fp8_e4m3 quantize_fp8(float value, float scale, float inv_scale) {
    if (value != value) {
        return __nv_fp8_e4m3(value);
    }
    if (value == INFINITY) {
        return __nv_fp8_e4m3(kFp8E4M3Max);
    }
    if (value == -INFINITY) {
        return __nv_fp8_e4m3(-kFp8E4M3Max);
    }
    return __nv_fp8_e4m3(
        fminf(fmaxf(quant_ratio(value, scale, inv_scale), -kFp8E4M3Max), kFp8E4M3Max));
}

struct Int8Policy {
    using payload_t = int8_t;

    __device__ __forceinline__ static float scale(float absmax) { return symmetric_scale(absmax); }
    __device__ __forceinline__ static payload_t quantize(float value, float scale, float inv_scale) {
        return quantize_symmetric(value, scale, inv_scale);
    }
};

struct Fp8Policy {
    using payload_t = __nv_fp8_e4m3;

    __device__ __forceinline__ static float scale(float absmax) { return fp8_scale(absmax); }
    __device__ __forceinline__ static payload_t quantize(float value, float scale, float inv_scale) {
        return quantize_fp8(value, scale, inv_scale);
    }
};

}  // namespace nano_activation_quant
