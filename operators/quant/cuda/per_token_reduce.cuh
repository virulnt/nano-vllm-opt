#pragma once

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>

namespace nano_quant {

constexpr int kWarpSize = 32;
constexpr int kMaxWarps = 32;

__device__ __forceinline__ float warp_reduce_max(float value) {
#pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset));
    }
    return value;
}

// block max：warp 内归约，再由 warp 0 汇总。
__device__ __forceinline__ float block_reduce_max(float value, float *scratch) {
    const int lane = threadIdx.x % kWarpSize;
    const int warp = threadIdx.x / kWarpSize;
    const int num_warps = (blockDim.x + kWarpSize - 1) / kWarpSize;

    value = warp_reduce_max(value);
    if (lane == 0) {
        scratch[warp] = value;
    }
    __syncthreads();

    float result = threadIdx.x < num_warps ? scratch[threadIdx.x] : 0.0f;
    if (warp == 0) {
        result = warp_reduce_max(result);
        if (lane == 0) {
            scratch[0] = result;
        }
    }
    __syncthreads();

    result = scratch[0];
    __syncthreads();
    return result;
}

// scale 倒数溢出时退回除法。
__device__ __forceinline__ float quant_ratio(float x, float scale, float inv_scale) {
    return isfinite(inv_scale) ? x * inv_scale : __fdiv_rn(x, scale);
}

// INT8 per-token quant:
//
//   absmax
//      |
//    scale
//      |
//   x / scale
//      |
// round + clamp
//      |
//    INT8
constexpr float kSymMax = 127.0f;

__device__ __forceinline__ float symmetric_scale(float absmax) {
    return absmax == 0.0f ? 1.0f : absmax / kSymMax;
}

__device__ __forceinline__ int8_t quantize_symmetric(float x, float scale, float inv_scale) {
    const float q = fminf(fmaxf(rintf(quant_ratio(x, scale, inv_scale)), -kSymMax), kSymMax);
    return static_cast<int8_t>(q);
}

// FP8 E4M3 per-token quant:
//
//   absmax
//      |
//    scale
//      |
//   x / scale
//      |
// clamp [-448,448]
//      |
//   FP8 E4M3
//
// NaN 透传，Inf 饱和到 FP8 最大有限值。
constexpr float kFp8Max = 448.0f;

__device__ __forceinline__ float fp8_scale(float absmax) {
    return absmax == 0.0f ? 1.0f : __fdiv_rn(absmax, kFp8Max);
}

__device__ __forceinline__ __nv_fp8_e4m3 quantize_fp8(float x, float scale, float inv_scale) {
    if (x != x) {
        return __nv_fp8_e4m3(x);
    }
    if (x == INFINITY) {
        return __nv_fp8_e4m3(kFp8Max);
    }
    if (x == -INFINITY) {
        return __nv_fp8_e4m3(-kFp8Max);
    }

    return __nv_fp8_e4m3(fminf(fmaxf(quant_ratio(x, scale, inv_scale), -kFp8Max), kFp8Max));
}

}  // namespace nano_quant