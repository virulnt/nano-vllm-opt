#pragma once

#include "../../common/cuda/activation_quant_policy.cuh"

#include <cuda_runtime.h>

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

// Standalone per-token quant 只复用公共数值 policy；其 block reduction 保留本地实现，
// 以维持既有的线程配置与同步边界。
using nano_activation_quant::fp8_scale;
using nano_activation_quant::quantize_fp8;
using nano_activation_quant::quantize_symmetric;
using nano_activation_quant::symmetric_scale;

}  // namespace nano_quant