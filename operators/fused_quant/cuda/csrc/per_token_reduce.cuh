#pragma once

#include <cuda_runtime.h>

// 独立 per-token 版本只需要 block 级 max 归约，故本文件比 producer-fused 版本的
// reduce.cuh 精简：不带算子模板，也不做 sum。两个版本各自持有归约实现，避免任一方
// 调整 tile 策略时意外改变另一方。

namespace nano_quant {

constexpr int kWarpSize = 32;
constexpr int kMaxWarps = 32;

/// \brief warp 内 max 归约，结果广播给 warp 内全部 lane。
/// \param value 本线程的局部值。
/// \return warp 内 32 个 value 的最大值。
///
/// 掩码固定 0xffffffff：调用方（block_reduce_max）保证整个 block 无分支地到达这里，
/// 尾部元素靠中性初值 0 处理而不是提前 return，所以 warp 恒满。
__device__ __forceinline__ float warp_reduce_max(float value) {
#pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset));
    }
    return value;
}

/// \brief block 级 max 归约：先 warp 内 shuffle，再由 warp 0 归约各 warp 结果并广播。
/// \param value 本线程的局部值。
/// \param scratch 调用方提供的 shared memory，长度至少 kMaxWarps。
/// \return 全 block 的最大值，每个线程拿到同一个值。
///
/// 内部含三次 __syncthreads，必须由整个 block 无分支地进入。最后一次同步保证所有人
/// 读完 scratch[0] 之后调用方才可能覆盖 scratch。
__device__ __forceinline__ float block_reduce_max(float value, float* scratch) {
    const int lane = threadIdx.x % kWarpSize;
    const int warp = threadIdx.x / kWarpSize;
    const int num_warps = (blockDim.x + kWarpSize - 1) / kWarpSize;

    value = warp_reduce_max(value);
    if (lane == 0) {
        scratch[warp] = value;
    }
    __syncthreads();

    float result = (threadIdx.x < num_warps) ? scratch[threadIdx.x] : 0.0f;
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

// 对称 per-token INT8 的量化口径，三个 backend 必须完全一致：
//   scale = absmax == 0 ? 1.0 : absmax / 127
//   q     = clamp(rint(x * (1/scale)), -127, 127)
// 全零行取 scale=1.0 而不是某个 epsilon——FP16 下 1e-8 会下溢成 0，之后除法产生 inf。
// 乘倒数（而非做除法）是为了和 Triton backend 同口径；与 PyTorch oracle 的精确除法
// 相比，两者最后一位并不总是相等，对拍门限因此按 1 LSB 计。
constexpr float kSymMax = 127.0f;

__device__ __forceinline__ float symmetric_scale(float absmax) {
    return absmax == 0.0f ? 1.0f : absmax / kSymMax;
}

__device__ __forceinline__ int8_t quantize_symmetric(float x, float inv_scale) {
    const float q = fminf(fmaxf(rintf(x * inv_scale), -kSymMax), kSymMax);
    return static_cast<int8_t>(q);
}

} // namespace nano_quant
