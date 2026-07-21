#pragma once

// producer-fused INT8/FP8 量化共用的归约、对齐和量化 helper。
// 仅供本目录融合 kernel 复用；调用方须满足 block 全员到达归约及向量化对齐契约。

#include "../../common/cuda/activation_quant_policy.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace nano_fused_quant {

constexpr int kWarpSize = 32;
constexpr int kMaxWarps = 32;

// 16 字节向量化访问对应的 16-bit 元素个数。producer-fused 的两个 kernel 与
// nano_quant::quant_per_token 用同一个宽度，但各自持有常量：那边的归约策略和这边不同，
// 共享一个符号只会让任一方调 tile 时意外牵动另一方。
constexpr int kVec = 8;

// 向量化路径要求行首地址而非仅张量基址对齐；行首是 base + row * stride，所以 stride
// 也必须是 kVec 的整数倍，调用方需要同时检查两者。
__host__ __device__ __forceinline__ bool is_aligned(const void *ptr, size_t bytes) {
    return (reinterpret_cast<uintptr_t>(ptr) % bytes) == 0;
}

// warp 内 shuffle 归约。掩码固定 0xffffffff：本文件的 kernel 都让整个 block 无分支地
// 走到归约点（尾部元素靠中性初值而非提前 return 处理），所以 warp 永远是满的。
template <typename Op>
__device__ __forceinline__ float warp_reduce(float value, Op op) {
#pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        value = op(value, __shfl_xor_sync(0xffffffffu, value, offset));
    }
    return value;
}

// block 归约：先 warp 内，再由 warp 0 归约各 warp 的结果，最后广播回全 block。
// `scratch` 由调用方提供，长度至少 kMaxWarps。两次 __syncthreads 之间复用同一块
// scratch 是安全的，但调用方若连续做两次归约必须保证中间没有其他人写 scratch。
template <typename Op>
__device__ __forceinline__ float block_reduce(float value, float identity, float *scratch, Op op) {
    const int lane = threadIdx.x % kWarpSize;
    const int warp = threadIdx.x / kWarpSize;
    const int num_warps = (blockDim.x + kWarpSize - 1) / kWarpSize;

    value = warp_reduce(value, op);
    if (lane == 0) {
        scratch[warp] = value;
    }
    __syncthreads();

    float result = (threadIdx.x < num_warps) ? scratch[threadIdx.x] : identity;
    if (warp == 0) {
        result = warp_reduce(result, op);
        if (lane == 0) {
            scratch[0] = result;
        }
    }
    __syncthreads();
    result = scratch[0];
    __syncthreads();  // 保证所有人读完再允许下一轮覆盖 scratch
    return result;
}

struct SumOp {
    __device__ __forceinline__ float operator()(float a, float b) const { return a + b; }
};

struct MaxOp {
    __device__ __forceinline__ float operator()(float a, float b) const { return fmaxf(a, b); }
};

// Activation 数值 policy 在公共 header 维护；producer 仅复用其 API，归约与线程映射
// 仍保留在本文件，避免任一 kernel 的 execution 约束泄露到其他调用方。
using nano_activation_quant::Fp8Policy;
using nano_activation_quant::fp8_scale;
using nano_activation_quant::Int8Policy;
using nano_activation_quant::quantize_fp8;
using nano_activation_quant::quantize_symmetric;
using nano_activation_quant::symmetric_scale;

}  // namespace nano_fused_quant
