#pragma once

#include <cuda_runtime.h>

// 归约实现按 family 各自持有一份（同 operators/fused_quant 的
// reduce.cuh 头部说明）：跨 family 共享会让任何一边改 tile 策略时都要考虑另一边。
// 本文件比另外两份多一个 MinOp——store_int8 的 asymmetric 量化需要同时归约
// min/max，另两个 family 只用到 max 或 sum。

namespace nano_kv_cache {

constexpr int kWarpSize = 32;
constexpr int kMaxWarps = 32;

/// \brief warp 内归约，结果广播给 warp 内全部 lane。
/// \tparam Op 二元归约算子，须满足结合律。
/// \param value 本线程的局部值。
/// \param op 归约算子实例。
/// \return warp 内 32 个 value 的归约结果。
///
/// 掩码固定 0xffffffff：调用方（block_reduce）保证整个 block 无分支地到达这里，
/// 尾部元素靠中性初值（identity）而不是提前 return 处理，所以 warp 恒满。
template <typename Op>
__device__ __forceinline__ float warp_reduce(float value, Op op) {
#pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        value = op(value, __shfl_xor_sync(0xffffffffu, value, offset));
    }
    return value;
}

/// \brief block 级归约：先 warp 内 shuffle，再由 warp 0 归约各 warp 结果并广播回全 block。
/// \tparam Op 二元归约算子，须满足结合律；本文件只用 SumOp / MinOp / MaxOp。
/// \param value 本线程的局部值。
/// \param identity warp 0 归约阶段填充空槽用的中性元。
/// \param scratch 调用方提供的 shared memory，长度至少 kMaxWarps。
/// \param op 归约算子实例。
/// \return 全 block 的归约结果，每个线程拿到同一个值。
///
/// 内部含两次 __syncthreads，必须由整个 block 无分支地进入。store_int8_kernel
/// 对 key/value 各做 min/max/sumsq 三次归约（共六次），六次共用同一块 scratch——
/// 每次调用内部的两次 __syncthreads 保证下一次归约开始前，上一次的读者已经读完，
/// 覆盖 scratch 是安全的。
template <typename Op>
__device__ __forceinline__ float block_reduce(float value, float identity, float* scratch, Op op) {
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

struct MinOp {
    __device__ __forceinline__ float operator()(float a, float b) const { return fminf(a, b); }
};

struct MaxOp {
    __device__ __forceinline__ float operator()(float a, float b) const { return fmaxf(a, b); }
};

}  // namespace nano_kv_cache
