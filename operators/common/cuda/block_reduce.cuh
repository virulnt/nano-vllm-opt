#pragma once

// KV、激活量化与 GDN 共用的 FP32 标量归约。
//
//   每线程一个值 -> warp 内归约 -> warp 0 汇总 -> 广播给全 block
//
// 只处理完整 warp / block；不用于 8-lane 分组或 online softmax 的 (m, l, acc) 合并。
// 线程数和 shared memory 由调用方提供。

#include <cuda_runtime.h>

namespace nano_reduce {

constexpr int kWarpSize = 32;
// 1024-thread block 的 warp 数上限；静态 scratch 按此分配时可覆盖任意合法 blockDim。
constexpr int kMaxWarps = 32;

/// \brief XOR 蝶形归约，所有 lane 得到相同结果；Op 须满足结合律。
/// 必须满 warp 参与，尾部用中性元填充，不能提前退出。
/// lane 0 按 16/8/4/2/1 合并，与同序 shfl_down 逐位一致。
template <typename Op>
__device__ __forceinline__ float warp_reduce(float value, Op op) {
#pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        value = op(value, __shfl_xor_sync(0xffffffffu, value, offset));
    }
    return value;
}

/// \brief warp 内归约 -> warp 0 汇总 -> 全 block 广播；Op 须满足结合律。
/// scratch 至少 blockDim.x/32 个 float，空槽填 identity。
/// blockDim.x 须为 32 的倍数，整个 block 共同参与三次 barrier。
/// 最后一次 barrier 保护 scratch 读完后再复用，可连续调用。
template <typename Op>
__device__ __forceinline__ float block_reduce(float value, float identity, float *scratch, Op op) {
    const int lane = threadIdx.x % kWarpSize;
    const int warp = threadIdx.x / kWarpSize;
    const int num_warps = (blockDim.x + kWarpSize - 1) / kWarpSize;

    value = warp_reduce(value, op);
    if (lane == 0) {
        scratch[warp] = value;
    }
    __syncthreads();  // 各 warp 的部分结果对 warp 0 可见。

    float result = (threadIdx.x < num_warps) ? scratch[threadIdx.x] : identity;
    if (warp == 0) {
        result = warp_reduce(result, op);
        if (lane == 0) {
            scratch[0] = result;
        }
    }
    __syncthreads();  // 最终结果对全 block 可见。
    result = scratch[0];
    __syncthreads();  // 所有线程读完后才允许下一轮覆盖 scratch。
    return result;
}

struct SumOp {
    __device__ __forceinline__ float operator()(float a, float b) const { return a + b; }
};

// fmaxf 的 NaN 口径是 nanmax：单侧 NaN 返回另一侧。
struct MaxOp {
    __device__ __forceinline__ float operator()(float a, float b) const { return fmaxf(a, b); }
};

}  // namespace nano_reduce
