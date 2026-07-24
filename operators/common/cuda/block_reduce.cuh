#pragma once

// 满 warp / 全 block 参与的 FP32 标量归约，供 KV store、activation quant 与 GDN kernel 共用。
//
// 只覆盖“每线程一个 float、结合律二元算子、结果广播给全部参与线程”的归约。子 warp 分组
// 归约（attention 的 mfa::warp_reduce_* 与 paged decode 的 8-lane 点积）、online-softmax 的
// (m, l, acc) 合并以及按列向量的跨 warp 求和都不属于本文件：它们的分组或状态合并契约不同。
// 线程数、shared-memory 布局与 tile 常量仍由各 kernel 本地持有。

#include <cuda_runtime.h>

namespace nano_reduce {

constexpr int kWarpSize = 32;
// 1024-thread block 的 warp 数上限；静态 scratch 按此分配时可覆盖任意合法 blockDim。
constexpr int kMaxWarps = 32;

/// \brief warp 内 XOR 蝶形归约，结果广播给 warp 内全部 lane。
/// \tparam Op 二元归约算子，须满足结合律。
/// \param value 本线程的局部值。
/// \param op 归约算子实例。
/// \return warp 内 32 个 value 的归约结果。
///
/// 掩码固定 0xffffffff：调用方必须让整个 warp 无分支地到达这里，尾部元素靠中性初值而不是
/// 提前 return 处理。lane 0 的配对次序为 16→8→4→2→1，与同 offset 序列的 shfl_down 树归约
/// 在 lane 0 上逐位一致。
template <typename Op>
__device__ __forceinline__ float warp_reduce(float value, Op op) {
#pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        value = op(value, __shfl_xor_sync(0xffffffffu, value, offset));
    }
    return value;
}

/// \brief block 级归约：先 warp 内 shuffle，再由 warp 0 归约各 warp 结果并广播回全 block。
/// \tparam Op 二元归约算子，须满足结合律。
/// \param value 本线程的局部值。
/// \param identity warp 0 归约阶段填充空槽用的中性元。
/// \param scratch 调用方提供的 shared memory，长度至少 ceil(blockDim.x / 32)；按 kMaxWarps
///        静态分配总是足够。
/// \param op 归约算子实例。
/// \return 全 block 的归约结果，每个线程拿到同一个值。
///
/// 内部含三次 __syncthreads，必须由整个 block 无分支地进入，且 blockDim.x 须为 32 的倍数。
/// 末尾 barrier 保证全部线程读完 scratch[0] 后才返回，因此连续多次调用可复用同一块 scratch。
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
