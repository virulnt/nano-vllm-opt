#pragma once

#include "../../common/cuda/block_reduce.cuh"

#include <cuda_runtime.h>

#include <cfloat>

// KV store 与 kv_scoring 共用的归约和驱逐分数。
// warp/block 归约复用 common/cuda/block_reduce.cuh，须满 warp/block 参与。
// 分数先按共同 absmax 归一，避免范数溢出；跨层累加饱和到 FP32 有限上界。

namespace nano_kv_cache {

// block_reduce 末尾 barrier 允许 K/V 的 absmax、sumsq 归约复用同一块 scratch。
using nano_reduce::block_reduce;
using nano_reduce::kMaxWarps;
using nano_reduce::kWarpSize;
using nano_reduce::MaxOp;
using nano_reduce::SumOp;
using nano_reduce::warp_reduce;

/// \brief L2(V)/(L2(K)+eps)，先按共同 absmax 缩放，避免直接求范数溢出。
/// key/value_rms 是各自归一化后的 sqrt(sumsq)，不是均方根；absmax=0 时对应贡献为 0。
/// 结果饱和到 FLT_MAX，全零返回 0。
__device__ __forceinline__ float score_ratio(float key_absmax, float value_absmax, float key_rms, float value_rms,
                                             float score_eps) {
    const float m = fmaxf(key_absmax, value_absmax);
    if (m <= 0.0f) {
        return 0.0f;
    }
    const float key_ratio = key_absmax / m;
    const float value_ratio = value_absmax / m;
    const float score = (value_ratio * value_rms) / (key_ratio * key_rms + score_eps / m);
    return fminf(score, FLT_MAX);
}

/// \brief FP32 score 饱和原子加；有限贡献和现值不会因跨层累加溢出成 inf。
__device__ __forceinline__ void atomic_add_score(float *address, float contribution) {
    auto *bits = reinterpret_cast<unsigned int *>(address);
    unsigned int observed = *bits;
    unsigned int expected;
    do {
        expected = observed;
        const float current = __uint_as_float(expected);
        const float updated = fminf(current + contribution, FLT_MAX);
        observed = atomicCAS(bits, expected, __float_as_uint(updated));
    } while (observed != expected);
}

}  // namespace nano_kv_cache
