#pragma once

#include "../../common/cuda/block_reduce.cuh"

#include <cuda_runtime.h>

#include <cfloat>

// 为 INT8/FP8 KV store、kv_scoring 的原精度分数归约与 attention/cuda 的 fused QK 写入提供
// FP32 absmax、sumsq 归约及驱逐分数计算；后两者经 include path 引用本文件。
// warp/block 归约来自 common/cuda/block_reduce.cuh，本文件只 re-export 并补充驱逐分数 helper。
// score_ratio 以共同 absmax 归一并饱和有限结果；仅可由全 block 无分支参与同步的调用方使用，不支持部分 warp。

namespace nano_kv_cache {

// scalar store kernel 对 key/value 各做 absmax 与 sumsq 归约（共四次），四次共用同一块
// scratch[kMaxWarps]；block_reduce 末尾的 barrier 保证覆盖安全。
using nano_reduce::block_reduce;
using nano_reduce::kMaxWarps;
using nano_reduce::kWarpSize;
using nano_reduce::MaxOp;
using nano_reduce::SumOp;
using nano_reduce::warp_reduce;

/// \brief 驱逐分数 value_norm/(key_norm+eps) 的溢出安全实现，norm=absmax*rms。
/// \param key_absmax key 向量的 absmax；0 表示 key 恒零。
/// \param value_absmax value 向量的 absmax。
/// \param key_rms sqrt(Σ(k/key_absmax)²)，key_absmax<=0 时该项被 0 权重乘掉，不影响结果。
/// \param value_rms sqrt(Σ(v/value_absmax)²)，同上（value_absmax<=0 时）。
/// \param score_eps 分母下限
/// \return 与 `value_norm/(key_norm+score_eps)` 代数等价的分数，但避免直接相乘
/// absmax*rms——bf16/fp32 极值输入下该中间量会先溢出成 inf 再参与除法，产出 NaN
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
