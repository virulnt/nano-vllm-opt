#pragma once

// KV 量化规则，与激活量化分开：INT8 用 round-half-up，scale 有下限。
// 含 NaN/Inf 的整个向量写 scale=1、payload=0；调用方负责归约和分页写入。
// GDN INT8/FP8 状态也复用这些规则，但单独传入 scale 下限。

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace nano_kv_cache {

/// \brief 向量 absmax 的逐元素累积：非有限元素把结果置为 +inf，调用方据此判定整条向量 invalid。
///
/// fmaxf 对 NaN 是 ignore-NaN 语义，直接累积会丢掉 NaN，只让含它的元素在 clamp 后错误收敛到 qmin。
__device__ __forceinline__ float absmax_with_nonfinite(float absmax, float value) {
    return isfinite(value) ? fmaxf(absmax, fabsf(value)) : HUGE_VALF;
}

struct KVInt8Policy {
    using payload_t = int8_t;

    __device__ __forceinline__ static float scale(float absmax, float qmax, float scale_min, bool invalid) {
        return invalid ? 1.0f : fmaxf(__fdiv_rn(absmax, qmax), scale_min);
    }
    __device__ __forceinline__ static payload_t quantize(float value, float scale, float qmin, float qmax,
                                                          bool invalid) {
        const float quantized = invalid ? 0.0f : floorf(__fdiv_rn(value, scale) + 0.5f);
        return static_cast<int8_t>(fminf(fmaxf(quantized, qmin), qmax));
    }
};

struct KVFp8Policy {
    using payload_t = __nv_fp8_e4m3;

    __device__ __forceinline__ static float scale(float absmax, float qmax, float scale_min, bool invalid) {
        return invalid ? 1.0f : fmaxf(__fdiv_rn(absmax, qmax), scale_min);
    }
    __device__ __forceinline__ static payload_t quantize(float value, float scale, float qmin, float qmax,
                                                          bool invalid) {
        const float quantized = invalid ? 0.0f : fminf(fmaxf(__fdiv_rn(value, scale), qmin), qmax);
        return __nv_fp8_e4m3(quantized);
    }
};

}  // namespace nano_kv_cache
