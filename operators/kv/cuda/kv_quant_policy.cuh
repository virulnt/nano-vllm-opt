#pragma once

// KV payload 的数值 policy。
//
// 与 Activation QuantPolicy 故意分离：KV 使用 half-up INT8 rounding、KV_SCALE_MIN，以及整条
// non-finite vector 收敛为 unit scale/zero payload 的契约。调用方负责向量有效性判定、归约、
// slot mapping 与 scatter。

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace nano_kv_cache {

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
