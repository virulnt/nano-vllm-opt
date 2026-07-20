// GDN CUDA extension 内部共享的量化尾段策略。
//
// 数值口径与 operators/quant/cuda/reduce.cuh 的同名 Policy 完全一致（对称、无零点、
// scale-only），但本 extension 与 operators/quant/cuda 不共享 include path，因此口径
// 以本 header 为准独立维护一份；gated_rmsnorm_quant.cu（standalone producer）与
// gdn_decode_core.cu（V3 fused recurrent producer）都必须使用这里同一份实现，
// 不允许再出现第三份复制。

#pragma once

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace nano_gdn::detail {

constexpr float kFp8E4M3Max = 448.0f;
constexpr float kSymMax = 127.0f;

__device__ __forceinline__ __nv_fp8_e4m3 quantize_e4m3(float value, float scale, float inv_scale) {
    if (isnan(value)) {
        return __nv_fp8_e4m3(value);
    }
    if (isinf(value)) {
        return __nv_fp8_e4m3(copysignf(kFp8E4M3Max, value));
    }
    // BF16 非零输出可使 FP32 reciprocal 溢出；直接除法保留零和小数比例，不能让 0*Inf 进入 clamp。
    const float ratio = isfinite(inv_scale) ? value * inv_scale : __fdiv_rn(value, scale);
    const float scaled = fminf(kFp8E4M3Max, fmaxf(-kFp8E4M3Max, ratio));
    return __nv_fp8_e4m3(scaled);
}

// 对称 per-token INT8：scale = absmax==0 ? 1.0 : absmax/127；
// q = clamp(rint(quant_ratio), -127, 127)。NaN 的 rintf/fmaxf/fminf 链条使全零/全 NaN
// token 折叠到 -127。
__device__ __forceinline__ int8_t quantize_symmetric(float value, float scale, float inv_scale) {
    const float ratio = isfinite(inv_scale) ? value * inv_scale : __fdiv_rn(value, scale);
    return static_cast<int8_t>(fminf(kSymMax, fmaxf(-kSymMax, rintf(ratio))));
}

// 把 payload 类型与量化尾段（scale / quantize）绑成类型标签，供 kernel 按 QuantPolicy
// 模板参数分派；INT8/FP8 共用同一份线程映射与 shared memory 布局，互不作为对方的 fallback。
struct Int8Policy {
    using payload_t = int8_t;
    __device__ __forceinline__ static float scale(float absmax) {
        return absmax == 0.0f ? 1.0f : absmax / kSymMax;
    }
    __device__ __forceinline__ static payload_t quantize(float y, float s, float inv_s) {
        return quantize_symmetric(y, s, inv_s);
    }
};

struct Fp8Policy {
    using payload_t = __nv_fp8_e4m3;
    __device__ __forceinline__ static float scale(float absmax) {
        return absmax == 0.0f ? 1.0f : __fdiv_rn(absmax, kFp8E4M3Max);
    }
    __device__ __forceinline__ static payload_t quantize(float y, float s, float inv_s) {
        return quantize_e4m3(y, s, inv_s);
    }
};

}  // namespace nano_gdn::detail
