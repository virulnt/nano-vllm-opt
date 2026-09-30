#pragma once

// GDN FP8 (E4M3FN) 状态编解码。
//
//   E4M3 x4 -> FP16 x4 -> FP32 x4             （精确转换）
//   value / scale -> FFMA 修正 -> satfinite RN -> E4M3 x4
//
// scale 来自 KVFp8Policy::scale(column_absmax, 448, scale_min, false)，
// scale_min 必须为正规数，且 |value| <= column_absmax。
// 除法使用修正快路径；|商| < 2^-25 时除法可能不同，但 E4M3 均舍为 0。
// copysign 保留负零；satfinite 代替显式钳位到 [-448, 448]。


#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace nano_gdn {
namespace fp8_state {

/// \brief NaN 传播的 max（PTX max.NaN，sm_80+）。
///
/// 用于列 absmax：fmaxf 是 ignore-NaN 语义，会把含 NaN 的列当成有效列。这里 NaN 与 Inf 都留在结果里，
/// 归约结束后 !isfinite(absmax) 与 absmax_with_nonfinite 的 invalid 判定等价；有效列的 max 值相同。
__device__ __forceinline__ float max_nan(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#error "fp8_state::max_nan 需要 sm_80+ 的 max.NaN.f32"
#endif
    float result;
    asm("max.NaN.f32 %0, %1, %2;" : "=f"(result) : "f"(a), "f"(b));
    return result;
}

/// \brief __fdiv_rn 快路径中只依赖除数的部分：MUFU.RCP 近似倒数加一步 Newton 修正。
///
/// 一列 K 行共用同一个 scale，因此每列只算一次，代替每个元素各一条 MUFU.RCP。
__device__ __forceinline__ float refined_reciprocal(float scale) {
    float approx;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(approx) : "f"(scale));
    return __fmaf_rn(approx, __fmaf_rn(-scale, approx, 1.0f), approx);
}

/// \brief 与 __fdiv_rn 快路径相同的商修正序列（不含 FCHK 与 slowpath），定义域见文件头。
__device__ __forceinline__ float corrected_divide(float value, float scale, float reciprocal) {
    const float quotient = __fmaf_rn(value, reciprocal, 0.0f);
    return __fmaf_rn(reciprocal, __fmaf_rn(-scale, quotient, value), quotient);
}


/// \brief 4 个 E4M3FN 字节精确转成 float4，与 static_cast<float>(__nv_fp8_e4m3) 逐位相同。
/// \param word 内存序 [x, y, z, w] 的 4 个 E4M3 字节（小端：x 在最低字节）。
__device__ __forceinline__ float4 dequant_x4(uint32_t word) {
    const __half2 low(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(word & 0xFFFFu), __NV_E4M3));
    const __half2 high(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(word >> 16), __NV_E4M3));
    const float2 xy = __half22float2(low);
    const float2 zw = __half22float2(high);
    return make_float4(xy.x, xy.y, zw.x, zw.y);
}

/// \brief 使用修正除法并保留被除数符号；极小商的例外与适用范围见文件头。
__device__ __forceinline__ float divide(float value, float scale, float reciprocal) {
    return copysignf(corrected_divide(value, scale, reciprocal), value);
}

/// \brief 4 列各自量化后打包成 4 个 E4M3 字节（内存序与 dequant_x4 相同）。
/// \param keep 每列一个字节掩码：有效列 0xFF、invalid 列 0x00；E4M3 的 0x00 即 +0，对应 KVFp8Policy 的
///        「invalid 列负载为 0」。
__device__ __forceinline__ uint32_t quantize_x4(float4 value, float4 scale, float4 reciprocal, uint32_t keep) {
    // __nv_cvt_float2_to_fp8x2 把 .x 放在低字节。
    const uint32_t low = __nv_cvt_float2_to_fp8x2(
        make_float2(divide(value.x, scale.x, reciprocal.x), divide(value.y, scale.y, reciprocal.y)), __NV_SATFINITE,
        __NV_E4M3);
    const uint32_t high = __nv_cvt_float2_to_fp8x2(
        make_float2(divide(value.z, scale.z, reciprocal.z), divide(value.w, scale.w, reciprocal.w)), __NV_SATFINITE,
        __NV_E4M3);
    return (low | (high << 16)) & keep;
}

}  // namespace fp8_state
}  // namespace nano_gdn
