#pragma once

// GDN FP8 (E4M3FN) 状态编解码。
//
//   E4M3 x4 -> FP16 x4 -> FP32 x4             （精确转换）
//   value / scale -> FFMA 修正 -> satfinite RN -> E4M3 x4
//
// scale 来自 KVFp8Policy::scale(column_absmax, 448, scale_min, false)，
// scale_min 必须为正规数，且 |value| <= column_absmax。
// 除法复用 INT8 快路径；|商| < 2^-25 时除法可能不同，但 E4M3 均舍为 0。
// copysign 保留负零；satfinite 代替显式钳位到 [-448, 448]。
// INT8 的穷举验证不覆盖这里的 qmax=448 范围。

#include "int8_state_codec.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace nano_gdn {
namespace fp8_state {

/// \brief 4 个 E4M3FN 字节精确转成 float4，与 static_cast<float>(__nv_fp8_e4m3) 逐位相同。
/// \param word 内存序 [x, y, z, w] 的 4 个 E4M3 字节（小端：x 在最低字节）。
__device__ __forceinline__ float4 dequant_x4(uint32_t word) {
    const __half2 low(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(word & 0xFFFFu), __NV_E4M3));
    const __half2 high(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(word >> 16), __NV_E4M3));
    const float2 xy = __half22float2(low);
    const float2 zw = __half22float2(high);
    return make_float4(xy.x, xy.y, zw.x, zw.y);
}

/// \brief 复用 INT8 的修正除法并保留被除数符号；极小商的例外与适用范围见文件头。
__device__ __forceinline__ float divide(float value, float scale, float reciprocal) {
    return copysignf(int8_state::divide(value, scale, reciprocal), value);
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
