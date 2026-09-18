#pragma once

// GDN FP8 (E4M3FN) 递归状态的元素级编解码：decode core 每步「反量化 → 更新 → 重新量化」的 FP8 路径。
//
// 数值契约与 KVFp8Policy / checkpoint_dequantize_state 相同（逐位一致）：
//   反量化 float(q)            4 字节一次走 2 条 cvt.rn.f16x2.e4m3x2 再升 FP32，E4M3 ⊂ FP16 ⊂ FP32，无舍入
//   __fdiv_rn(v, s)            复用 int8_state::divide 的列倒数 + 两步 FFMA 修正（同一 div.rn 快路径序列）
//   clamp(±qmax) + RN 转 E4M3  cvt.rn.satfinite.e4m3x2.f32：satfinite 把超出 448 的有限值饱和到 ±448，
//                              与先钳位到 ±qmax（qmax = 448）再 RN 转换结果相同，故省掉显式钳位
//
// 逐位一致的前提（decode core 由构造保证）：
//   - scale 来自 KVFp8Policy::scale(column_absmax, 448, scale_min, false)，scale_min 为正规数；
//   - 被量化的值 |value| <= column_absmax，故 |value / scale| <= 448 * (1 + 2^-23)，远离上溢；
//   - |商| < 2^-25 时快路径不保证正确舍入，但 E4M3 最小次正规数为 2^-9，两边都舍成同号的 0；
//     快路径对 ±0 被除数会得到 +0，所以结果再 copysign 回被除数的符号，与 div.rn 的 -0 一致。
// 正确舍入的论证与 int8_state_codec.cuh 相同、只依赖商不上溢/下溢；该文件的 2^32 穷举在 qmax = 127
// 域内完成，未对 448 域重新穷举。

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

/// \brief 与 __fdiv_rn(value, scale) 逐位相同的商（定义域见文件头），±0 保留被除数符号。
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
