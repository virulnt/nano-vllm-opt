#pragma once

// GDN INT8 状态编解码，避免逐元素整数转换与除法慢路径。
//
//   int8 x4 -> 字节重排 + 浮点偏置 -> float4
//   value / scale -> 列倒数 + 两步 FFMA 修正 -> floor(x + 0.5) -> int8 x4
//
// 保持 KVInt8Policy 的量化规则，调用方必须保证：
//   scale = KVInt8Policy::scale(column_absmax, qmax, scale_min, false)，scale_min 为正规数；
//   |value| <= column_absmax，qmax <= 127。
// |商| >= 2^-25 时修正结果与 div.rn 相同；更小时商可能不同，但量化均为 0。
// 不适用于超出上述范围的任意除法。max_nan 保留 NaN/Inf，供调用方判定无效列。

#include <cuda_runtime.h>

#include <cstdint>

namespace nano_gdn {
namespace int8_state {

/// \brief char4 打包的 4 个 int8 精确转成 float4，与 static_cast<float>(int8_t) 逐位相同。
/// \param word 内存序 [x, y, z, w] 的 4 个 int8（小端：x 在最低字节）。
__device__ __forceinline__ float4 dequant_x4(uint32_t word) {
    // 有符号字节加 128 偏置成 u8，u8 + 2^23 的位型是 0x4B0000uu；减去 2^23 + 128 后结果是
    // [-128, 127] 内的整数，可精确表示，减法无舍入。
    const uint32_t biased = word ^ 0x80808080u;
    constexpr float kBias = 8388736.0f;  // 2^23 + 128
    return make_float4(__uint_as_float(__byte_perm(biased, 0x4B000000u, 0x7650)) - kBias,
                       __uint_as_float(__byte_perm(biased, 0x4B000000u, 0x7651)) - kBias,
                       __uint_as_float(__byte_perm(biased, 0x4B000000u, 0x7652)) - kBias,
                       __uint_as_float(__byte_perm(biased, 0x4B000000u, 0x7653)) - kBias);
}

/// \brief NaN 传播的 max（PTX max.NaN，sm_80+）。
///
/// 用于列 absmax：fmaxf 是 ignore-NaN 语义，会把含 NaN 的列当成有效列。这里 NaN 与 Inf 都留在结果里，
/// 归约结束后 !isfinite(absmax) 与 absmax_with_nonfinite 的 invalid 判定等价；有效列的 max 值相同。
__device__ __forceinline__ float max_nan(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#error "int8_state::max_nan 需要 sm_80+ 的 max.NaN.f32"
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
__device__ __forceinline__ float divide(float value, float scale, float reciprocal) {
    const float quotient = __fmaf_rn(value, reciprocal, 0.0f);
    return __fmaf_rn(reciprocal, __fmaf_rn(-scale, quotient, value), quotient);
}

/// \brief clamp(floor(div.rn(value, scale) + 0.5), -qmax, qmax) 的补码字节，放在返回值最低字节。
///
/// floor 单调且钳位界是整数，所以先在浮点域钳位再 floor 与原次序等价。钳位后 t + 1.5·2^23 落在
/// [2^23, 2^24)，ulp 为 1，向 -inf 舍入的 FADD 即 floor；1.5·2^23 的低字节为 0，最低字节就是 floor(t)。
__device__ __forceinline__ uint32_t quantize_byte(float value, float scale, float reciprocal, float qmax) {
    const float rounded = fminf(fmaxf(divide(value, scale, reciprocal) + 0.5f, -qmax), qmax);
    return __float_as_uint(__fadd_rd(rounded, 12582912.0f));
}

/// \brief 4 列各自量化后打包成 char4 的 32 位字（内存序与 dequant_x4 相同）。
/// \param keep 每列一个字节掩码：有效列 0xFF、invalid 列 0x00，对应 KVInt8Policy 的「invalid 列负载为 0」。
__device__ __forceinline__ uint32_t quantize_x4(float4 value, float4 scale, float4 reciprocal, float qmax,
                                                uint32_t keep) {
    const uint32_t low = __byte_perm(quantize_byte(value.x, scale.x, reciprocal.x, qmax),
                                     quantize_byte(value.y, scale.y, reciprocal.y, qmax), 0x0040);
    const uint32_t high = __byte_perm(quantize_byte(value.z, scale.z, reciprocal.z, qmax),
                                      quantize_byte(value.w, scale.w, reciprocal.w, qmax), 0x0040);
    return __byte_perm(low, high, 0x5410) & keep;
}

}  // namespace int8_state
}  // namespace nano_gdn
