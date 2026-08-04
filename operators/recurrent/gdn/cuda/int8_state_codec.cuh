#pragma once

// GDN INT8 递归状态的 XU-free 编解码：decode core 每步「反量化 → 更新 → 重新量化」的元素级路径。
//
// 数值契约与 KVInt8Policy / checkpoint_dequantize_state 完全相同（逐位一致），只换指令选择：
//   反量化 float(q)            I2F            -> PRMT 把 u8 放进 2^23 的尾数，再减 (2^23 + 128)
//   列 absmax + 非有限判定     FSETP+FMNMX+FSEL -> max.NaN（NaN/Inf 原样传播，归约后 !isfinite 即 invalid）
//   floor(__fdiv_rn(v, s)+0.5) MUFU+FCHK+slowpath+FRND+F2I
//                              -> 列倒数提出循环 + __fdiv_rn 快路径的两步 FFMA 修正 + FADD.RM magic floor
// sm_120 上 MUFU 与 I2F/F2I/FRND 同为 16 ops/clk/SM（FFMA 的 1/8），原实现每个元素 4 条；FCHK 的
// slowpath 调用还让 invalid 选择编成两层分支。
//
// 逐位一致的前提（decode core 由构造保证）：
//   - scale 来自 KVInt8Policy::scale(column_absmax, qmax, scale_min, false)，scale_min 为正规数；
//   - 被量化的值 |value| <= column_absmax，故 |value / scale| <= qmax * (1 + 2^-23)；
//   - qmax <= 127，钳位后的 t 落在 magic floor 的精确区间内。
// 在此域内，|商| >= 2^-25 时所有中间量都是正规数，两步 FFMA 修正给出与 div.rn 相同的正确舍入商；
// |商| < 2^-25 时快路径不保证正确舍入，但两边 floor(商 + 0.5) 都是 0。域外（例如 |value| 远大于
// column_absmax）不保证一致，调用方不得这样使用。逐位一致已对全部 2^32 个 FP32 位型
// 穷举验证。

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
