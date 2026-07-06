#pragma once

// W8A8 INT8 GEMM 阶梯的公共定义。
//
// 全阶梯共用的问题定义（与 operators/gemm/pytorch/baseline.py 的 oracle 同口径）：
//
//   C[m][n] = (sum_k A[m][k] * B[n][k]) * a_scale[m] * b_scale[n]
//
//   A: [M, K] int8，行主序，行间 stride 为 lda，K 维连续
//   B: [N, K] int8，行主序，行间 stride 为 ldb，K 维连续（nn.Linear 权重布局）
//   C: [M, N] fp16/bf16，行主序，行间 stride 为 ldc
//
// 注意 B 是 [N, K] 而不是 [K, N]：算的是 A @ B^T。这不是为了迁就调用方而付出的代价，
// 恰恰相反——A 与 B 都沿归约维 K 连续，正是 tensor core 的 TN layout，v4 之后的
// mma fragment 可以直接从连续字节里取，不需要任何预重排。
//
// 累加一律用 int32：|sum| <= 127*127*K，K 取到 Qwen3-4B 最大的 9728 时约 1.57e8，
// 距离 int32 上限 2.1e9 还有一个数量级，不会溢出。反量化只在 epilogue 做一次，
// int32 中间结果不落 HBM。

#include <cuda_runtime.h>

#include <ATen/ATen.h>

#include <cstdint>

namespace nano_gemm {

#define NANO_CEIL_DIV(x, y) (((x) + (y) - 1) / (y))

constexpr int kWarpSize = 32;

/// \brief epilogue：int32 累加值乘两侧 scale，转成输出 dtype。
/// \tparam scalar_t 输出浮点类型，at::Half 或 at::BFloat16。
/// \param acc int32 累加结果。
/// \param a_scale 该行（token）的激活 scale。
/// \param b_scale 该列（输出通道）的权重 scale。
///
/// 乘法顺序固定为 `acc * a_scale * b_scale`，与 PyTorch oracle 一致。改成
/// `acc * (a_scale * b_scale)` 会在最后一位上产生差异，让四方对拍出现无谓的噪声。
template <typename scalar_t>
__device__ __forceinline__ scalar_t dequantize(int32_t acc, float a_scale, float b_scale) {
    return static_cast<scalar_t>(static_cast<float>(acc) * a_scale * b_scale);
}

/// \brief 从一行 int8 里取 4 个连续元素打包成 int32，越界字节填 0。
/// \param row 行首指针；调用方保证行本身合法（M/N 越界由调用方在整词粒度上判断）。
/// \param k 起始列。
/// \param K 该行的有效长度。
///
/// 用移位拼装而不是 `reinterpret_cast<const int32_t*>`：后者要求 4 字节对齐，
/// 而行 stride（lda/ldb）可以是任意值，测试形状里有 K=33 这类非对齐情形。
/// 先转 uint8_t 再移位是必要的，直接移位有符号数会把符号位扩展进高位字节，
/// 污染相邻的三个 k。v6 起的所有 kernel（v6/v7/v8/v9）共用这一个实现。
__device__ __forceinline__ int32_t pack_int8x4(const int8_t* row, int k, int K) {
    int32_t packed = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (k + i < K) {
            packed |= static_cast<int32_t>(static_cast<uint8_t>(row[k + i])) << (8 * i);
        }
    }
    return packed;
}

} // namespace nano_gemm
