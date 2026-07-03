#pragma once

// W8A8 INT8 GEMM CUDA backend 的公共定义与反量化 helper。
// 仅供手写 dp4a backend 复用，不承载 CuTe/CUTLASS 的 MMA 或 epilogue 实现。
// A[M,K]、B[N,K] 均沿 K 连续，按 A @ B^T 以 int32 累加后应用逐行/逐列 scale。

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
/// 污染相邻的三个 k。
__device__ __forceinline__ int32_t pack_int8x4(const int8_t *row, int k, int K) {
    int32_t packed = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (k + i < K) {
            packed |= static_cast<int32_t>(static_cast<uint8_t>(row[k + i])) << (8 * i);
        }
    }
    return packed;
}

}  // namespace nano_gemm
