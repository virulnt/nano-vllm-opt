#pragma once

// 1 Naive：每线程算 C 的一个元素，且**故意用坏的线程映射**。
//
// 线程映射：threadIdx.x -> m（行），threadIdx.y -> n（列）。
//   这是本级的全部意义所在：同一 warp 内 32 个连续的 threadIdx.x 对应 C 的 32 个不同
//   **行**，写回地址相隔 ldc 个元素，一条 warp 指令散成 32 次访存事务。读 A 时同理，
//   32 个线程各扫一整行。第 2 级只把这个映射换个方向，不动任何其他东西。
// 访存策略：不用 shared memory，A/B 的每个元素被重复读 N/M 次。
// 非整除边界：靠 (m < M && n < N) 显式判断，无 tile 对齐要求。
// 数值口径：int32 累加，epilogue 一次反量化。全阶梯一致。
//
// 与上游 SGEMM_CUDA 的 k1 对应，改动：FP32->INT8、B 由 [K,N] 变 [N,K]、
// alpha/beta epilogue 换成 per-row x per-col 反量化。

#include "../common.cuh"

namespace nano_gemm {

template <typename scalar_t>
__global__ void int8_gemm_v1_naive(const int8_t* __restrict__ A, const int8_t* __restrict__ B,
                                   const float* __restrict__ a_scale,
                                   const float* __restrict__ b_scale, scalar_t* __restrict__ C,
                                   int M, int N, int K, int64_t lda, int64_t ldb, int64_t ldc) {
    // 刻意让 x 走 M：warp 内相邻 lane 落在不同的 C 行上，访存无法合并。
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = blockIdx.y * blockDim.y + threadIdx.y;
    if (m >= M || n >= N) {
        return;
    }

    const int8_t* a_row = A + static_cast<int64_t>(m) * lda;
    const int8_t* b_row = B + static_cast<int64_t>(n) * ldb;

    int32_t acc = 0;
    for (int k = 0; k < K; ++k) {
        acc += static_cast<int32_t>(a_row[k]) * static_cast<int32_t>(b_row[k]);
    }

    C[static_cast<int64_t>(m) * ldc + n] = dequantize<scalar_t>(acc, a_scale[m], b_scale[n]);
}

} // namespace nano_gemm
