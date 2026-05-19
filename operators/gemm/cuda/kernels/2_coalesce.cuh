#pragma once

// 2 GMEM Coalescing：只把第 1 级的线程映射转个方向。
//
// 线程映射：threadIdx 线性化后 tid % TILE -> n、tid / TILE -> m。
//   同一 warp 的 32 个 lane 现在落在 C 的**同一行、连续 32 列**上，写回合并成一条
//   128 字节事务；读 B 时 32 个 lane 读 B 的 32 个不同行的**同一个 k**——仍然分散，
//   这是第 3 级搬 shared memory 要解决的问题。
// 访存策略：同第 1 级，不用 shared memory。唯一变化是访存的空间局部性。
// 非整除边界：(m < M && n < N)。
//
// 对应上游 k2。上游这一级把 A 的读取变成 warp 内广播、C 的写回变成合并；
// 我们因为 B 是 [N,K] 而非 [K,N]，B 的读取模式与上游不同（上游读 B 的一行、
// 我们读 B 的一列），所以本级的收益主要来自 C 的写回与 A 的广播。

#include "../common.cuh"

namespace nano_gemm {

template <typename scalar_t, int TILE>
__global__ void int8_gemm_v2_coalesce(const int8_t* __restrict__ A, const int8_t* __restrict__ B,
                                      const float* __restrict__ a_scale,
                                      const float* __restrict__ b_scale, scalar_t* __restrict__ C,
                                      int M, int N, int K, int64_t lda, int64_t ldb, int64_t ldc) {
    const int m = blockIdx.y * TILE + (threadIdx.x / TILE);
    const int n = blockIdx.x * TILE + (threadIdx.x % TILE);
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
