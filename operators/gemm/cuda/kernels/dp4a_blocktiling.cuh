#pragma once

// 手写 INT8 GEMM kernel：dp4a block tiling 与 A/B 的 k-major shared-memory 转置。
// 仅复用 common.cuh 的 packing/epilogue helper，不复用 CuTe、CUTLASS 或上游 SGEMM 的布局。
// NUM_THREADS 线性映射为 (thread_row, thread_col)，As/Bs 为 [BK/4][BM/BN] 的 int32 pack。
// K、M 或 N 尾块由零填充和 mask 处理；调用方必须提供与模板匹配的完整 block。

#include "../common.cuh"

namespace nano_gemm {

template <typename scalar_t, int BM, int BN, int BK, int TM, int TN, int NUM_THREADS>
__global__ __launch_bounds__(NUM_THREADS) void int8_gemm_dp4a(const int8_t *__restrict__ A,
                                                              const int8_t *__restrict__ B,
                                                              const float *__restrict__ a_scale,
                                                              const float *__restrict__ b_scale,
                                                              scalar_t *__restrict__ C, int M, int N, int K,
                                                              int64_t lda, int64_t ldb, int64_t ldc) {
    static_assert(NUM_THREADS == (BM * BN) / (TM * TN), "线程数必须等于 block tile 的子块数");
    static_assert(BK % 4 == 0, "BK 必须是 4 的倍数才能整数个 int32 打包");
    constexpr int kBK4 = BK / 4;

    __shared__ int32_t As[kBK4][BM];  // (BK/4, BM)：转置后的 [k4][m]
    __shared__ int32_t Bs[kBK4][BN];  // (BK/4, BN)：转置后的 [k4][n]

    const int tid = threadIdx.x;
    constexpr int kColThreads = BN / TN;
    const int thread_col = tid % kColThreads;
    const int thread_row = tid / kColThreads;
    const int m0 = blockIdx.y * BM;
    const int n0 = blockIdx.x * BN;

    // 加载：每线程搬一个 int32（4 个 k），沿 k4 连续，转置写入 smem。
    const int inner_k4 = tid % kBK4;
    const int inner_row = tid / kBK4;
    constexpr int kRowStride = NUM_THREADS / kBK4;

    int32_t acc[TM][TN] = {};
    int32_t reg_m[TM];
    int32_t reg_n[TN];

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int k = k0 + inner_k4 * 4;
#pragma unroll
        for (int off = 0; off + kRowStride <= BM; off += kRowStride) {
            const int r = m0 + inner_row + off;
            As[inner_k4][inner_row + off] = (r < M) ? pack_int8x4(A + static_cast<int64_t>(r) * lda, k, K) : 0;
        }
#pragma unroll
        for (int off = 0; off + kRowStride <= BN; off += kRowStride) {
            const int r = n0 + inner_row + off;
            Bs[inner_k4][inner_row + off] = (r < N) ? pack_int8x4(B + static_cast<int64_t>(r) * ldb, k, K) : 0;
        }
        __syncthreads();

#pragma unroll
        for (int k4 = 0; k4 < kBK4; ++k4) {
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                reg_m[i] = As[k4][thread_row * TM + i];
            }
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                reg_n[j] = Bs[k4][thread_col * TN + j];
            }
#pragma unroll
            for (int i = 0; i < TM; ++i) {
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    acc[i][j] = __dp4a(reg_m[i], reg_n[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int m = m0 + thread_row * TM + i;
        if (m >= M) {
            continue;
        }
        const float as = a_scale[m];
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int n = n0 + thread_col * TN + j;
            if (n < N) {
                C[static_cast<int64_t>(m) * ldc + n] = dequantize<scalar_t>(acc[i][j], as, b_scale[n]);
            }
        }
    }
}

}  // namespace nano_gemm
