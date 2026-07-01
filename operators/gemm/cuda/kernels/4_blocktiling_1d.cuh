#pragma once

// 4 1D Blocktiling：每线程算一列 TM 个结果，不转置。
//
// 线程映射：NUM_THREADS = (BM*BN)/TM；threadCol = tid % BN、threadRow = tid / BN。
//   每线程负责 C 的 [m0 + threadRow*TM, +TM) x [n0 + threadCol] 一根列条。
// 布局假设：As[m][k]、Bs[n][k]，自然布局不转置（理由同第 3 级）。
// 访存策略：内层每个 dotIdx 从 Bs 读 1 次、从 As 读 TM 次，做 TM 次乘加——
//   Bs 的那次读被 TM 个乘加摊薄，这是 1D blocktiling 的全部收益，与 smem 是否
//   转置无关。相比第 3 级的「1 次乘加 / 2 次 smem 读」，这里是
//   「TM 次乘加 / (TM+1) 次 smem 读」。
// 加载切分：一个 tile 的元素数未必等于线程数，用 rowStride 分多趟搬；
//   加载沿 k 走的方向取决于线程映射，这里让相邻 tid 沿 k 连续，保证 global 读合并。
// 同步不变式：两次 __syncthreads；越界填 0，全 block 无分支到达。
// 非整除边界：加载时填 0，写回时逐元素判 (m<M && n<N)。上游这一级起不再做边界
//   检查、要求 M/N 是 tile 整数倍；本项目不能这样——decode 的 M=1、Qwen3-4B 的 N
//   都不保证对齐，spec §7.1 要求 M in {0,1,8,33} 与 K/N 非整除全覆盖。
// 已知瓶颈（第 6 级要解决的）：Bs[dotIdx][threadCol] 沿 dotIdx 跨 BN 个字节，
//   而 As[..][dotIdx] 同一 warp 内 TM 行也各自跨 BK 个字节——两边都还是逐字节
//   标量访问，没有向量化，也没有解决 tile 内的 bank 分布问题。

#include "../common.cuh"

namespace nano_gemm {

template <typename scalar_t, int BM, int BN, int BK, int TM, int NUM_THREADS>
__global__ __launch_bounds__(NUM_THREADS) void int8_gemm_v4_blocktiling_1d(
    const int8_t* __restrict__ A, const int8_t* __restrict__ B, const float* __restrict__ a_scale,
    const float* __restrict__ b_scale, scalar_t* __restrict__ C, int M, int N, int K, int64_t lda,
    int64_t ldb, int64_t ldc) {
    static_assert(NUM_THREADS == (BM * BN) / TM, "线程数必须等于 block tile 的列条数");
    static_assert(BM % TM == 0, "BM 必须被 TM 整除");

    __shared__ int8_t As[BM][BK]; // [m][k]
    __shared__ int8_t Bs[BN][BK]; // [n][k]

    const int tid = threadIdx.x;
    const int thread_col = tid % BN;
    const int thread_row = tid / BN;
    const int m0 = blockIdx.y * BM;
    const int n0 = blockIdx.x * BN;

    // 加载索引：相邻 lane 沿 k 走，保证 global 合并；每趟覆盖 rowStride 行。
    const int inner_k = tid % BK;
    const int inner_row = tid / BK;
    constexpr int kRowStride = NUM_THREADS / BK;

    int32_t acc[TM] = {};

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int k = k0 + inner_k;
#pragma unroll
        for (int off = 0; off + kRowStride <= BM; off += kRowStride) {
            const int r = m0 + inner_row + off;
            As[inner_row + off][inner_k] =
                (r < M && k < K) ? A[static_cast<int64_t>(r) * lda + k] : int8_t(0);
        }
#pragma unroll
        for (int off = 0; off + kRowStride <= BN; off += kRowStride) {
            const int r = n0 + inner_row + off;
            Bs[inner_row + off][inner_k] =
                (r < N && k < K) ? B[static_cast<int64_t>(r) * ldb + k] : int8_t(0);
        }
        __syncthreads();

#pragma unroll
        for (int dot = 0; dot < BK; ++dot) {
            // 这一个 b 会被下面 TM 次乘加复用，是本级的核心。
            const int32_t b = static_cast<int32_t>(Bs[thread_col][dot]);
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                acc[i] += static_cast<int32_t>(As[thread_row * TM + i][dot]) * b;
            }
        }
        __syncthreads();
    }

    const int n = n0 + thread_col;
    if (n >= N) {
        return;
    }
    const float bs = b_scale[n];
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int m = m0 + thread_row * TM + i;
        if (m < M) {
            C[static_cast<int64_t>(m) * ldc + n] = dequantize<scalar_t>(acc[i], a_scale[m], bs);
        }
    }
}

} // namespace nano_gemm
