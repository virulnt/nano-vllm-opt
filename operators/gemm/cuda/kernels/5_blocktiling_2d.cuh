#pragma once

// 5 2D Blocktiling：每线程算 TM x TN 的结果块，不转置。
//
// 线程映射：NUM_THREADS = (BM*BN)/(TM*TN)；threadCol = tid % (BN/TN)、
//   threadRow = tid / (BN/TN)。每线程负责 C 的一个 TM x TN 子块。
// 访存策略：内层每个 dotIdx 从 smem 读 TM+TN 个值，做 TM*TN 次乘加。
//   TM=TN=8 时是「64 次乘加 / 16 次 smem 读」，比第 4 级又高了一个量级——这是
//   CUDA core 上靠寄存器复用能做到的主要一步，与转置与否无关。
// 布局假设：As[m][k]、Bs[n][k]，自然布局仍不转置（理由同第 3/4 级）。
// 同步不变式：两次 __syncthreads；越界填 0，全 block 无分支到达。
// 非整除边界：加载填 0 + 写回逐元素判界。
//   上游这一级用 `if (M >= 128 and N >= 128)` 在小尺寸时退回 64x64 tile，
//   那是因为上游 kernel 根本没有边界检查；本项目有，所以**不需要这个退路**，
//   小 M 只是算得浪费（M=1 时 128 行 tile 里 127 行是填充），不会算错。
// 已知瓶颈（第 6 级要解决的）：smem 仍是逐字节标量访问——读一个 int8 要一条
//   LDS.U8，寄存器里也只装一个 k；Bs[threadCol][dot] 沿 dot 跨 BK 字节，
//   同 warp 内 TN 个 threadCol 相邻但各自独立取址，凑不出一次合并/向量化读。
//   把 As/Bs 转置成 k-major 之后，固定 dot、变 m/n 的读才能连续，
//   才谈得上用 int32 打包 4 个 k 做向量化 + dp4a。

#include "../common.cuh"

namespace nano_gemm {

template <typename scalar_t, int BM, int BN, int BK, int TM, int TN, int NUM_THREADS>
__global__ __launch_bounds__(NUM_THREADS) void int8_gemm_v5_blocktiling_2d(
    const int8_t* __restrict__ A, const int8_t* __restrict__ B, const float* __restrict__ a_scale,
    const float* __restrict__ b_scale, scalar_t* __restrict__ C, int M, int N, int K, int64_t lda,
    int64_t ldb, int64_t ldc) {
    static_assert(NUM_THREADS == (BM * BN) / (TM * TN), "线程数必须等于 block tile 的子块数");
    static_assert(BM % TM == 0 && BN % TN == 0, "block tile 必须被 thread tile 整除");

    __shared__ int8_t As[BM][BK]; // [m][k]
    __shared__ int8_t Bs[BN][BK]; // [n][k]

    const int tid = threadIdx.x;
    constexpr int kColThreads = BN / TN;
    const int thread_col = tid % kColThreads;
    const int thread_row = tid / kColThreads;
    const int m0 = blockIdx.y * BM;
    const int n0 = blockIdx.x * BN;

    const int inner_k = tid % BK;
    const int inner_row = tid / BK;
    constexpr int kRowStride = NUM_THREADS / BK;

    int32_t acc[TM][TN] = {};
    int32_t reg_m[TM];
    int32_t reg_n[TN];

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
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                reg_m[i] = static_cast<int32_t>(As[thread_row * TM + i][dot]);
            }
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                reg_n[j] = static_cast<int32_t>(Bs[thread_col * TN + j][dot]);
            }
#pragma unroll
            for (int i = 0; i < TM; ++i) {
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    acc[i][j] += reg_m[i] * reg_n[j];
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
                C[static_cast<int64_t>(m) * ldc + n] =
                    dequantize<scalar_t>(acc[i][j], as, b_scale[n]);
            }
        }
    }
}

} // namespace nano_gemm
