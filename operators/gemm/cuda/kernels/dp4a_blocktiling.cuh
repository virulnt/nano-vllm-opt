#pragma once

// INT8 GEMM 主 kernel：2D blocktiling + A/B 双向 k-major 转置 + dp4a 向量化内积。
//
// 只用标量整数指令（__dp4a，sm_61+），不含 tensor core mma；tensor core 路线由
// operators/gemm/cutlass 承担。转置的载体是 int32（4 个 int8 x 8bit）而不是 float4：
// INT8 的"向量化单位"本来就是 dp4a 能吃的 4 元素打包，一条 dp4a 同时完成 4 次乘加。
// A 与 B 都是行主序、沿 K 连续（B 是 [N,K]，算 A @ B^T），所以两边都要转成 k-major
// 才能让 fragment 读连续——这一点与上游 siboehm/SGEMM_CUDA 只转置 A 不同，那里的
// B 是 [K,N]，天然 k-major。
//
// 线程映射：NUM_THREADS 线性化；thread_col = tid % (BN/TN)、thread_row = tid / (BN/TN)。
// 布局假设：As[BK/4][BM]、Bs[BK/4][BN]，元素类型是 int32（每个装 4 个连续 k）。
//   转置后 As[k4][m] 沿 m 连续，取 TM 个连续 m 的 fragment 是一次合并读；Bs[k4][n] 同理。
// 访存策略：加载时按 4 字节 pack 后转置写入；计算时每个 k4 迭代读 TM+TN 个 int32
//   fragment，做 TM*TN 次 dp4a。算术强度由 TM*TN 对 TM+TN 决定，向量化带来的是访存
//   合并，不是访存次数减少。
// 同步不变式：两次 __syncthreads；越界填 0（pack_int8x4 逐字节判断），全 block 无分支。
// 非整除边界：K 不是 4 的倍数、M/N 不是 tile 整数倍都由 pack_int8x4 的逐字节 mask 处理。
//
// tile 形状由 int8_gemm.cu 按 M 实例化两组模板参数，见该文件的选择依据。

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
