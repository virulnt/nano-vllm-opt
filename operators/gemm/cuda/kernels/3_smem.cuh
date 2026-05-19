#pragma once

// 3 SMEM Caching：把 A/B 的 tile 搬进 shared memory 复用，**不转置**。
//
// 线程映射：blockDim.x = TILE*TILE 线性化；threadRow = tid / TILE、threadCol = tid % TILE，
//   每线程仍只算一个输出元素。
// 布局假设：As[m][k]、Bs[n][k]——都是从 global 直接搬过来的自然布局，不做转置。
//   这是本级刻意留下的问题（第 6 级才解决）：内层循环 `As[threadRow][kk]` 沿 kk 连续
//   （好），但 `Bs[threadCol][kk]` 同一 warp 内 32 个 threadCol 各扫不同行，
//   同一 kk 列上 32 个 lane 相隔 TILE 个字节，是一次分散访存。
//   上游 SGEMM_CUDA 因为它的 B 是 [K,N] 天然 k-major，从不需要转置 B；
//   我们的 B 是 [N,K]（nn.Linear 权重布局），所以这个问题在 A 和 B 上同时存在，
//   比上游更严重——这正是第 6 级要一次性解决两边的原因。
// 访存策略：每个 k tile 只从 global 读一次，之后 TILE 次乘加全部命中 smem。
// 同步不变式：两次 __syncthreads；越界填 0，全 block 无分支到达。
// 非整除边界：越界填 0（int32 累加的中性元），写回才判 (m<M && n<N)。

#include "../common.cuh"

namespace nano_gemm {

template <typename scalar_t, int TILE>
__global__ void int8_gemm_v3_smem(const int8_t* __restrict__ A, const int8_t* __restrict__ B,
                                  const float* __restrict__ a_scale,
                                  const float* __restrict__ b_scale, scalar_t* __restrict__ C,
                                  int M, int N, int K, int64_t lda, int64_t ldb, int64_t ldc) {
    __shared__ int8_t As[TILE][TILE]; // [m][k]，自然布局
    __shared__ int8_t Bs[TILE][TILE]; // [n][k]，自然布局

    const int thread_row = threadIdx.x / TILE;
    const int thread_col = threadIdx.x % TILE;
    const int m0 = blockIdx.y * TILE;
    const int n0 = blockIdx.x * TILE;
    const int m = m0 + thread_row;
    const int n = n0 + thread_col;

    int32_t acc = 0;
    for (int k0 = 0; k0 < K; k0 += TILE) {
        // 加载阶段复用同一对 (thread_row, thread_col)：对 A 是 (m偏移,k偏移)，
        // 对 B 是 (n偏移,k偏移)——TILE x TILE 恰好同时覆盖两个 tile，与上游同一手法。
        const int k = k0 + thread_col;
        As[thread_row][thread_col] =
            (m < M && k < K) ? A[static_cast<int64_t>(m) * lda + k] : int8_t(0);
        Bs[thread_row][thread_col] =
            (n0 + thread_row < N && k < K) ? B[static_cast<int64_t>(n0 + thread_row) * ldb + k]
                                            : int8_t(0);
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < TILE; ++kk) {
            acc += static_cast<int32_t>(As[thread_row][kk]) *
                   static_cast<int32_t>(Bs[thread_col][kk]);
        }
        __syncthreads();
    }

    if (m < M && n < N) {
        C[static_cast<int64_t>(m) * ldc + n] = dequantize<scalar_t>(acc, a_scale[m], b_scale[n]);
    }
}

} // namespace nano_gemm
