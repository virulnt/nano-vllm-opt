#pragma once

// 7 Bank Conflicts (Padding)：给 Bs 的行加一列 padding，错开 bank。
//
// 与上游的对应关系说明：上游 v7"Linearize"操作的是被 float4 拆开的 4 个标量分量，
// 把它们重排到不同的 bank 分组里。我们在 v6 已经把 4 个 k 打包成一个 dp4a 整词，
// 计算时按整词读取，没有"标量分量"可拆——所以这里不套用上游 v7 的具体手法，
// 而是复刻同一类问题的另一种经典解法：padding。
//
// 问题（承接 v6 的注释）：`Bs[k4][thread_col*TN+j]` 里，warp 内 kColThreads 个
// 不同 thread_col 之间地址间隔 TN 个 int32，当 TN 与 32（bank 数）不互质时
// （TN=8 时是 4 路重复），会形成周期性的 bank 冲突。
// 修复：把 Bs 的行宽度从 BN padding 到 BN+1，让「跨行」引入的偏移量与 32 不再
// 有公约数，从而打乱周期性——这正是 upstream v8（Bank Conflicts Offset）的手法，
// 我们把它前移到这一级，因为它比 Linearize 更容易在 int32 粒度上保持正确。
//
// 已知瓶颈（v8 要对比的）：padding 是否值得，取决于它有没有破坏合并访存——
// 这里只 pad 了 Bs 的"跨行"维度，不影响单次 dp4a 读取的连续性，所以预期比
// upstream 的 v7/v8（会破坏 float4 向量化）风险更低，但仍需 benchmark 验证，
// 不能假设它一定赢：README 记录过 upstream 在 A6000 上 k7/k8 反而比 k6 慢。

#include "../common.cuh"

namespace nano_gemm {

// pack_int8x4 定义在 common.cuh。

template <typename scalar_t, int BM, int BN, int BK, int TM, int TN, int NUM_THREADS>
__global__ __launch_bounds__(NUM_THREADS) void int8_gemm_v7_bank_padding(
    const int8_t* __restrict__ A, const int8_t* __restrict__ B, const float* __restrict__ a_scale,
    const float* __restrict__ b_scale, scalar_t* __restrict__ C, int M, int N, int K, int64_t lda,
    int64_t ldb, int64_t ldc) {
    static_assert(NUM_THREADS == (BM * BN) / (TM * TN), "线程数必须等于 block tile 的子块数");
    static_assert(BK % 4 == 0, "BK 必须是 4 的倍数才能整数个 int32 打包");
    constexpr int kBK4 = BK / 4;
    constexpr int kPad = 1; // 打破 TN 与 32 的公约数周期

    __shared__ int32_t As[kBK4][BM];
    __shared__ int32_t Bs[kBK4][BN + kPad];

    const int tid = threadIdx.x;
    constexpr int kColThreads = BN / TN;
    const int thread_col = tid % kColThreads;
    const int thread_row = tid / kColThreads;
    const int m0 = blockIdx.y * BM;
    const int n0 = blockIdx.x * BN;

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
            As[inner_k4][inner_row + off] =
                (r < M) ? pack_int8x4(A + static_cast<int64_t>(r) * lda, k, K) : 0;
        }
#pragma unroll
        for (int off = 0; off + kRowStride <= BN; off += kRowStride) {
            const int r = n0 + inner_row + off;
            Bs[inner_k4][inner_row + off] =
                (r < N) ? pack_int8x4(B + static_cast<int64_t>(r) * ldb, k, K) : 0;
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
                C[static_cast<int64_t>(m) * ldc + n] =
                    dequantize<scalar_t>(acc[i][j], as, b_scale[n]);
            }
        }
    }
}

} // namespace nano_gemm
