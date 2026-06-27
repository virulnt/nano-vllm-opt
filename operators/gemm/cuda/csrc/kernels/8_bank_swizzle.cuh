#pragma once

// 8 Bank Conflicts (XOR Swizzle)：与 v7 的 padding 相对的另一种解法。
//
// 上游 v7/v8 分别是 Linearize 与 Offset(padding)，我们已经在 v7 用了 padding；
// 这里换一种在 int32 粒度上更"正统"的技巧——XOR swizzle：写入/读取 Bs 时，
// 列地址与 (row 的低位) 做异或，让原本对齐的周期错开，不需要浪费任何 padding
// 字节，也不改变 tile 的实际大小。这是 CUTLASS/cutlass swizzle 系列在真实高性能
// kernel 里用的手法，比 padding 更具代表性。
//
// 问题与 v7 相同（见 v7 文件头），解法不同：swizzle 只在存/取时对列号做一次
// `col ^ (row & mask)` 变换，物理布局仍是 BN 宽（无 padding），存和取用同一个
// 变换所以自洽——写入哪个 swizzled 地址，读取时用同样的公式就能找回。
//
// 已知取舍（v9 会给出实测结论）：swizzle 不消耗额外 smem，但异或运算本身有极小
// 的算术开销；padding 不需要额外运算但浪费 smem 带宽（多搬一列）。两者谁更快
// 是实现细节问题，不能靠代码推断，交给 benchmark.py 的实测数字。

#include "../common.cuh"

namespace nano_gemm {

// pack_int8x4 定义在 common.cuh。

/// \brief 4 路 swizzle：把 row 的低 2 位异或进 col，打散跨行的固定周期。
__device__ __forceinline__ int swizzle_col(int row, int col) { return col ^ ((row & 3) << 3); }

template <typename scalar_t, int BM, int BN, int BK, int TM, int TN, int NUM_THREADS>
__global__ __launch_bounds__(NUM_THREADS) void int8_gemm_v8_bank_swizzle(
    const int8_t* __restrict__ A, const int8_t* __restrict__ B, const float* __restrict__ a_scale,
    const float* __restrict__ b_scale, scalar_t* __restrict__ C, int M, int N, int K, int64_t lda,
    int64_t ldb, int64_t ldc) {
    static_assert(NUM_THREADS == (BM * BN) / (TM * TN), "线程数必须等于 block tile 的子块数");
    static_assert(BK % 4 == 0, "BK 必须是 4 的倍数才能整数个 int32 打包");
    constexpr int kBK4 = BK / 4;

    __shared__ int32_t As[kBK4][BM];
    __shared__ int32_t Bs[kBK4][BN]; // 列号统一经 swizzle_col 变换后存取，无需 padding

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
            const int n_local = inner_row + off;
            Bs[inner_k4][swizzle_col(inner_k4, n_local)] =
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
                reg_n[j] = Bs[k4][swizzle_col(k4, thread_col * TN + j)];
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
