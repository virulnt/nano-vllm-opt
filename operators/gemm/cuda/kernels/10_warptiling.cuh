#pragma once

// 10 Warptiling：在 block tile 与 thread tile 之间插入 warp tile 这一层。
//
// 线程映射：block 内 NUM_THREADS/32 个 warp 排成 (BM/WM) x (BN/WN) 的 2D 网格，
//   每个 warp 独占一块 WM x WN 的输出。warp 内再切 WMITER x WNITER 个 WSUBM x WSUBN
//   子块，每个子块由 32 个线程按 TM x TN 分工——这一层与第 5/6 级的 threadRow/
//   threadCol 完全同构，只是范围从"整个 block"缩小到"一个 warp subtile"。
// 为什么这样切：warp 是 SM 上调度与同步的自然单位。固定 warp 的输出区域后，
//   warp 内 32 个线程读 smem 的地址范围更集中，同一 warp 反复读同一小块 As/Bs，
//   命中率和访存合并度都比"线程编号从 0 撒到 NUM_THREADS-1"更可控；这也是
//   v11/v12 双缓冲能够按 warp 切分职责的前提。
// 布局假设：沿用 v6 起的转置 + int32 打包，As[k4][m]、Bs[k4][n]，dp4a 计算。
//   实际的取寄存器/累加/写回逻辑抽到 warptile.cuh，供 v11/v12 复用。
// 同步不变式：两次 __syncthreads；越界填 0，全 block 无分支到达。
// 非整除边界：pack_int8x4 处理 K 尾部；M/N 越界在写回时逐元素判断。
// 已知瓶颈（v11/v12 要解决的）：K 方向仍是"整块搬完再整块算"，global->smem 的
//   延迟没有被计算掩盖，每次 __syncthreads 之间 SM 有一段时间在等数据到达。

#include "../common.cuh"
#include "warptile.cuh"

namespace nano_gemm {

// pack_int8x4 定义在 common.cuh。

template <typename scalar_t, int BM, int BN, int BK, int WM, int WN, int WMITER, int WNITER,
         int TM, int TN, int NUM_THREADS>
__global__ __launch_bounds__(NUM_THREADS) void int8_gemm_v10_warptiling(
    const int8_t* __restrict__ A, const int8_t* __restrict__ B, const float* __restrict__ a_scale,
    const float* __restrict__ b_scale, scalar_t* __restrict__ C, int M, int N, int K, int64_t lda,
    int64_t ldb, int64_t ldc) {
    static_assert(BK % 4 == 0, "BK 必须是 4 的倍数才能整数个 int32 打包");
    static_assert(BM % WM == 0 && BN % WN == 0, "warp tile 必须整除 block tile");
    constexpr int kBK4 = BK / 4;
    constexpr int kNumWarps = NUM_THREADS / kWarpSize;
    static_assert((BM / WM) * (BN / WN) == kNumWarps, "warp 网格必须恰好覆盖全部 warp");

    constexpr int WSUBM = WM / WMITER;
    constexpr int WSUBN = WN / WNITER;
    static_assert(WSUBM % TM == 0 && WSUBN % TN == 0, "warp subtile 必须整除 thread tile");
    constexpr int kSubColThreads = WSUBN / TN;
    static_assert(kSubColThreads * (WSUBM / TM) == kWarpSize, "warp subtile 必须恰好覆盖 32 线程");

    __shared__ int32_t As[kBK4][BM];
    __shared__ int32_t Bs[kBK4][BN];

    const int tid = threadIdx.x;
    const int warp_id = tid / kWarpSize;
    const int lane = tid % kWarpSize;
    constexpr int kWarpCols = BN / WN;
    const int warp_row = warp_id / kWarpCols;
    const int warp_col = warp_id % kWarpCols;
    const int lane_row = lane / kSubColThreads;
    const int lane_col = lane % kSubColThreads;

    const int m0 = blockIdx.y * BM;
    const int n0 = blockIdx.x * BN;

    const int inner_k4 = tid % kBK4;
    const int inner_row = tid / kBK4;
    constexpr int kRowStride = NUM_THREADS / kBK4;

    int32_t acc[WMITER][WNITER][TM][TN] = {};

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
            warptile_process<WM, WN, WMITER, WNITER, WSUBM, WSUBN, TM, TN>(
                acc, As[k4], Bs[k4], warp_row, warp_col, lane_row, lane_col);
        }
        __syncthreads();
    }

    warptile_store<WM, WN, WMITER, WNITER, WSUBM, WSUBN, TM, TN>(
        acc, C, a_scale, b_scale, m0, n0, M, N, ldc, warp_row, warp_col, lane_row, lane_col);
}

} // namespace nano_gemm
