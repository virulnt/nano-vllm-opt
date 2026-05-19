#pragma once

// 12 Double Buffering (cuda::barrier)：全部线程都参与搬运和计算，靠异步拷贝
// 引擎而不是"半数线程专职搬运"来掩盖延迟。
//
// 线程映射：延续 v10 的 warp-tile 网格。与 v11 不同，这里**不做线程分组**——
//   NUM_THREADS 个线程全部参与每一块的搬运（用 `cuda::memcpy_async` 发起，不占用
//   计算流水线）和每一块的计算，靠两个 `cuda::barrier` 交替追踪"这块数据搬完了
//   没有"，而不是用线程编号的奇偶/半分来分工。
// 访存策略：`cuda::memcpy_async` 用 `cuda::aligned_size_t<4>` 声明 4 字节对齐，
//   这不只是"读 4 字节不越界"，源地址本身也必须 4 字节对齐——`lda`/`ldb` 不是
//   4 的倍数时（测试形状里的 K=33），行与行之间的偏移量会让部分行的起始地址
//   不对齐，异步拷贝会直接报 `misaligned address` 而不是算出错误结果（这一点
//   与本文件其余整数运算不同，是唯一一处越界之外还需要显式对齐检查的分支）。
//   只有「行有效 + `k+4<=K` + 源地址 4 字节对齐」三条同时成立才走异步拷贝，
//   其余（行越界、K 尾部、lda/ldb 非 4 对齐）一律退回同步的 `pack_int8x4`。
//   两种写入方式在同一个 `barrier.arrive()` 之前发生都是安全的——`cuda::barrier`
//   保证本线程在 arrive 之前的全部写入（无论是否走 memcpy_async）对其他线程在
//   对应 wait 之后可见，这是标准的 producer-consumer 用法。
// 同步不变式：frontBarrier 追踪当前正被计算的缓冲区，backBarrier 追踪正在被
//   异步搬入的下一缓冲区；每轮结束交换两个 barrier 指针。计算前必须
//   `frontBarrier.arrive_and_wait()`，保证异步搬运确实完成。
// 布局假设：延续 v6 起的转置 + int32 打包；计算逻辑复用 warptile.cuh。
// 非整除边界：见上文访存策略；M/N 越界在写回时逐元素判断。
// 已知瓶颈：本级的收益是否兑现取决于异步拷贝引擎在具体 SM 架构上的实际吞吐，
//   README 记录过上游在 A6000 上 v12 反而慢于 v10/v11——本项目的实测结论以
//   `operators/gemm/benchmark.py` 为准，不预设这一级一定更快。

#include "../common.cuh"
#include "warptile.cuh"

#include <cooperative_groups.h>
#include <cuda/barrier>

namespace nano_gemm {

// pack_int8x4 定义在 common.cuh。

template <typename scalar_t, int BM, int BN, int BK, int WM, int WN, int WMITER, int WNITER,
         int TM, int TN, int NUM_THREADS>
__global__ __launch_bounds__(NUM_THREADS) void int8_gemm_v12_double_buffer_async(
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
    static_assert(NUM_THREADS % kBK4 == 0, "线程数必须能整除 kBK4 才能均匀分工");
    constexpr int kRowStride = NUM_THREADS / kBK4;

    __shared__ int32_t As[2][kBK4][BM];
    __shared__ int32_t Bs[2][kBK4][BN];
    auto block = cooperative_groups::this_thread_block();
    __shared__ cuda::barrier<cuda::thread_scope_block> front_bar;
    __shared__ cuda::barrier<cuda::thread_scope_block> back_bar;
    auto* front = &front_bar;
    auto* back = &back_bar;
    if (block.thread_rank() == 0) {
        init(&front_bar, block.size());
        init(&back_bar, block.size());
    }
    __syncthreads();

    const int tid = threadIdx.x;
    const int inner_k4 = tid % kBK4;
    const int inner_row = tid / kBK4;

    const int warp_id = tid / kWarpSize;
    const int lane = tid % kWarpSize;
    constexpr int kWarpCols = BN / WN;
    const int warp_row = warp_id / kWarpCols;
    const int warp_col = warp_id % kWarpCols;
    const int lane_row = lane / kSubColThreads;
    const int lane_col = lane % kSubColThreads;

    const int m0 = blockIdx.y * BM;
    const int n0 = blockIdx.x * BN;

    // 每线程负责搬一个 int32 字；只有行有效 + K 不越界 + 源地址 4 字节对齐
    // 三者同时成立才走异步拷贝，否则退回同步 pack（越界安全，但也覆盖了
    // lda/ldb 非 4 对齐导致部分行起始地址不对齐的情形，见文件头访存策略）。
    auto load = [&](int buf, int k0, cuda::barrier<cuda::thread_scope_block>& bar) {
        const int k = k0 + inner_k4 * 4;
#pragma unroll
        for (int off = 0; off + kRowStride <= BM; off += kRowStride) {
            const int r = m0 + inner_row + off;
            int32_t* dst = &As[buf][inner_k4][inner_row + off];
            const int8_t* src = A + static_cast<int64_t>(r) * lda + k;
            const bool aligned = (reinterpret_cast<uintptr_t>(src) & 3u) == 0;
            if (r < M && k + 4 <= K && aligned) {
                cuda::memcpy_async(dst, src, cuda::aligned_size_t<4>(4), bar);
            } else {
                *dst = (r < M) ? pack_int8x4(A + static_cast<int64_t>(r) * lda, k, K) : 0;
            }
        }
#pragma unroll
        for (int off = 0; off + kRowStride <= BN; off += kRowStride) {
            const int r = n0 + inner_row + off;
            int32_t* dst = &Bs[buf][inner_k4][inner_row + off];
            const int8_t* src = B + static_cast<int64_t>(r) * ldb + k;
            const bool aligned = (reinterpret_cast<uintptr_t>(src) & 3u) == 0;
            if (r < N && k + 4 <= K && aligned) {
                cuda::memcpy_async(dst, src, cuda::aligned_size_t<4>(4), bar);
            } else {
                *dst = (r < N) ? pack_int8x4(B + static_cast<int64_t>(r) * ldb, k, K) : 0;
            }
        }
    };
    auto process = [&](int32_t acc[WMITER][WNITER][TM][TN], int buf) {
#pragma unroll
        for (int k4 = 0; k4 < kBK4; ++k4) {
            warptile_process<WM, WN, WMITER, WNITER, WSUBM, WSUBN, TM, TN>(
                acc, As[buf][k4], Bs[buf][k4], warp_row, warp_col, lane_row, lane_col);
        }
    };

    int32_t acc[WMITER][WNITER][TM][TN] = {};

    load(0, 0, *front); // 全部线程一起把第一块异步搬进 buffer0

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool has_next = k0 + BK < K;
        if (has_next) {
            load(1 - (k0 / BK) % 2, k0 + BK, *back); // 下一块搬进另一缓冲区
        }
        front->arrive_and_wait(); // 确认当前块真正搬完，而不只是发起了拷贝
        process(acc, (k0 / BK) % 2);
        auto* tmp = front;
        front = back;
        back = tmp;
    }

    warptile_store<WM, WN, WMITER, WNITER, WSUBM, WSUBN, TM, TN>(
        acc, C, a_scale, b_scale, m0, n0, M, N, ldc, warp_row, warp_col, lane_row, lane_col);
}

} // namespace nano_gemm
