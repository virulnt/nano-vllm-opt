#pragma once

// 11 Double Buffering (Warp Specialization)：半数线程搬运，全部线程计算。
//
// 线程映射：延续 v10 的 warp-tile 网格（每个线程仍有自己的 warp_row/warp_col/
//   lane_row/lane_col，用于计算，与是否搬运无关）。额外按 `tid < NUM_THREADS/2`
//   把线程分两组：搬运时只用半数线程的编号当"假装只有一半线程"的加载索引
//   （`loader_id = tid % (NUM_THREADS/2)`），计算时两组线程都参与、共享同一份 smem。
// 访存策略：两块 smem 缓冲区轮流用。当前缓冲区正被全部线程读取计算的同时，
//   另一半线程组已经在把下一块数据搬进另一块缓冲区——global 访存延迟被计算
//   掩盖，而不是像 v10 那样每次都在 __syncthreads 上干等。
// 同步不变式：与上游一致，A 组（tid<NUM_THREADS/2）先算当前块、再算下一块、
//   再搬第三块；B 组先搬当前+1 块、再算当前块、再算下一块——两组的"搬"和"算"
//   交错开，靠三次 __syncthreads 保证读写不冲突。这个交错顺序是本级的核心，
//   不能简化成"先全部搬完再全部算"，否则退化回 v10。
// 布局假设：延续 v6 起的转置 + int32 打包；计算逻辑复用 warptile.cuh。
// 非整除边界：pack_int8x4 处理 K 尾部；M/N 越界在写回时逐元素判断。
// 已知瓶颈（v12 要解决的）：半数线程专职搬运意味着这些线程在计算阶段闲置，
//   有效计算线程数被砍半；v12 换用 `cuda::memcpy_async` 让全部线程都能算，
//   搬运工作交给异步拷贝引擎而不是占用计算线程的时间片。

#include "../common.cuh"
#include "warptile.cuh"

namespace nano_gemm {

// pack_int8x4 定义在 common.cuh。

template <typename scalar_t, int BM, int BN, int BK, int WM, int WN, int WMITER, int WNITER,
         int TM, int TN, int NUM_THREADS>
__global__ __launch_bounds__(NUM_THREADS) void int8_gemm_v11_double_buffer_split(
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

    constexpr int kNumLoaders = NUM_THREADS / 2;
    static_assert(kNumLoaders % kBK4 == 0, "半数线程数必须能整除 kBK4 才能均匀分工");
    constexpr int kRowStride = kNumLoaders / kBK4;

    __shared__ int32_t As[2][kBK4][BM];
    __shared__ int32_t Bs[2][kBK4][BN];

    const int tid = threadIdx.x;
    const bool second_half = tid >= kNumLoaders;
    const int loader_id = tid % kNumLoaders;
    const int loader_k4 = loader_id % kBK4;
    const int loader_row = loader_id / kBK4;

    const int warp_id = tid / kWarpSize;
    const int lane = tid % kWarpSize;
    constexpr int kWarpCols = BN / WN;
    const int warp_row = warp_id / kWarpCols;
    const int warp_col = warp_id % kWarpCols;
    const int lane_row = lane / kSubColThreads;
    const int lane_col = lane % kSubColThreads;

    const int m0 = blockIdx.y * BM;
    const int n0 = blockIdx.x * BN;

    // load(buf, k0)：只由当前调用它的半数线程执行，另外半数线程不应调用。
    auto load = [&](int buf, int k0) {
        const int k = k0 + loader_k4 * 4;
#pragma unroll
        for (int off = 0; off + kRowStride <= BM; off += kRowStride) {
            const int r = m0 + loader_row + off;
            As[buf][loader_k4][loader_row + off] =
                (r < M) ? pack_int8x4(A + static_cast<int64_t>(r) * lda, k, K) : 0;
        }
#pragma unroll
        for (int off = 0; off + kRowStride <= BN; off += kRowStride) {
            const int r = n0 + loader_row + off;
            Bs[buf][loader_k4][loader_row + off] =
                (r < N) ? pack_int8x4(B + static_cast<int64_t>(r) * ldb, k, K) : 0;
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

    if (!second_half) {
        load(0, 0); // A 组先把第一块搬进 buffer0
    }
    __syncthreads();

    for (int k0 = 0; k0 < K; k0 += 2 * BK) {
        const bool has_next = k0 + BK < K;
        if (!second_half) {
            process(acc, 0);
            __syncthreads();
            if (has_next) {
                process(acc, 1);
            }
            __syncthreads();
            if (k0 + 2 * BK < K) {
                load(0, k0 + 2 * BK); // 提前把第三块搬进 buffer0
            }
        } else {
            if (has_next) {
                load(1, k0 + BK); // B 组把下一块搬进 buffer1，先于本轮计算
            }
            __syncthreads();
            process(acc, 0);
            __syncthreads();
            if (has_next) {
                process(acc, 1);
            }
        }
        __syncthreads();
    }

    warptile_store<WM, WN, WMITER, WNITER, WSUBM, WSUBN, TM, TN>(
        acc, C, a_scale, b_scale, m0, n0, M, N, ldc, warp_row, warp_col, lane_row, lane_col);
}

} // namespace nano_gemm
