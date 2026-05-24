#pragma once

// v10/v11/v12 共用的 warp-tile 装载与计算逻辑。
//
// 抽出来的理由：v11（双缓冲/半线程搬运）与 v12（异步双缓冲）都是在 v10 的
// warp-tile 计算核心之外包一层不同的取数调度，如果三份各自内联一遍这段
// WMITER x WNITER x TM x TN 的寄存器计算循环，任何一处笔误都会让三个 kernel
// 在同一个 bug 上各自错一次而互相发现不了。

#include "../common.cuh"

namespace nano_gemm {

/// \brief 从 As/Bs 的一个 k4 切片取出 warp-tile 的寄存器 fragment 并做 dp4a 累加。
/// \tparam WMITER/WNITER warp 内子块沿 M/N 的迭代次数。
/// \tparam TM/TN 每线程负责的输出元素数。
/// \param acc [WMITER][WNITER][TM][TN] 累加器，原地更新。
/// \param As/Bs 指向当前 k4 切片的行首（已经定位到 As[k4]/Bs[k4]）。
/// \param warp_row/warp_col 本 warp 在 block 内的 warp 网格坐标（乘 WM/WN 后是像素偏移）。
/// \param lane_row/lane_col 本线程在 warp subtile 内的坐标。
///
/// 调用方必须保证 As/Bs 已经写完并 `__syncthreads()` 过。
template <int WM, int WN, int WMITER, int WNITER, int WSUBM, int WSUBN, int TM, int TN>
__device__ __forceinline__ void warptile_process(int32_t acc[WMITER][WNITER][TM][TN],
                                                 const int32_t* As, const int32_t* Bs,
                                                 int warp_row, int warp_col, int lane_row,
                                                 int lane_col) {
    int32_t reg_m[WMITER][TM];
    int32_t reg_n[WNITER][TN];
#pragma unroll
    for (int wm = 0; wm < WMITER; ++wm) {
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            reg_m[wm][i] = As[warp_row * WM + wm * WSUBM + lane_row * TM + i];
        }
    }
#pragma unroll
    for (int wn = 0; wn < WNITER; ++wn) {
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            reg_n[wn][j] = Bs[warp_col * WN + wn * WSUBN + lane_col * TN + j];
        }
    }
#pragma unroll
    for (int wm = 0; wm < WMITER; ++wm) {
#pragma unroll
        for (int wn = 0; wn < WNITER; ++wn) {
#pragma unroll
            for (int i = 0; i < TM; ++i) {
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    acc[wm][wn][i][j] = __dp4a(reg_m[wm][i], reg_n[wn][j], acc[wm][wn][i][j]);
                }
            }
        }
    }
}

/// \brief 把 warp-tile 累加结果反量化写回 C。
template <int WM, int WN, int WMITER, int WNITER, int WSUBM, int WSUBN, int TM, int TN,
         typename scalar_t>
__device__ __forceinline__ void warptile_store(const int32_t acc[WMITER][WNITER][TM][TN],
                                               scalar_t* C, const float* a_scale,
                                               const float* b_scale, int m0, int n0, int M, int N,
                                               int64_t ldc, int warp_row, int warp_col,
                                               int lane_row, int lane_col) {
#pragma unroll
    for (int wm = 0; wm < WMITER; ++wm) {
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            const int m = m0 + warp_row * WM + wm * WSUBM + lane_row * TM + i;
            if (m >= M) {
                continue;
            }
            const float as = a_scale[m];
#pragma unroll
            for (int wn = 0; wn < WNITER; ++wn) {
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    const int n = n0 + warp_col * WN + wn * WSUBN + lane_col * TN + j;
                    if (n < N) {
                        C[static_cast<int64_t>(m) * ldc + n] =
                            dequantize<scalar_t>(acc[wm][wn][i][j], as, b_scale[n]);
                    }
                }
            }
        }
    }
}

} // namespace nano_gemm
