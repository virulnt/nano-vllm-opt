#pragma once

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>

// 独立 per-token INT8/FP8 CUDA 量化的归约与量化 helper。
// 仅供 quant_per_token*.cu 复用，不与 producer-fused reduce.cuh 共享算子或 tile 策略。
// warp shuffle 后由 warp 0 汇总 block max；调用方须让整个 block 无分支到达归约点。

namespace nano_quant {

constexpr int kWarpSize = 32;
constexpr int kMaxWarps = 32;

/// \brief warp 内 max 归约，结果广播给 warp 内全部 lane。
/// \param value 本线程的局部值。
/// \return warp 内 32 个 value 的最大值。
///
/// 掩码固定 0xffffffff：调用方（block_reduce_max）保证整个 block 无分支地到达这里，
/// 尾部元素靠中性初值 0 处理而不是提前 return，所以 warp 恒满。
__device__ __forceinline__ float warp_reduce_max(float value) {
#pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset));
    }
    return value;
}

/// \brief block 级 max 归约：先 warp 内 shuffle，再由 warp 0 归约各 warp 结果并广播。
/// \param value 本线程的局部值。
/// \param scratch 调用方提供的 shared memory，长度至少 kMaxWarps。
/// \return 全 block 的最大值，每个线程拿到同一个值。
///
/// 内部含三次 __syncthreads，必须由整个 block 无分支地进入。最后一次同步保证所有人
/// 读完 scratch[0] 之后调用方才可能覆盖 scratch。
__device__ __forceinline__ float block_reduce_max(float value, float *scratch) {
    const int lane = threadIdx.x % kWarpSize;
    const int warp = threadIdx.x / kWarpSize;
    const int num_warps = (blockDim.x + kWarpSize - 1) / kWarpSize;

    value = warp_reduce_max(value);
    if (lane == 0) {
        scratch[warp] = value;
    }
    __syncthreads();

    float result = (threadIdx.x < num_warps) ? scratch[threadIdx.x] : 0.0f;
    if (warp == 0) {
        result = warp_reduce_max(result);
        if (lane == 0) {
            scratch[0] = result;
        }
    }
    __syncthreads();
    result = scratch[0];
    __syncthreads();
    return result;
}

// BF16 subnormal 行（absmax ~1e-38）的 scale 会小到让 FP32 倒数溢出成 inf：此后
// y*inf 把小值放大到满幅、0*inf 产生的 NaN 又被 clamp 折成下界。倒数不可用时退回
// 正确舍入的除法，与 operators/recurrent/gdn/cuda/gated_rmsnorm_quant.cu::quantize_e4m3 同口径。
__device__ __forceinline__ float quant_ratio(float y, float scale, float inv_scale) {
    return isfinite(inv_scale) ? y * inv_scale : __fdiv_rn(y, scale);
}

// 对称 per-token INT8 的量化口径，三个 backend 必须完全一致：
//   scale = absmax == 0 ? 1.0 : absmax / 127
//   q     = clamp(rint(x * (1/scale)), -127, 127)
// 全零行取 scale=1.0 而不是某个 epsilon——FP16 下 1e-8 会下溢成 0，之后除法产生 inf。
// 乘倒数（而非做除法）是为了和 Triton backend 同口径；与 PyTorch oracle 的精确除法
// 相比，两者最后一位并不总是相等，对拍门限因此按 1 LSB 计。
constexpr float kSymMax = 127.0f;

__device__ __forceinline__ float symmetric_scale(float absmax) {
    return absmax == 0.0f ? 1.0f : absmax / kSymMax;
}

__device__ __forceinline__ int8_t quantize_symmetric(float x, float scale, float inv_scale) {
    const float q = fminf(fmaxf(rintf(quant_ratio(x, scale, inv_scale)), -kSymMax), kSymMax);
    return static_cast<int8_t>(q);
}

// 对称 per-token FP8 E4M3 的量化口径，必须与 Triton backend 逐条一致
// （见 operators/quant/triton/per_token_fp8.py 的模块 docstring，那里记录了
// 定这套规则所依据的标量探针实测）：
//   scale = absmax == 0 ? 1.0 : absmax / 448
//   +-Inf 输入   -> 饱和到 +-448。不能任由 x * inv_scale 算：absmax=Inf 时
//                   inv_scale=0，IEEE inf*0=NaN 会产出一个与真 NaN 无法区分的假 NaN。
//   NaN  输入   -> 原样透传 NaN（E4M3FN 有 NaN 编码）。必须绕开 clamp：
//                   fminf/fmaxf 遇 NaN 返回另一个操作数，会把 NaN 静默折成 -448。
//   其余        -> clamp 到 [-448, 448] 再 cast。cast 本身不饱和，只在网格内舍入，
//                   超出网格上界会变成 NaN，所以 clamp 不能省。
//
// absmax 归约用 fmaxf，其 NaN 语义（返回非 NaN 操作数）与 Triton 的 tl.max 一致：
// 单个 NaN 元素不污染同行 scale。这是上面 "NaN 只污染自己" 策略成立的前提。
constexpr float kFp8Max = 448.0f;

__device__ __forceinline__ float fp8_scale(float absmax) {
    // 必须用 __fdiv_rn 而不是 `absmax / kFp8Max`：nvcc 在 -O3 下会把常量除数的除法
    // 换成倒数乘，结果比正确舍入低 1 ULP，实测（randn 4x256 fp16）与 Triton backend
    // 的 scale 逐行不等，并进一步把落在舍入分界的 payload 推到相邻 FP8 网格点。
    // __fdiv_rn 是 store_fp8.cu 已有的同类先例。
    return absmax == 0.0f ? 1.0f : __fdiv_rn(absmax, kFp8Max);
}

__device__ __forceinline__ __nv_fp8_e4m3 quantize_fp8(float x, float scale, float inv_scale) {
    if (x != x) {
        return __nv_fp8_e4m3(x);  // NaN 透传，不进 clamp
    }
    if (x == INFINITY) {
        return __nv_fp8_e4m3(kFp8Max);
    }
    if (x == -INFINITY) {
        return __nv_fp8_e4m3(-kFp8Max);
    }
    return __nv_fp8_e4m3(fminf(fmaxf(quant_ratio(x, scale, inv_scale), -kFp8Max), kFp8Max));
}

}  // namespace nano_quant
