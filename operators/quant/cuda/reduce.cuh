#pragma once

// producer-fused INT8/FP8 量化共用的归约、对齐和量化 helper。
// 仅供本目录融合 kernel 复用；调用方须满足 block 全员到达归约及向量化对齐契约。

#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <float.h>

#include <cmath>
#include <cstdint>

namespace nano_fused_quant {

constexpr int kWarpSize = 32;
constexpr int kMaxWarps = 32;

// 16 字节向量化访问对应的 16-bit 元素个数。producer-fused 的两个 kernel 与
// nano_quant::quant_per_token 用同一个宽度，但各自持有常量：那边的归约策略和这边不同，
// 共享一个符号只会让任一方调 tile 时意外牵动另一方。
constexpr int kVec = 8;

// 向量化路径要求行首地址而非仅张量基址对齐；行首是 base + row * stride，所以 stride
// 也必须是 kVec 的整数倍，调用方需要同时检查两者。
__host__ __device__ __forceinline__ bool is_aligned(const void *ptr, size_t bytes) {
    return (reinterpret_cast<uintptr_t>(ptr) % bytes) == 0;
}

// warp 内 shuffle 归约。掩码固定 0xffffffff：本文件的 kernel 都让整个 block 无分支地
// 走到归约点（尾部元素靠中性初值而非提前 return 处理），所以 warp 永远是满的。
template <typename Op>
__device__ __forceinline__ float warp_reduce(float value, Op op) {
#pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        value = op(value, __shfl_xor_sync(0xffffffffu, value, offset));
    }
    return value;
}

// block 归约：先 warp 内，再由 warp 0 归约各 warp 的结果，最后广播回全 block。
// `scratch` 由调用方提供，长度至少 kMaxWarps。两次 __syncthreads 之间复用同一块
// scratch 是安全的，但调用方若连续做两次归约必须保证中间没有其他人写 scratch。
template <typename Op>
__device__ __forceinline__ float block_reduce(float value, float identity, float *scratch, Op op) {
    const int lane = threadIdx.x % kWarpSize;
    const int warp = threadIdx.x / kWarpSize;
    const int num_warps = (blockDim.x + kWarpSize - 1) / kWarpSize;

    value = warp_reduce(value, op);
    if (lane == 0) {
        scratch[warp] = value;
    }
    __syncthreads();

    float result = (threadIdx.x < num_warps) ? scratch[threadIdx.x] : identity;
    if (warp == 0) {
        result = warp_reduce(result, op);
        if (lane == 0) {
            scratch[0] = result;
        }
    }
    __syncthreads();
    result = scratch[0];
    __syncthreads();  // 保证所有人读完再允许下一轮覆盖 scratch
    return result;
}

struct SumOp {
    __device__ __forceinline__ float operator()(float a, float b) const { return a + b; }
};

struct MaxOp {
    __device__ __forceinline__ float operator()(float a, float b) const { return fmaxf(a, b); }
};

// BF16 subnormal 行（absmax ~1e-38）的 scale 会小到让 FP32 倒数溢出成 inf：此后
// y*inf 把小值放大到满幅、0*inf 产生的 NaN 又被 clamp 折成下界。倒数不可用时退回
// 正确舍入的除法，与 operators/recurrent/gdn/cuda/gated_rmsnorm_quant.cu::quantize_e4m3 同口径。
__device__ __forceinline__ float quant_ratio(float y, float scale, float inv_scale) {
    return isfinite(inv_scale) ? y * inv_scale : __fdiv_rn(y, scale);
}

// 对称 per-token INT8 的公共量化尾段，三个 backend 必须完全一致：
//   scale = absmax == 0 ? 1.0 : absmax / 127
//   q     = clamp(rint(y * (1/scale)), -127, 127)
// 全零行取 scale=1.0 而不是某个 epsilon——FP16 下 1e-8 会下溢成 0，之后除法产生 inf。
// 乘以倒数（而不是做除法）是为了和 Triton 实现同口径，两者最后一位并不总是相等。
constexpr float kSymMax = 127.0f;

__device__ __forceinline__ float symmetric_scale(float absmax) {
    return absmax == 0.0f ? 1.0f : absmax / kSymMax;
}

__device__ __forceinline__ int8_t quantize_symmetric(float y, float scale, float inv_scale) {
    const float q = fminf(fmaxf(rintf(quant_ratio(y, scale, inv_scale)), -kSymMax), kSymMax);
    return static_cast<int8_t>(q);
}

// 对称 per-token FP8 E4M3 的公共量化尾段。口径与 Triton 的 producer_fp8.py 及
// PyTorch oracle 一致，非有限值的三条规则见 per_token_reduce.cuh 的同名 helper
// （那里记录了定这套规则所依据的标量探针实测）：
//   scale = absmax == 0 ? 1.0 : absmax / 448
//   +-Inf -> 饱和到 +-448；NaN -> 原样透传且不进 clamp；其余 -> clamp 后 cast。
//
// scale 的除法用 __fdiv_rn 强制正确舍入：nvcc 在 -O3 下会把常量除数换成倒数乘，
// 那条路径相对精确值的误差是正确舍入的约 6 倍（实测 3.99e-10 vs 6.65e-11）。
constexpr float kFp8Max = 448.0f;

__device__ __forceinline__ float fp8_scale(float absmax) {
    return absmax == 0.0f ? 1.0f : __fdiv_rn(absmax, kFp8Max);
}

__device__ __forceinline__ __nv_fp8_e4m3 quantize_fp8(float y, float scale, float inv_scale) {
    if (y != y) {
        return __nv_fp8_e4m3(y);  // NaN 透传：fminf/fmaxf 遇 NaN 会返回另一个操作数
    }
    if (y == INFINITY) {
        return __nv_fp8_e4m3(kFp8Max);
    }
    if (y == -INFINITY) {
        return __nv_fp8_e4m3(-kFp8Max);
    }
    return __nv_fp8_e4m3(fminf(fmaxf(quant_ratio(y, scale, inv_scale), -kFp8Max), kFp8Max));
}

// 把 payload 类型与量化尾段（scale / quantize）绑成一个类型标签，供
// producer_kernels.cuh 的 rmsnorm_quant_kernel / silu_mul_quant_kernel 按 QuantPolicy
// 模板参数分派——两条 backend 共用同一份线程映射与 shared memory 布局，互不作为
// 对方的 fallback，只有这两个尾段函数不同。
struct Int8Policy {
    using payload_t = int8_t;
    __device__ __forceinline__ static float scale(float absmax) { return symmetric_scale(absmax); }
    __device__ __forceinline__ static payload_t quantize(float y, float s, float inv_s) {
        return quantize_symmetric(y, s, inv_s);
    }
};

struct Fp8Policy {
    using payload_t = __nv_fp8_e4m3;
    __device__ __forceinline__ static float scale(float absmax) { return fp8_scale(absmax); }
    __device__ __forceinline__ static payload_t quantize(float y, float s, float inv_s) {
        return quantize_fp8(y, s, inv_s);
    }
};

}  // namespace nano_fused_quant
