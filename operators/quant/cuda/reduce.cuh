#pragma once

// producer-fused INT8/FP8 量化共用的对齐 helper，并 re-export 公共归约与数值 policy。
// 仅供本目录融合 kernel 复用；调用方须满足 block 全员到达归约及向量化对齐契约。

#include "../../common/cuda/activation_quant_policy.cuh"
#include "../../common/cuda/block_reduce.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace nano_fused_quant {

// 归约 helper 与 KV store、standalone quant 共用；scratch 长度按 kMaxWarps 静态预算。
using nano_reduce::block_reduce;
using nano_reduce::kMaxWarps;
using nano_reduce::kWarpSize;
using nano_reduce::MaxOp;
using nano_reduce::SumOp;
using nano_reduce::warp_reduce;

// 16 字节向量化访问对应的 16-bit 元素个数。producer-fused 的两个 kernel 与
// nano_quant::quant_per_token 用同一个宽度，但各自持有常量：两边的线程配置与缓存策略不同，
// 共享一个符号只会让任一方调 tile 时意外牵动另一方。
constexpr int kVec = 8;

// 向量化路径要求行首地址而非仅张量基址对齐；行首是 base + row * stride，所以 stride
// 也必须是 kVec 的整数倍，调用方需要同时检查两者。
__host__ __device__ __forceinline__ bool is_aligned(const void *ptr, size_t bytes) {
    return (reinterpret_cast<uintptr_t>(ptr) % bytes) == 0;
}

// Activation 数值 policy 在公共 header 维护；producer 仅复用其 API，线程映射与 shared-memory
// 布局仍由本目录 kernel 持有。
using nano_activation_quant::Fp8Policy;
using nano_activation_quant::fp8_scale;
using nano_activation_quant::Int8Policy;
using nano_activation_quant::quantize_fp8;
using nano_activation_quant::quantize_symmetric;
using nano_activation_quant::symmetric_scale;

}  // namespace nano_fused_quant
