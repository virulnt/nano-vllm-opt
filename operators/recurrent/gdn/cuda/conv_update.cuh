#pragma once

// GDN 单 channel 的 W=4 depthwise conv + SiLU；packed conv 与融合 conv 的 decode core 共用。

#include <cuda_bf16.h>

namespace nano_gdn {
namespace conv_update {

constexpr int kConvWidth = 4;

/// 8 字节对齐的 4 个 BF16，用于把一个 channel 的整条 history 一次读入寄存器再整条写回。
/// conv state 的 (slot, channel) 行在 [capacity, C, 4] 里正好是 8 字节，且首地址按 torch 的
/// 分配粒度对齐，因此该向量化不需要改动 pool layout。
struct alignas(8) BF16x4 {
    __nv_bfloat16 v[kConvWidth];
};

static_assert(sizeof(BF16x4) == 8, "BF16x4 必须正好覆盖一个 channel 的 W=4 history");

/// \brief 一个 channel 的 conv/移位/SiLU：返回 SiLU(BF16(conv)) 的 BF16 值，next 为移位后的 history。
__device__ __forceinline__ __nv_bfloat16 conv_step(const BF16x4 &history, const BF16x4 &taps, __nv_bfloat16 current,
                                                   BF16x4 &next) {
    // valid depthwise 卷积只覆盖 [s1, s2, s3, x]——s0 属于上一个 token 的窗口。
    float accumulator = __bfloat162float(history.v[1]) * __bfloat162float(taps.v[0]);
    accumulator = fmaf(__bfloat162float(history.v[2]), __bfloat162float(taps.v[1]), accumulator);
    accumulator = fmaf(__bfloat162float(history.v[3]), __bfloat162float(taps.v[2]), accumulator);
    accumulator = fmaf(__bfloat162float(current), __bfloat162float(taps.v[3]), accumulator);
    next.v[0] = history.v[1];
    next.v[1] = history.v[2];
    next.v[2] = history.v[3];
    next.v[3] = current;
    // conv 先舍回 BF16，再按 PyTorch opmath 计算 x * (1 / (1 + exp(-x)))。
    // 不能把未舍入的 FP32 conv 直接送进 SiLU。
    const float convolved = __bfloat162float(__float2bfloat16(accumulator));
    return __float2bfloat16(convolved * (1.0f / (1.0f + expf(-convolved))));
}

/// \brief 读 state_row、做一步 conv 并把移位后的 history 写回同一行；调用方保证同一线程独占该行。
__device__ __forceinline__ __nv_bfloat16 conv_update_channel(BF16x4 *state_row, const BF16x4 &taps,
                                                             __nv_bfloat16 current) {
    // history 与 taps 一次性进寄存器；后续只在寄存器上算，state 只读写一次。
    const BF16x4 history = *state_row;
    BF16x4 next;
    const __nv_bfloat16 output = conv_step(history, taps, current, next);
    *state_row = next;  // 读已完成，同一线程独占该行，无需同步
    return output;
}

}  // namespace conv_update
}  // namespace nano_gdn
