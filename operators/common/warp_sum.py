"""Warp 内 FP32 求和。"""

import cutlass
from cutlass import Float32, cute


@cute.jit
def warp_sum(value):
    for step in cutlass.range_constexpr(5):
        value += cute.arch.shuffle_sync_bfly(value, 16 >> step)
    return value


@cute.jit
def warp_sum_k(value: Float32, v_lanes: cutlass.Constexpr):
    # 低位 lane 属于不同 V 列；仅沿高位 K 分组求和。
    for j in cutlass.range_constexpr((32 // v_lanes).bit_length() - 1):
        value += cute.arch.shuffle_sync_bfly(value, 16 >> j)
    return value
