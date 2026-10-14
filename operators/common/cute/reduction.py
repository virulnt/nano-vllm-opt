"""共享 warp 归约；分数相同时保留最小的逻辑列号。"""

import cutlass
from cutlass import cute

INVALID_INDEX = 0x7FFFFFFF


@cute.jit
def argmax_take_other(value, index, other, other_index):
    # 与 torch.argmax 一致：NaN 在普通值之前；多个 NaN 或相等值取第一个。
    value_nan = value != value  # noqa: PLR0124
    other_nan = other != other  # noqa: PLR0124
    return (
        (other_nan & ~value_nan)
        | (other > value)
        | (((value_nan & other_nan) | (other == value)) & (other_index < index))
    )


@cute.jit
def warp_argmax(value, index):
    for step in cutlass.range_constexpr(5):
        other = cute.arch.shuffle_sync_bfly(value, 16 >> step)
        other_index = cute.arch.shuffle_sync_bfly(index, 16 >> step)
        if argmax_take_other(value, index, other, other_index):
            value, index = other, other_index
    return value, index


@cute.jit
def warp_sum(value):
    for step in cutlass.range_constexpr(5):
        value += cute.arch.shuffle_sync_bfly(value, 16 >> step)
    return value
