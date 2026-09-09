"""各算子族共用的 Triton device helper；只放与具体 kernel 布局无关的数值原语。"""

import triton
import triton.language as tl

__all__ = ["div_rn_f32"]


@triton.jit
def div_rn_f32(numerator, denominator):
    # Triton 的普通除法允许近似倒数，恰好落在 n+0.5 时会改变量化结果；与 CUDA __fdiv_rn 同口径。
    return tl.inline_asm_elementwise(
        asm="div.rn.f32 $0, $1, $2;",
        constraints="=f,f,f",
        args=[numerator, denominator],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
