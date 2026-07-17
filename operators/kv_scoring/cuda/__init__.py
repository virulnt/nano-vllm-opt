"""驱逐分数页的 native CUDA backend。

顶层只导出符号，不在 import 时编译 extension。
"""

from .kernel import (
    fused_qk_norm_rope_quant_store_with_score,
    load_extension,
    store_fp8_with_score,
    store_fp16_score,
    store_int8_with_score,
)

__all__ = [
    "fused_qk_norm_rope_quant_store_with_score",
    "load_extension",
    "store_fp16_score",
    "store_fp8_with_score",
    "store_int8_with_score",
]
