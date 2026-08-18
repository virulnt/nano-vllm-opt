"""驱逐分数页的 native CUDA backend。

顶层只导出符号，不在 import 时编译 extension。
"""

from .kernel import (
    load_extension,
    store_fp8_with_score,
    store_fp16_score,
)

__all__ = [
    "load_extension",
    "store_fp8_with_score",
    "store_fp16_score",
]
