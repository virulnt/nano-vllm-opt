"""native CUDA KV store backend（原精度 scatter、FP8 融合量化与分页写入、量化 payload 物化）。

顶层只导出符号，不在 import 时编译 extension。
"""

from .kernel import (
    load_extension,
    store_fp8,
    store_fp16,
)

__all__ = [
    "load_extension",
    "store_fp8",
    "store_fp16",
]
