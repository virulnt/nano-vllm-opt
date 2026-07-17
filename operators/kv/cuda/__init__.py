"""native CUDA KV store backend（原精度 scatter、INT8/FP8 融合量化与分页写入、量化 payload 物化）。

顶层只导出符号，不在 import 时编译 extension。
"""

from .kernel import (
    load_extension,
    materialize_quantized,
    store_fp8,
    store_fp16,
    store_int8,
)

__all__ = [
    "materialize_quantized",
    "store_fp16",
    "store_fp8",
    "store_int8",
    "load_extension",
]
