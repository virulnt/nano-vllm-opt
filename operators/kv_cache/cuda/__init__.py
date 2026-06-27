"""native CUDA INT8 KV store backend（融合量化 + 分页 scatter + 可选 score_sum）。

顶层只导出符号，不在 import 时编译 extension。
"""

from .kernel import load_extension, store_int8

__all__ = ["store_int8", "load_extension"]
