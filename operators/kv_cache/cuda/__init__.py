"""native CUDA KV store backend（原精度 scatter、INT8 融合量化与分页写入）。

顶层只导出符号，不在 import 时编译 extension。
"""

from .kernel import (
    fused_qk_norm_rope_quant_store,
    load_extension,
    materialize_quantized,
    store_fp8,
    store_fp16,
    store_int8,
)

__all__ = [
    "fused_qk_norm_rope_quant_store",
    "materialize_quantized",
    "store_fp16",
    "store_fp8",
    "store_int8",
    "load_extension",
]
