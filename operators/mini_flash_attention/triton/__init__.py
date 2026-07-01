"""Triton attention backend。

顶层只做显式命名导出。这里**不**根据 dtype、shape 或异常自动选后端：调用方必须自己
决定走 dense / paged / INT8 哪条路径，选错时应当报错而不是被悄悄换成另一个 kernel。
"""

from .decode import paged_decode_triton, triton_decode_attention
from .flash_decode import (
    auto_num_splits,
    flash_decode_triton,
    paged_flash_decode_triton,
)
from .paged_decode_quantized import auto_quantized_decode_num_splits, paged_decode_quantized
from .prefill import (
    paged_prefill_quantized_triton,
    paged_prefill_triton,
    varlen_prefill_triton,
)

__all__ = [
    "triton_decode_attention",
    "paged_decode_triton",
    "flash_decode_triton",
    "paged_flash_decode_triton",
    "auto_num_splits",
    "paged_decode_quantized",
    "auto_quantized_decode_num_splits",
    "varlen_prefill_triton",
    "paged_prefill_triton",
    "paged_prefill_quantized_triton",
]
