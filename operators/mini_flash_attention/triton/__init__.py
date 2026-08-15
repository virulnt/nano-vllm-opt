"""Triton attention backend 的显式命名导出。
调用方选择 dense、paged 或 INT8 路径；错误的 dtype、shape 或路由必须报错而不自动切换 kernel。"""

from .decode import paged_decode_triton, triton_decode_attention
from .paged_decode_quantized import auto_quantized_decode_num_splits, paged_decode_quantized
from .prefill import (
    paged_prefill_quantized_triton,
    paged_prefill_triton,
    varlen_prefill_triton,
)

__all__ = [
    "triton_decode_attention",
    "paged_decode_triton",
    "paged_decode_quantized",
    "auto_quantized_decode_num_splits",
    "varlen_prefill_triton",
    "paged_prefill_triton",
    "paged_prefill_quantized_triton",
]
