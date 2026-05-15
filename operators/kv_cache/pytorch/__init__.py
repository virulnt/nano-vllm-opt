"""INT8 KV Cache 的独立 PyTorch oracle。"""

from .baseline import (
    dequantize_asymmetric_uint8,
    gather_paged_int8_reference,
    paged_attention_int8_reference,
    paged_prefill_attention_int8_reference,
    quantize_asymmetric_uint8,
    scatter_int8_reference,
)

__all__ = [
    "quantize_asymmetric_uint8",
    "dequantize_asymmetric_uint8",
    "scatter_int8_reference",
    "gather_paged_int8_reference",
    "paged_attention_int8_reference",
    "paged_prefill_attention_int8_reference",
]
