"""INT8/FP8 KV Cache 的独立 PyTorch oracle。"""

from .baseline import (
    dequantize_symmetric_fp8,
    dequantize_symmetric_int8,
    gather_paged_int8_reference,
    paged_attention_int8_reference,
    paged_prefill_attention_int8_reference,
    quantize_symmetric_fp8,
    quantize_symmetric_int8,
    scatter_fp8_reference,
    scatter_int8_reference,
)

__all__ = [
    "quantize_symmetric_int8",
    "dequantize_symmetric_int8",
    "scatter_int8_reference",
    "quantize_symmetric_fp8",
    "dequantize_symmetric_fp8",
    "scatter_fp8_reference",
    "gather_paged_int8_reference",
    "paged_attention_int8_reference",
    "paged_prefill_attention_int8_reference",
]
