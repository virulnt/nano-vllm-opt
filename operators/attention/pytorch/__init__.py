"""attention 的独立 PyTorch oracle（correctness 判据，不用于生产路径）。"""

from .baseline import (
    decode_attention_ref,
    dense_attention_ref,
    dequantize_symmetric_kv,
    gather_paged_kv,
    paged_attention_ref,
    paged_decode_attention_ref,
    varlen_attention_ref,
)
from .paged_quantized import (
    paged_attention_int8_reference,
    paged_prefill_attention_int8_reference,
)

__all__ = [
    "dense_attention_ref",
    "decode_attention_ref",
    "varlen_attention_ref",
    "gather_paged_kv",
    "paged_attention_ref",
    "paged_decode_attention_ref",
    "dequantize_symmetric_kv",
    "paged_attention_int8_reference",
    "paged_prefill_attention_int8_reference",
]
