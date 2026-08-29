"""producer-fused quantization 的独立 PyTorch oracle。"""

from .baseline import (
    quantize_per_token_ref,
    rmsnorm_quantized_ref,
    silu_and_mul_quantized_ref,
)
from .per_token import quant_per_token_reference
from .per_token_fp8 import fp8_quant_per_token_reference
from .producer_fp8 import (
    quantize_per_token_fp8_ref,
    rmsnorm_quantized_fp8_ref,
    silu_and_mul_quantized_fp8_ref,
)

__all__ = [
    "rmsnorm_quantized_ref",
    "silu_and_mul_quantized_ref",
    "quantize_per_token_ref",
    "quant_per_token_reference",
    "fp8_quant_per_token_reference",
    "quantize_per_token_fp8_ref",
    "rmsnorm_quantized_fp8_ref",
    "silu_and_mul_quantized_fp8_ref",
]
