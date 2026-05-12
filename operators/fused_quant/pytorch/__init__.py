"""producer-fused quantization 的独立 PyTorch oracle。"""

from .baseline import (
    quantize_per_token_ref,
    rmsnorm_quantized_ref,
    silu_and_mul_quantized_ref,
)

__all__ = [
    "rmsnorm_quantized_ref",
    "silu_and_mul_quantized_ref",
    "quantize_per_token_ref",
]
