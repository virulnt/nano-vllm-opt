"""Triton producer-fused quantization backend。"""

from .kernel import (
    rmsnorm,
    rmsnorm_quantized,
    rmsnorm_quantized_fp8,
    silu_and_mul,
    silu_and_mul_quantized,
    silu_and_mul_quantized_fp8,
)
from .per_token import fp8_quant_per_token, quant_per_token

__all__ = [
    "quant_per_token",
    "fp8_quant_per_token",
    "rmsnorm",
    "rmsnorm_quantized",
    "rmsnorm_quantized_fp8",
    "silu_and_mul",
    "silu_and_mul_quantized",
    "silu_and_mul_quantized_fp8",
]
