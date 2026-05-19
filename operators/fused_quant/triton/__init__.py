"""Triton producer-fused quantization backend。"""

from .kernel import rmsnorm, rmsnorm_quantized, silu_and_mul, silu_and_mul_quantized
from .per_token import quant_per_token
from .per_token_fp8 import fp8_quant_per_token
from .producer_fp8 import rmsnorm_quantized_fp8, silu_and_mul_quantized_fp8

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
