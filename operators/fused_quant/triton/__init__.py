"""Triton producer-fused quantization backend。"""

from .kernel import rmsnorm_quantized, silu_and_mul_quantized

__all__ = ["rmsnorm_quantized", "silu_and_mul_quantized"]
