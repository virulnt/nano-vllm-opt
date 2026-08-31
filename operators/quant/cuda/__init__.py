"""native CUDA producer-fused quantization backend。

顶层只导出符号，不在 import 时编译 extension。
"""

from .kernel import (
    attention_gate_quantized,
    attention_gate_quantized_fp8,
    fp8_quant_per_token,
    load_extension,
    quant_per_token,
    rmsnorm_quantized,
    rmsnorm_quantized_fp8,
    silu_and_mul_quantized,
    silu_and_mul_quantized_fp8,
)

__all__ = [
    "attention_gate_quantized",
    "attention_gate_quantized_fp8",
    "fp8_quant_per_token",
    "load_extension",
    "quant_per_token",
    "rmsnorm_quantized",
    "rmsnorm_quantized_fp8",
    "silu_and_mul_quantized",
    "silu_and_mul_quantized_fp8",
]
