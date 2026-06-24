"""native CUDA producer-fused quantization backend。

顶层只导出符号，不在 import 时编译 extension。
"""

from .kernel import load_extension, rmsnorm_quantized, silu_and_mul_quantized

__all__ = ["rmsnorm_quantized", "silu_and_mul_quantized", "load_extension"]
