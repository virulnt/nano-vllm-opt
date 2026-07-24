"""兼容导入路径：FP8 producer-fused 量化已与 INT8 合并到 ``kernel.py``（``QUANT_FP8`` constexpr）。"""

from .kernel import _FP8_MAX, rmsnorm_quantized_fp8, silu_and_mul_quantized_fp8

__all__ = ["_FP8_MAX", "rmsnorm_quantized_fp8", "silu_and_mul_quantized_fp8"]
