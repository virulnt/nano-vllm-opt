"""Gated DeltaNet 算子的独立 PyTorch correctness oracle。"""

from .baseline import gated_rmsnorm_quantized_fp8_ref

__all__ = ["gated_rmsnorm_quantized_fp8_ref"]
