"""Gated DeltaNet 算子的独立 PyTorch correctness oracle。"""

from .baseline import gated_rmsnorm_quantized_fp8_ref, gated_rmsnorm_quantized_ref, gdn_decode_core_ref

__all__ = ["gated_rmsnorm_quantized_fp8_ref", "gated_rmsnorm_quantized_ref", "gdn_decode_core_ref"]
