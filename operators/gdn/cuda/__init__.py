"""Qwen3.5 Gated DeltaNet 的手写 CUDA backend。"""

from .kernel import gated_rmsnorm_quantized_fp8, load_extension

__all__ = ["gated_rmsnorm_quantized_fp8", "load_extension"]
