"""FP8 GEMM 的独立 PyTorch oracle。"""

from .baseline import reference_fp8_gemm

__all__ = ["reference_fp8_gemm"]
