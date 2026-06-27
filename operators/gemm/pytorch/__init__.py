"""INT8 GEMM 的独立 PyTorch oracle。"""

from .baseline import reference_int8_gemm

__all__ = ["reference_int8_gemm"]
