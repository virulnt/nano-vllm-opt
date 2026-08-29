"""native CUTLASS INT8 GEMM backend（EVT epilogue + tensor core IMMA）。

顶层只导出符号，不在 import 时编译 extension。
"""

from .kernel import int8_gemm, load_extension, select_tile

__all__ = ["int8_gemm", "load_extension", "select_tile"]
