"""native CUDA W4A16 GEMM backend（shared-memory 反量化 + FMA 累加，不依赖 CUTLASS）。

顶层只导出符号，不在 import 时编译 extension。
"""

from .kernel import load_extension, w4a16_gemm

__all__ = ["w4a16_gemm", "load_extension"]
