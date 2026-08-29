"""native CUDA INT8 GEMM backend（手写 dp4a blocktiling，不依赖 CUTLASS，不含
tensor core mma；tensor core 路线见 `operators.gemm.int8.cutlass`）。

顶层只导出符号，不在 import 时编译 extension。
"""

from .kernel import int8_gemm, load_extension

__all__ = ["int8_gemm", "load_extension"]
