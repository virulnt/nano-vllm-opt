"""native CUDA INT8 GEMM backend（手写 PTX 阶梯：标量 + dp4a，不依赖 CUTLASS，不含
tensor core mma；tensor core 路线见 `operators.gemm.cutlass`）。

顶层只导出符号，不在 import 时编译 extension。
"""

from .kernel import KERNEL_LADDER, default_version, int8_gemm, load_extension

__all__ = ["int8_gemm", "load_extension", "default_version", "KERNEL_LADDER"]
