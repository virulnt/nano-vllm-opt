"""后端 A：``torch._scaled_mm`` 原生逐行/逐列缩放（见 spec §6）。"""

from .kernel import fp8_gemm_scaled_mm

__all__ = ["fp8_gemm_scaled_mm"]
