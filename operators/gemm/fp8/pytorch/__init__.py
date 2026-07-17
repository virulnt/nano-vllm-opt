"""FP8 GEMM 的 PyTorch 槽：数值 oracle 与 ``torch._scaled_mm`` 后端。

本目录同时提供 float64 数值参考和 ``torch._scaled_mm``（底层 cuBLASLt）实现；
后者由 ``Config.w8a8_fp8_gemm_backend`` 显式选路。
"""

from .baseline import fp8_gemm_scaled_mm, reference_fp8_gemm

__all__ = ["reference_fp8_gemm", "fp8_gemm_scaled_mm"]
