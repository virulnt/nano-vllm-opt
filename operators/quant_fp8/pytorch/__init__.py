"""FP8 GEMM 的 PyTorch 槽：数值 oracle 与 ``torch._scaled_mm`` 后端。

一个目录里同时有两种角色的入口，这是五槽分类法的直接后果：槽位按**实现手段**划分，
``torch._scaled_mm``（底层 cuBLASLt）的调用面就是 PyTorch 算子，不单开槽位。角色区分
落在 `operators/_registry.py` 的 ``Entry.role``，不靠目录名——``reference_fp8_gemm``
是 ``oracle``，``fp8_gemm_scaled_mm`` 是 ``production``（由
``Config.w8a8_fp8_gemm_backend`` 选路可达）。
"""

from .baseline import reference_fp8_gemm
from .scaled_mm import fp8_gemm_scaled_mm

__all__ = ["reference_fp8_gemm", "fp8_gemm_scaled_mm"]
