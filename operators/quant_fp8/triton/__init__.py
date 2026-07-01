"""后端 B：原生 FP8 张量核矩阵乘 + 融合反量化尾声（见 spec §6）。"""

from .kernel import fp8_gemm_triton_epilogue, m_bucket

__all__ = ["fp8_gemm_triton_epilogue", "m_bucket"]
