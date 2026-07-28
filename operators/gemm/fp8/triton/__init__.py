"""Triton FP8 E4M3 GEMM backend：tensor core 矩阵乘 + 融合反量化 epilogue。"""

from .kernel import fp8_gemm_triton_epilogue, m_bucket

__all__ = ["fp8_gemm_triton_epilogue", "m_bucket"]
