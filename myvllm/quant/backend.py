"""按 scheme.py 的执行方案惰性解析 GEMM 后端；显式选择不可用时直接报错，不回退。"""

from __future__ import annotations

from collections.abc import Callable

import torch

from myvllm.quant.scheme import ExecutionPlan

_FP8_GEMM_BACKENDS = ("cute", "cuda")


def resolve_linear_backend(
    plan: ExecutionPlan,
    *,
    fp8_gemm_backend: str = "cute",
) -> Callable[..., torch.Tensor]:
    """返回统一 GEMM 调用契约的后端；扩展构建与 shape 校验由选中的实现负责。"""
    if plan is ExecutionPlan.W8A8_FP8:
        if fp8_gemm_backend == "cutlass":
            raise ValueError("w8a8_fp8_gemm_backend='cutlass' 已删除（CUTLASS 2.x extension），FP8 GEMM 默认走 'cute'")
        if fp8_gemm_backend not in _FP8_GEMM_BACKENDS:
            raise ValueError(f"w8a8_fp8_gemm_backend 必须是 {_FP8_GEMM_BACKENDS} 之一，实际 {fp8_gemm_backend!r}")
        if fp8_gemm_backend == "cute":
            # CuTe 各形状组合由 runtime_backends 在 graph capture 前预热。
            from operators.gemm.fp8.cute import fp8_gemm
        else:
            from operators.gemm.fp8.cuda import fp8_gemm
        return fp8_gemm
    raise AssertionError(f"未知执行方案：{plan!r}")
