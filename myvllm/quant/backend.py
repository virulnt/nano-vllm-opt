"""将 ``ExecutionPlan`` 解析为统一 GEMM 调用约定的可调用后端。

方案语义只由 ``scheme.py`` 判断；显式选中的后端不可用或形状不受支持时必须报错，不得回退。
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import torch

from myvllm.quant.scheme import ExecutionPlan

logger = logging.getLogger("myvllm.quant.backend")

_FP8_GEMM_BACKENDS = ("cute", "cuda")


def resolve_linear_backend(
    plan: ExecutionPlan,
    *,
    fp8_gemm_backend: str = "cute",
) -> Callable[..., torch.Tensor]:
    """按执行方案解析 GEMM 后端；不可用的方案或组合显式报错，不做静默回退。

    ``fp8_gemm_backend`` 的实现共享同一数学契约，选择完全由
    调用方决定：extension 构建失败或形状不满足 kernel 约束时由各 backend 自己抛错，
    这里不代为兜底。
    """
    if plan is ExecutionPlan.W8A8_FP8:
        if fp8_gemm_backend == "cutlass":
            raise ValueError("w8a8_fp8_gemm_backend='cutlass' 已删除（CUTLASS 2.x extension），FP8 GEMM 默认走 'cute'")
        if fp8_gemm_backend not in _FP8_GEMM_BACKENDS:
            raise ValueError(f"w8a8_fp8_gemm_backend 必须是 {_FP8_GEMM_BACKENDS} 之一，实际 {fp8_gemm_backend!r}")
        if fp8_gemm_backend == "cute":
            return _fp8_cute_backend()
        return _fp8_cuda_backend()
    raise AssertionError(f"未知执行方案：{plan!r}")  # ExecutionPlan 已穷举，理论不可达


def _fp8_cute_backend() -> Callable[..., torch.Tensor]:
    # CuTe DSL GEMM 首次遇到某个 (tile, dtype, 整除, 切 K) 组合时 JIT 编译；引擎在 graph capture 前由
    # runtime_backends 按模型投影形状预热全部组合。
    from operators.gemm.fp8.cute import fp8_gemm

    return fp8_gemm


def _fp8_cuda_backend() -> Callable[..., torch.Tensor]:
    from operators.gemm.fp8.cuda import fp8_gemm

    return fp8_gemm
