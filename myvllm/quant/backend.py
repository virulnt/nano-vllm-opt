"""将 ``ExecutionPlan`` 解析为统一 GEMM 调用约定的可调用后端。

方案语义只由 ``scheme.py`` 判断；显式选中的后端不可用或形状不受支持时必须报错，不得回退。
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import torch

from myvllm.quant.scheme import ExecutionPlan

logger = logging.getLogger("myvllm.quant.backend")

_FP8_GEMM_BACKENDS = ("scaled_mm", "triton_epilogue", "cutlass", "cuda")
_INT8_GEMM_BACKENDS = ("triton", "cuda", "cutlass")


def resolve_linear_backend(
    plan: ExecutionPlan,
    *,
    fp8_gemm_backend: str = "triton_epilogue",
    int8_gemm_backend: str = "triton",
) -> Callable[..., torch.Tensor]:
    """按执行方案解析 GEMM 后端；不可用的方案或组合显式报错，不做静默回退。

    ``int8_gemm_backend``/``fp8_gemm_backend`` 各自的实现共享同一数学契约，选择完全由
    调用方决定：extension 构建失败或形状不满足 kernel 约束时由各 backend 自己抛错，
    这里不代为兜底。
    """
    if plan is ExecutionPlan.W8A8_INT8:
        if int8_gemm_backend not in _INT8_GEMM_BACKENDS:
            raise ValueError(f"w8a8_int8_gemm_backend 必须是 {_INT8_GEMM_BACKENDS} 之一，实际 {int8_gemm_backend!r}")
        if int8_gemm_backend == "cuda":
            from operators.gemm.int8.cuda import int8_gemm

            return int8_gemm
        if int8_gemm_backend == "cutlass":
            from operators.gemm.int8.cutlass import int8_gemm

            return int8_gemm
        from operators.gemm.int8.triton import int8_gemm

        return int8_gemm
    if plan is ExecutionPlan.W8A8_FP8:
        if fp8_gemm_backend not in _FP8_GEMM_BACKENDS:
            raise ValueError(f"w8a8_fp8_gemm_backend 必须是 {_FP8_GEMM_BACKENDS} 之一，实际 {fp8_gemm_backend!r}")
        if fp8_gemm_backend == "scaled_mm":
            return _scaled_mm_backend()
        if fp8_gemm_backend == "triton_epilogue":
            return _triton_epilogue_backend()
        if fp8_gemm_backend == "cutlass":
            return _fp8_cutlass_backend()
        return _fp8_cuda_backend()
    raise AssertionError(f"未知执行方案：{plan!r}")  # ExecutionPlan 已穷举，理论不可达


def _scaled_mm_backend() -> Callable[..., torch.Tensor]:
    from operators.gemm.fp8.pytorch import fp8_gemm_scaled_mm

    return fp8_gemm_scaled_mm


def _triton_epilogue_backend() -> Callable[..., torch.Tensor]:
    from operators.gemm.fp8.triton import fp8_gemm_triton_epilogue

    return fp8_gemm_triton_epilogue


def _fp8_cutlass_backend() -> Callable[..., torch.Tensor]:
    from operators.gemm.fp8.cutlass import fp8_gemm

    return fp8_gemm


def _fp8_cuda_backend() -> Callable[..., torch.Tensor]:
    from operators.gemm.fp8.cuda import fp8_gemm

    return fp8_gemm
