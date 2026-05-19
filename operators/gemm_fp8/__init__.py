"""W8A8 FP8 GEMM operator family（见 spec §6：两个后端保持同一逐 token × 逐通道语义）。

`operators/gemm/` 是 INT8 GEMM 的专属包（其 docstring 明确写"INT32 累加"），FP8 是
独立的存储格式与执行方案（spec §3："量化方案 ≠ 存储格式 ≠ 执行后端"），因此单开
本包而不是把 FP8 塞进 INT8 包里改契约。

共同契约（两个后端必须一致）：

* ``a: float8_e4m3fn[M, K]``、``b: float8_e4m3fn[N, K]``——``b`` 与 ``nn.Linear``
  权重同布局，算的是 ``a @ b.T``。**任何 backend 都不得要求调用方额外转置或重排**。
* ``a_scale``: per-row(M) float32；``b_scale``: per-row(N) float32（即 per 输出通道）。
* FP32 累加，epilogue 一次性乘两侧 scale 反量化——这不是近似，是 spec §6 推导的恒等式：
  ``Y[i,j] = (Σ_k qA[i,k]·qW[j,k]) · sA[i]·sW[j]``，缩放因子构成秩 1 外积，
  可以精确提到求和之外。
* 输出 dtype 由 ``out_dtype`` 指定。
* ``M = 0`` 合法，返回空张量。

两个后端**性能特征不同**（Commit 0B 实测，见 spec §8.2）：
``scaled_mm``（后端 A，``torch._scaled_mm`` 原生逐行/逐列缩放）在本卡的逐行/逐列
缩放路径明显慢于逐张量缩放，M>=512 时不如 ``triton_epilogue``（后端 B）与 INT8；
``triton_epilogue`` 是 prefill 区间的主路径。选路逻辑在 ``myvllm/quant/backend.py``，
不在这里——本包两个 backend 平级对照，不做自动 dispatch（同 ``operators/gemm/`` 的
既有分工原则）。

惰性导入子模块（PEP 562），理由同 ``operators.gemm``。
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - 仅供类型检查器解析子模块
    from . import pytorch, scaled_mm, triton

_SUBMODULES = frozenset({"pytorch", "triton", "scaled_mm"})

__all__ = ["pytorch", "triton", "scaled_mm"]


def __getattr__(name: str):
    if name in _SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
