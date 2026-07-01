"""W8A8 INT8 GEMM operator family。

W8A8 线性层的矩阵乘核心：``int8 @ int8 -> int32``，反量化融进 epilogue。

共同契约（四个 backend 必须一致，来自 spec §2.2）：

* ``a: int8[M, K]``、``b: int8[N, K]``——``b`` 与 ``nn.Linear`` 权重同布局，
  算的是 ``a @ b.T``。**任何 backend 都不得要求调用方额外转置或重排**。
* ``a_scale``: per-row(M) float32；``b_scale``: per-row(N) float32。
* INT32 累加，epilogue 一次性乘两侧 scale 反量化，int32 中间结果不落 HBM。
* 输出 dtype 由 ``out_dtype`` 指定（引擎为 bf16，测试多用 fp16）。
* ``M = 0`` 合法，返回空张量；``K`` / ``N`` 不整除 tile 时由各 backend 自行 mask。

``b: [N, K]`` 沿 K 连续，对 tensor core 恰好是天然的 TN layout（A/B 都沿归约维
连续），这是 ``cuda/`` 与 ``cutlass/`` 都不需要预重排权重的原因。

惰性导入子模块（PEP 562），理由同 `operators.mini_flash_attention`：CPU-only 环境下
``import operators.gemm`` 不应触发 Triton 编译或 CUDA/CUTLASS extension 构建。
"""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - 仅供类型检查器解析子模块
    from . import cuda, cute, cutlass, pytorch, triton

_SUBMODULES = frozenset(('pytorch', 'triton', 'cuda', 'cutlass', 'cute',))

__all__ = ['pytorch', 'triton', 'cuda', 'cutlass', 'cute']


def __getattr__(name: str) -> ModuleType:
    if name in _SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
