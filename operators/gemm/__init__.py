"""W8A8 INT8 GEMM：接受 ``a: int8[M, K]`` 与保持 ``nn.Linear`` 布局的 ``b: int8[N, K]``，以 INT32 计算 ``a @ b.T`` 后在 epilogue 乘 FP32 per-row scale。

各 backend 不要求权重重排，支持空 M 并自行 mask tile 尾部；惰性导入不会编译或构建 extension。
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
