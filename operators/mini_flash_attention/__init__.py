"""mini_flash_attention 的 PyTorch oracle、Triton 与 CUDA backend 命名空间。
Backend 由调用方显式选择；不支持的 dtype、shape 或量化路径在对应 wrapper 报错而不自动切换实现。"""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - 仅供类型检查器解析子模块
    from . import cuda, pytorch, triton

_SUBMODULES = frozenset(('pytorch', 'triton', 'cuda',))

__all__ = ['pytorch', 'triton', 'cuda']


def __getattr__(name: str) -> ModuleType:
    if name in _SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
