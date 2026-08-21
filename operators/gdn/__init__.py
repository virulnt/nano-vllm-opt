"""Qwen3.5 Gated DeltaNet 的 CUDA Gated RMSNorm + FP8 producer 与独立 oracle。"""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - 仅供类型检查器解析子模块
    from . import cuda, pytorch

_SUBMODULES = frozenset(("cuda", "pytorch"))

__all__ = ["cuda", "pytorch"]


def __getattr__(name: str) -> ModuleType:
    if name in _SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
