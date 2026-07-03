"""独立 per-token INT8/FP8 量化及避免物化中间 FP 激活的 producer-fused 算子；payload 配套 FP32 per-token scale，零行 scale 固定为 1.0。
"""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - 仅供类型检查器解析子模块
    from . import cuda, pytorch, triton

# 对称 INT8 的正半幅。独立量化与 producer-fused 版本都固定到 [-127, 127]。
SYM_MAX = 127.0

_SUBMODULES = frozenset(('pytorch', 'triton', 'cuda',))

__all__ = ['pytorch', 'triton', 'cuda', "SYM_MAX"]


def __getattr__(name: str) -> ModuleType:
    if name in _SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
