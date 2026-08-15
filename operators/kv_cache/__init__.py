"""分页 FP16/BF16、INT8 与 FP8 KV 的 store、gather 和 dequant operator family。
8-bit payload（``torch.int8`` 或 ``torch.float8_e4m3fn``）与无零点的 per-token-per-KV-head FP32 scale 页使用相同 slot/head 索引和生命周期，backend 由调用方显式选择且不回退。"""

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
