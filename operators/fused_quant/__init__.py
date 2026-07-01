"""per-token INT8 activation quantization operator family。

本包保留两类显式版本，三个 backend 均平级对照且不做自动 dispatch：

* ``quant_per_token``：FP 激活已经物化时的独立 per-token A8 量化；
* ``rmsnorm_quantized`` / ``silu_and_mul_quantized``：producer 与 A8 融合，避免物化中间
  FP 激活。

所有入口返回 int8 payload 与 float32 per-token scale。producer-fused 路径在算 absmax
之前先把输出舍回模型 dtype；全零输出行固定为 ``q=0, scale=1.0``。

惰性导入子模块（PEP 562）保证 import 不触发 Triton 编译或 CUDA extension 构建。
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
