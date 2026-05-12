"""producer-fused quantization operator family。

把 RMSNorm(+residual) 与 SiLU-and-Mul 的输出直接产成 per-token INT8，中间不物化 FP
激活。三个 backend 平级对照，本模块不做自动 dispatch。

共同契约（三个 backend 必须一致）：

* 输入 FP16/BF16 CUDA tensor，最后一维连续；前导维展平成 M。
* ``rmsnorm_quantized(x, weight, eps, residual=None)`` 返回 ``(q, scale)``，
  给了 ``residual`` 时返回 ``(q, scale, residual_out)``。
* ``silu_and_mul_quantized(x)`` 要求末维为 ``2K``，返回 ``q[..., K]`` 与 ``scale[...]``。
* ``q`` 是 int8，``scale`` 是 float32，per-token 对称量化。
* 计算走 FP32 opmath，但在算 absmax 之前先把 producer 输出舍回模型 dtype——这一次
  舍入是生产路径的一部分，不能省。
* 全零输出行取 ``q=0, scale=1.0``；用 1e-8 之类的小值会在 FP16 下溢。

惰性导入子模块（PEP 562），理由同 `operators.attention`。
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - 仅供类型检查器解析子模块
    from . import cuda, pytorch, triton

_SUBMODULES = frozenset({"pytorch", "triton", "cuda"})

__all__ = ["pytorch", "triton", "cuda"]


def __getattr__(name: str):
    if name in _SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
