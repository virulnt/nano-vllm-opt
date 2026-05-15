"""FP16/BF16 与 INT8 分页 KV cache 的 store/dequant operator family。

INT8 路径是在线 per-token-per-KV-head asymmetric uint8：payload 与 scale/zero
qparams 页按同一层、同一物理块索引绑定；分配、共享、复用、回收全程同生命周期
（不变式细节见 `.claude/rules/kv-cache.md`）。这些生命周期语义不属于本次迁移范围，
本 family 只负责 store/gather/dequant 的 kernel 实现位置，不改 block manager、
scheduler 或引用计数（迁移 spec §2.3、§4）。

三个 backend 的分工：

* ``pytorch``：`int8_kv_reference.py` 全部函数原样提升，是量化/scatter/gather/
  attention 组合的 correctness oracle。
* ``triton``：生产实现——``store_fp16``（原精度 scatter）、``store_int8``（融合量化
  + scatter，含 `PagedEviction` 依赖的 ``score_sum`` 旁挂统计）、``dequant_int8``
  （"乙档"评测对照，不进生产推理路径）。
* ``cuda``：只覆盖 ``store_int8``（含 ``score_sum``），是本 family 风险最高的
  kernel（见迁移 spec §7.3、§10）。``store_fp16``（纯 scatter）与
  ``dequant_int8``（"乙档"评测对照）优先级更低，暂不提供 CUDA backend，
  是否值得补留给 spec §11 第 5 项后续评估。

惰性导入子模块（PEP 562），理由同 `operators.gemm`：CPU-only 环境下
``import operators.kv_cache`` 不应触发 Triton 编译或 CUDA extension 构建。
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
