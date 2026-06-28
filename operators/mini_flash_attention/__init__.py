"""mini_flash_attention operator family：同一语义的三个独立实现。

三个 backend 是**平级实现**，不是主实现加降级链。`attention_backend="cuda"` 显式
选择原生 FP16/BF16 路径或量化 decode；其中 FP8 decode 是 correctness-first 单核/split-K，
不暗示性能结论。本模块只暴露 backend 命名空间，不提供"自动选最快后端"的入口：调用方
显式选择，选错时在对应 wrapper 处报错。生产引擎默认接 `triton`，`attention_backend="cuda"`
时改走 `cuda`（见 `myvllm/engine/kv_backend.py`）。

能力矩阵（第一阶段）：

===========================  ========  =========================  ===================
能力                         pytorch   triton                     cuda
===========================  ========  =========================  ===================
dense prefill                oracle    经 varlen                  支持
varlen causal prefill        oracle    支持                       支持
paged FP16/BF16 prefill      oracle    支持                       支持（page 16/32/64/256）
dense decode                 oracle    单核                       支持
paged FP16/BF16 decode       oracle    单核                       支持
paged INT8/FP8 KV            oracle    支持                       INT8/FP8 prefill + decode（decode 含 split-K）
MHA / GQA                    支持      支持                       支持
自定义 softmax scale         支持      支持                       支持
head_dim                     任意      2 的幂                     仅 64 / 128
===========================  ========  =========================  ===================

CUDA backend 的量化能力：INT8 走 `paged_decode_quantized_cuda_auto`，FP8 走
`paged_decode_quantized_fp8_cuda_auto`；两档都有 split-K + 同一 LSE merge 数学，但 FP8
实现仍是 correctness-first，未作性能结论。两档量化分页 prefill 也是 correctness-first
CUDA 实现，未作性能结论。传入 uint8 等 dtype 不匹配的 payload 会在 dtype 检查处显式
报错，不会静默退回 Triton。

按 PEP 562 惰性导入子模块：只用 PyTorch oracle 的调用方不必付 Triton 的 import 代价，
CUDA extension 更是要到第一次调用 kernel 时才编译。
"""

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
