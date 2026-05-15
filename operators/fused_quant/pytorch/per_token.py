"""per-token 对称 INT8 量化的独立 PyTorch oracle。

期望值由公式**直接**算出，不调用 triton/cuda backend 的任何 helper，也不复用它们的
常量定义——oracle 与被测实现共享同一份舍入代码时，scale 或 round 模式写错两边会一起
错（`.claude/rules/kernels.md` 的 oracle 独立性）。

与 backend 的两处有意差异，构成 1 LSB 的对拍门限：

* 这里用 ``x / scale``，backend 用 ``x * (1/scale)``。倒数再乘会在最后一位上偶尔与
  精确除法不同，但除法在 SM 上贵得多，热路径不该为对齐 oracle 付这个代价。
* ``.round()`` 与 backend 的 ``rint`` 同为 round-half-to-even，这一项不产生差异。

先 ``.float()`` 再算 absmax/scale 不是可省的步骤：在 FP16 上直接算，小激活的
``absmax / 127`` 会下溢成 0，oracle 自己先坏掉，拿它对照 backend 只会得出错误结论。
"""

from __future__ import annotations

import torch

__all__ = ["quant_per_token_reference"]

_SYM_MAX = 127.0


def quant_per_token_reference(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """按最后一维做 per-token 动态对称 INT8 量化。

    Args:
        x: ``[..., K]`` FP16/BF16 tensor。与 backend 不同，oracle 不要求
            最后一维连续，也不要求在 CUDA 上——它同时被 CPU 用例使用。

    Returns:
        ``(q, scale)``：``q`` int8 且与 ``x`` 同形；``scale`` float32，
        形状为 ``x.shape[:-1]``。全零行取 ``scale = 1.0``。
    """
    x_f32 = x.float()
    absmax = x_f32.abs().amax(dim=-1)
    # 全零行取 scale=1.0（而非某个 epsilon），让整行退化成无害的恒等映射。
    scale = torch.where(absmax == 0, torch.ones_like(absmax), absmax / _SYM_MAX)
    x_q = (x_f32 / scale[..., None]).round().clamp(-_SYM_MAX, _SYM_MAX).to(torch.int8)
    return x_q, scale
