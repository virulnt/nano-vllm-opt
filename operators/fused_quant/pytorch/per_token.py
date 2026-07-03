"""Per-token 对称 INT8 量化的独立 PyTorch 公式 oracle，不复用 Triton/CUDA helper 或常量。

在 FP32 中计算 absmax 与 scale=absmax/127，零行 scale 为 1.0，并按 round-half-to-even 量化到 [-127, 127]。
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
