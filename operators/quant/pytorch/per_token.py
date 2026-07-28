"""Per-token 对称 INT8 量化的独立 PyTorch 公式 oracle，不复用 Triton/CUDA helper 或常量。

在 FP32 中计算忽略 NaN 的 absmax 与 scale=absmax/127，零行 scale 为 1.0；量化乘 scale 的倒数，
倒数溢出（BF16 subnormal 行）时改用除法，round-half-to-even 后限制到 [-127, 127]。NaN（含
Inf 行里 ``Inf * 0`` 产生的 NaN）落到下界 -127，与 CUDA ``fmaxf`` 钳位、Triton ``tl.clamp``
的口径一致。
"""

from __future__ import annotations

import torch

__all__ = ["quant_per_token_reference"]

_SYM_MAX = 127.0


def quant_per_token_reference(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """按最后一维做 per-token 动态对称 INT8 量化。

    Args:
        x: ``[..., K]`` FP16/BF16 tensor。与 backend 不同，oracle 不要求
            最后一维连续，也不要求在 CUDA 上——它同时被 CPU 用例使用。producer-fused
            路径须先把 producer 输出舍回模型 dtype 再传入。

    Returns:
        ``(q, scale)``：``q`` int8 且与 ``x`` 同形；``scale`` float32，
        形状为 ``x.shape[:-1]``。全零行取 ``scale = 1.0``。
    """
    x_f32 = x.float()
    absmax = torch.where(torch.isnan(x_f32), torch.zeros_like(x_f32), x_f32.abs()).amax(dim=-1)
    # 全零行取 scale=1.0（而非某个 epsilon），让整行退化成无害的恒等映射。
    scale = torch.where(absmax == 0, torch.ones_like(absmax), absmax / _SYM_MAX)
    inv_scale = (1.0 / scale).unsqueeze(-1)
    ratio = torch.where(inv_scale.isfinite(), x_f32 * inv_scale, x_f32 / scale.unsqueeze(-1))
    q = torch.round(ratio)
    q = torch.where(torch.isnan(q), torch.full_like(q, -_SYM_MAX), q).clamp(-_SYM_MAX, _SYM_MAX)
    return q.to(torch.int8), scale
