"""Per-token FP8 E4M3 量化的独立 PyTorch 公式 oracle，不复用 Triton helper 或常量。

在 FP32 中按 absmax/448 计算 scale（零行取 1.0），忽略 NaN 计算 scale、保留 NaN 元素并将 ±Inf 饱和到 ±448。
"""

from __future__ import annotations

import torch

__all__ = ["fp8_quant_per_token_reference"]

# torch.finfo(torch.float8_e4m3fn).max；与 triton 版共享同一实测数值，
# 但刻意不 import 该模块的常量——oracle 独立性要求这里自己写一份字面量。
_FP8_MAX = 448.0


def fp8_quant_per_token_reference(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """按最后一维做 per-token 动态对称 FP8 E4M3 量化。

    Args:
        x: ``[..., K]`` FP16/BF16 tensor。与 backend 不同，oracle 不要求
            最后一维连续，也不要求在 CUDA 上——它同时被 CPU 用例使用。

    Returns:
        ``(q, scale)``：``q`` 是 ``torch.float8_e4m3fn`` 且与 ``x`` 同形；
        ``scale`` float32，形状为 ``x.shape[:-1]``。NaN/Inf/全零行策略见模块 docstring。
    """
    x_f32 = x.float()
    is_nan = torch.isnan(x_f32)

    # absmax 忽略 NaN（nanmax 语义）：把 NaN 位置临时视为 0，不参与该行 scale 的计算，
    # 与 kernel 里 tl.max 天然忽略 NaN 的行为对齐——避免单个 NaN 污染同行其它元素。
    abs_x = torch.where(is_nan, torch.zeros_like(x_f32), x_f32.abs())
    absmax = abs_x.amax(dim=-1)
    # 全零行（含"整行都是 NaN"这一退化情形，此时 absmax 同样算出 0）取 scale=1.0。
    scale = torch.where(absmax == 0, torch.ones_like(absmax), absmax / _FP8_MAX)

    scaled = x_f32 / scale[..., None]
    # ±Inf 显式饱和到 ±448：FP8 E4M3 没有 inf 编码，不依赖除法在 scale=Inf 时
    # 自然产生的 inf/inf=NaN，而是直接给出该输入在网格里唯一合理的值。
    scaled = torch.where(x_f32 == float("inf"), torch.full_like(scaled, _FP8_MAX), scaled)
    scaled = torch.where(x_f32 == float("-inf"), torch.full_like(scaled, -_FP8_MAX), scaled)
    clamped = scaled.clamp(-_FP8_MAX, _FP8_MAX)
    # NaN 元素原样透传（FP8 E4M3 原生支持 NaN 编码），不经过上面的饱和/clamp 路径。
    result = torch.where(is_nan, x_f32, clamped)
    return result.to(torch.float8_e4m3fn), scale
