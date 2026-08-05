"""Producer-fused 量化 oracle 的共用前半段，不复用生产 helper。

Residual add 与 RMSNorm 在 FP32 计算，producer 输出先舍回模型 dtype，再交给各自的量化尾段
（INT8 见 ``per_token.quant_per_token_reference``，FP8 见 ``producer_fp8``）。
"""

from __future__ import annotations

import torch

from .per_token import quant_per_token_reference

__all__ = [
    "quantize_per_token_ref",
]

# producer-fused 与 standalone 量化尾段是同一数学契约，只保留一份实现。
quantize_per_token_ref = quant_per_token_reference


def rmsnorm_output_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None,
    weight_offset: float,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """RMSNorm(+residual) 的 producer 输出 ``[M, K]`` 与可选 ``residual_out``，均为模型 dtype。"""
    k = x.shape[-1]
    x_2d = x.reshape(-1, k).float()

    residual_out = None
    if residual is not None:
        x_2d = x_2d + residual.reshape(-1, k).float()
        # residual_out 存回模型 dtype：下一层读到的是这个舍入后的值。
        residual_out = x_2d.to(x.dtype)

    variance = (x_2d * x_2d).sum(dim=-1, keepdim=True) / k
    normalized = x_2d * torch.rsqrt(variance + eps)
    # 转回模型 dtype 后再量化——这次舍入属于生产 opmath 契约，不是可省的中间步骤。
    y = (normalized * (weight.float() + weight_offset)).to(x.dtype)
    return y, residual_out


def silu_and_mul_output_ref(x: torch.Tensor) -> torch.Tensor:
    """SiLU-and-Mul 的 producer 输出 ``[M, K]``，模型 dtype。"""
    if x.shape[-1] % 2:
        raise ValueError("SiluAndMul 输入最后一维必须是偶数")
    k = x.shape[-1] // 2
    x_2d = x.reshape(-1, 2 * k)
    gate = x_2d[:, :k].float()
    up = x_2d[:, k:].float()
    return (gate * torch.sigmoid(gate) * up).to(x.dtype)

