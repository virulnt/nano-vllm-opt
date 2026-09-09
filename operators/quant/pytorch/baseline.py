"""Producer-fused INT8 量化的独立 PyTorch 公式 oracle，不复用生产 helper。

Residual add 与 RMSNorm 在 FP32 计算，producer 输出先舍回模型 dtype，再交给
``per_token.quant_per_token_reference`` 量化（量化尾段口径见该模块）。producer 前半段
（``rmsnorm_output_ref`` / ``silu_and_mul_output_ref``）与 FP8 oracle 共用。
"""

from __future__ import annotations

import torch

from .per_token import quant_per_token_reference

__all__ = [
    "quantize_per_token_ref",
    "rmsnorm_quantized_ref",
    "silu_and_mul_quantized_ref",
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


def rmsnorm_quantized_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None = None,
    *,
    weight_offset: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """RMSNorm(+residual) + per-token A8 的参考实现。

    Args:
        x: ``[..., K]``，FP16/BF16。
        weight: ``[K]``，与 ``x`` 同 dtype。
        eps: RMSNorm 的方差 epsilon。
        residual: 与 ``x`` 同形；给出时先做 residual add，并额外返回相加结果。
        weight_offset: 在 FP32 里加到每个 weight 上（1-centered RMSNorm 传 1.0）。

    Returns:
        ``(q, scale)``，或给了 ``residual`` 时的 ``(q, scale, residual_out)``。
        ``q`` 为 int8 且与 ``x`` 同形，``scale`` 为 ``x.shape[:-1]`` 的 float32。
    """
    y, residual_out = rmsnorm_output_ref(x, weight, eps, residual, weight_offset)
    q, scale = quantize_per_token_ref(y)
    q = q.reshape(x.shape)
    scale = scale.reshape(x.shape[:-1])
    if residual_out is None:
        return q, scale
    return q, scale, residual_out.reshape(x.shape)


def silu_and_mul_quantized_ref(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """SiLU-and-Mul + per-token A8 的参考实现。

    Args:
        x: ``[..., 2K]``，前 K 列是 gate，后 K 列是 up。

    Returns:
        ``(q, scale)``：``q`` 为 ``[..., K]`` int8，``scale`` 为 ``x.shape[:-1]`` float32。
    """
    q, scale = quantize_per_token_ref(silu_and_mul_output_ref(x))
    return q.reshape(*x.shape[:-1], x.shape[-1] // 2), scale.reshape(x.shape[:-1])
