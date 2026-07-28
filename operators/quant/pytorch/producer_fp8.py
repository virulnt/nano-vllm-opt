"""Producer-fused FP8 E4M3 量化的独立 PyTorch 公式 oracle，不复用 kernel 符号。

producer 前半段与 INT8 oracle 共用 ``baseline.rmsnorm_output_ref`` / ``silu_and_mul_output_ref``；
量化尾段即 ``per_token_fp8.fp8_quant_per_token_reference``（忽略 NaN 的 absmax/448，零行取 1.0、
NaN 保留且 ±Inf 饱和到 ±448）。
"""

from __future__ import annotations

import torch

from .baseline import rmsnorm_output_ref, silu_and_mul_output_ref
from .per_token_fp8 import fp8_quant_per_token_reference

__all__ = [
    "quantize_per_token_fp8_ref",
    "rmsnorm_quantized_fp8_ref",
    "silu_and_mul_quantized_fp8_ref",
]

# producer-fused 与 standalone 量化尾段是同一数学契约，只保留一份实现。
quantize_per_token_fp8_ref = fp8_quant_per_token_reference


def rmsnorm_quantized_fp8_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None = None,
    *,
    weight_offset: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """RMSNorm(+residual) + per-token FP8 A8 的参考实现。

    Args:
        x: ``[..., K]``，FP16/BF16。
        weight: ``[K]``，与 ``x`` 同 dtype。
        eps: RMSNorm 的方差 epsilon。
        residual: 与 ``x`` 同形；给出时先做 residual add，并额外返回相加结果。
        weight_offset: 在 FP32 里加到每个 weight 上（1-centered RMSNorm 传 1.0）。

    Returns:
        ``(q, scale)``，或给了 ``residual`` 时的 ``(q, scale, residual_out)``。
        ``q`` 为 ``torch.float8_e4m3fn`` 且与 ``x`` 同形，``scale`` 为
        ``x.shape[:-1]`` 的 float32。
    """
    y, residual_out = rmsnorm_output_ref(x, weight, eps, residual, weight_offset)
    q, scale = quantize_per_token_fp8_ref(y)
    q = q.reshape(x.shape)
    scale = scale.reshape(x.shape[:-1])
    if residual_out is None:
        return q, scale
    return q, scale, residual_out.reshape(x.shape)


def silu_and_mul_quantized_fp8_ref(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """SiLU-and-Mul + per-token FP8 A8 的参考实现。

    Args:
        x: ``[..., 2K]``，前 K 列是 gate，后 K 列是 up。

    Returns:
        ``(q, scale)``：``q`` 为 ``[..., K]`` ``torch.float8_e4m3fn``，``scale`` 为
        ``x.shape[:-1]`` float32。
    """
    q, scale = quantize_per_token_fp8_ref(silu_and_mul_output_ref(x))
    return q.reshape(*x.shape[:-1], x.shape[-1] // 2), scale.reshape(x.shape[:-1])
