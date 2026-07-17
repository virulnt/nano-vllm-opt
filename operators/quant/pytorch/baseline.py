"""Producer-fused INT8 量化的独立 PyTorch 公式 oracle，不复用生产 helper。

Residual add 与 RMSNorm 在 FP32 计算，producer 输出先舍回模型 dtype 再以 absmax/127 生成 scale；零行 scale 为 1.0 且量化采用 round-half-to-even。
"""

from __future__ import annotations

import torch

__all__ = [
    "quantize_per_token_ref",
    "rmsnorm_quantized_ref",
    "silu_and_mul_quantized_ref",
]

_SYM_MAX = 127.0


def quantize_per_token_ref(y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """对已经是模型 dtype 的激活做 per-token 对称 INT8 量化。

    Args:
        y: ``[M, K]``，FP16/BF16。调用方必须先把 producer 的输出舍入到模型 dtype，
            本函数不代做那次舍入。

    Returns:
        ``(q, scale)``：``q`` 为 ``[M, K]`` int8，``scale`` 为 ``[M]`` float32。
    """
    y_f32 = y.float()
    absmax = y_f32.abs().amax(dim=-1)
    scale = torch.where(absmax == 0, torch.ones_like(absmax), absmax / _SYM_MAX)
    # 倒数溢出（BF16 subnormal 行）时改用除法：其余行仍走乘倒数，与三个 backend 的
    # quant_ratio 同口径，正常输入的舍入结果不变。
    inv_scale = (1.0 / scale).unsqueeze(-1)
    scale_col = scale.unsqueeze(-1)
    q = torch.round(torch.where(inv_scale.isfinite(), y_f32 * inv_scale, y_f32 / scale_col))
    q = q.clamp(-_SYM_MAX, _SYM_MAX).to(torch.int8)
    return q, scale


def rmsnorm_quantized_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """RMSNorm(+residual) + per-token A8 的参考实现。

    Args:
        x: ``[..., K]``，FP16/BF16。
        weight: ``[K]``，与 ``x`` 同 dtype。
        eps: RMSNorm 的方差 epsilon。
        residual: 与 ``x`` 同形；给出时先做 residual add，并额外返回相加结果。

    Returns:
        ``(q, scale)``，或给了 ``residual`` 时的 ``(q, scale, residual_out)``。
        ``q`` 为 int8 且与 ``x`` 同形，``scale`` 为 ``x.shape[:-1]`` 的 float32。
    """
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
    y = (normalized * weight.float()).to(x.dtype)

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
    if x.shape[-1] % 2:
        raise ValueError("SiluAndMul 输入最后一维必须是偶数")
    k = x.shape[-1] // 2
    x_2d = x.reshape(-1, 2 * k)

    gate = x_2d[:, :k].float()
    up = x_2d[:, k:].float()
    y = (gate * torch.sigmoid(gate) * up).to(x.dtype)

    q, scale = quantize_per_token_ref(y)
    return q.reshape(*x.shape[:-1], k), scale.reshape(x.shape[:-1])
