"""producer-fused quantization 的独立 PyTorch oracle。

期望值由公式**直接**算出，不调用 `operators.fused_quant.triton.quant_per_token` 之类的
生产 helper——用生产量化器当唯一判据，等于让被测融合核和判据共享同一个舍入实现，
scale 或 round 模式写错时两边会一起错。

必须逐字复刻的数值步骤（顺序会改变最后一位）：

1. residual add 与 RMSNorm 全在 FP32 下算；
2. ``(normalized * weight)`` 先转回**模型 dtype**再参与量化——这一次舍入是生产路径的
   一部分（`torch.compile` 把 producer 融成单 kernel 后就是这个口径），少了它 INT8
   结果会在边界上系统性偏移；
3. absmax 从**转回 dtype 之后**的值取；
4. ``scale = absmax / 127``，全零行取 ``scale = 1.0``（不是 eps，避免 FP16 下溢）；
5. 量化用 ``rint(x * (1/scale))`` 而不是 ``x / scale``：融合核算的是倒数再乘，
   两者在最后一位上并不总是相等；
6. ``rint`` 是 round-half-to-even，与 ``torch.round`` 一致。

与 Triton/CUDA backend 的残余差异只应来自 ``rsqrt``/``exp`` 的实现精度（libdevice 与
ATen 可能差 1 ULP），因此对拍门限按 max abs/rel error 与 INT8 的 LSB 差异计，
而不是要求 bit-exact。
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
    q = torch.round(y_f32 * (1.0 / scale).unsqueeze(-1))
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
