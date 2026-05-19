"""producer-fused FP8 quantization 的独立 PyTorch oracle。

数值步骤与 `baseline.py`（INT8 版）逐条对齐，只把量化网格换成 FP8 E4M3 契约
（`per_token_fp8.py` 模块 docstring 记录的 448 上限、cast 不自动饱和、NaN/Inf 策略）。
这里独立重写量化公式，不 import `per_token_fp8.py` 的 oracle 或 kernel 侧任何符号——
`per_token.py` 与 `baseline.py` 的 `quantize_per_token_ref` 本来就是两份独立实现，
这里延续同一条 oracle 独立性纪律（`.claude/rules/kernels.md`）。

必须逐字复刻的数值步骤（顺序会改变最后一位，前四条与 INT8 版共享）：

1. residual add 与 RMSNorm 全在 FP32 下算；
2. ``(normalized * weight)`` 先转回模型 dtype再参与量化——这次舍入属于生产 opmath
   契约的一部分；
3. absmax 从转回 dtype 之后的值取，且忽略 NaN（nanmax 语义，与 kernel 侧 ``tl.max``
   天然忽略 NaN 对齐）；
4. ``scale = absmax / 448``，全零行取 ``scale = 1.0``（不是 eps，避免下溢）；
5. ±Inf 元素饱和到 ±448（FP8 E4M3 没有 inf 编码），NaN 元素原样透传（原生支持 NaN
   编码）——两条都用独立 ``torch.where`` 显式处理，不依赖除法/乘法自然产生的值。
"""

from __future__ import annotations

import torch

__all__ = [
    "quantize_per_token_fp8_ref",
    "rmsnorm_quantized_fp8_ref",
    "silu_and_mul_quantized_fp8_ref",
]

_FP8_MAX = 448.0


def quantize_per_token_fp8_ref(y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """对已经是模型 dtype 的激活做 per-token 对称 FP8 E4M3 量化。

    Args:
        y: ``[M, K]``，FP16/BF16。调用方必须先把 producer 的输出舍入到模型 dtype，
            本函数不代做那次舍入。

    Returns:
        ``(q, scale)``：``q`` 为 ``[M, K]`` ``torch.float8_e4m3fn``，``scale`` 为
        ``[M]`` float32。
    """
    y_f32 = y.float()
    is_nan = torch.isnan(y_f32)
    # absmax 忽略 NaN（nanmax 语义）：NaN 位置临时视为 0，不参与该行 scale 的计算。
    abs_y = torch.where(is_nan, torch.zeros_like(y_f32), y_f32.abs())
    absmax = abs_y.amax(dim=-1)
    scale = torch.where(absmax == 0, torch.ones_like(absmax), absmax / _FP8_MAX)

    scaled = y_f32 / scale.unsqueeze(-1)
    scaled = torch.where(y_f32 == float("inf"), torch.full_like(scaled, _FP8_MAX), scaled)
    scaled = torch.where(y_f32 == float("-inf"), torch.full_like(scaled, -_FP8_MAX), scaled)
    clamped = scaled.clamp(-_FP8_MAX, _FP8_MAX)
    result = torch.where(is_nan, y_f32, clamped)
    return result.to(torch.float8_e4m3fn), scale


def rmsnorm_quantized_fp8_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """RMSNorm(+residual) + per-token FP8 A8 的参考实现。

    Args:
        x: ``[..., K]``，FP16/BF16。
        weight: ``[K]``，与 ``x`` 同 dtype。
        eps: RMSNorm 的方差 epsilon。
        residual: 与 ``x`` 同形；给出时先做 residual add，并额外返回相加结果。

    Returns:
        ``(q, scale)``，或给了 ``residual`` 时的 ``(q, scale, residual_out)``。
        ``q`` 为 ``torch.float8_e4m3fn`` 且与 ``x`` 同形，``scale`` 为
        ``x.shape[:-1]`` 的 float32。
    """
    k = x.shape[-1]
    x_2d = x.reshape(-1, k).float()

    residual_out = None
    if residual is not None:
        x_2d = x_2d + residual.reshape(-1, k).float()
        residual_out = x_2d.to(x.dtype)

    variance = (x_2d * x_2d).sum(dim=-1, keepdim=True) / k
    normalized = x_2d * torch.rsqrt(variance + eps)
    y = (normalized * weight.float()).to(x.dtype)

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
    if x.shape[-1] % 2:
        raise ValueError("SiluAndMul 输入最后一维必须是偶数")
    k = x.shape[-1] // 2
    x_2d = x.reshape(-1, 2 * k)

    gate = x_2d[:, :k].float()
    up = x_2d[:, k:].float()
    y = (gate * torch.sigmoid(gate) * up).to(x.dtype)

    q, scale = quantize_per_token_fp8_ref(y)
    return q.reshape(*x.shape[:-1], k), scale.reshape(x.shape[:-1])
