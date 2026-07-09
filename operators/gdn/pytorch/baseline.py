"""GDN Gated RMSNorm + FP8 activation quant 的独立 PyTorch oracle。

该实现刻意不导入 CUDA backend 或现有 fused-quant helper。它复现 Qwen3.5 reference
的舍入顺序：每个 value head 独立 RMSNorm，先回到 model dtype 与权重相乘，再以
FP32 SiLU gate 相乘并再次舍回 model dtype；量化 scale 覆盖同一 token 的全部 value heads。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

__all__ = ["gated_rmsnorm_quantized_fp8_ref"]

_FP8_E4M3_MAX = 448.0


def gated_rmsnorm_quantized_fp8_ref(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """计算 Qwen3.5 GDN Gated RMSNorm 并量化为 per-token FP8 E4M3。

    Args:
        x: ``[M, H, K]`` FP16/BF16 tensor，GDN recurrent readout。
        gate: 与 ``x`` 同 shape/dtype 的 pre-projection gate ``z``。
        weight: ``[K]``，与 ``x`` 同 dtype。
        eps: RMSNorm 方差 epsilon。

    Returns:
        ``(q, scale)``：``q`` 为 ``x.shape`` 的 ``float8_e4m3fn``；``scale`` 为
        ``[M]`` 的 float32 per-token scale。全零或全 NaN token 的 scale 固定为 1.0。
        NaN 不进入 absmax，但保留 payload；Inf gated 输出饱和到 +/-448。
    """
    if x.shape != gate.shape:
        raise ValueError(f"x 与 gate shape 必须相同，得到 {tuple(x.shape)} 与 {tuple(gate.shape)}")
    if x.ndim != 3:
        raise ValueError(f"x 必须为三维 [M, H, K]，得到 {x.ndim} 维")
    if weight.shape != (x.shape[-1],):
        raise ValueError(f"weight 必须为 [{x.shape[-1]}]，得到 {tuple(weight.shape)}")

    variance = x.float().square().mean(dim=-1, keepdim=True)
    normalized = x.float() * torch.rsqrt(variance + eps)
    weighted = (normalized.to(x.dtype) * weight).to(x.dtype)
    y = (weighted.float() * F.silu(gate.float())).to(x.dtype)

    y_f32 = y.float()
    absmax = torch.where(torch.isnan(y_f32), 0.0, y_f32.abs()).flatten(1).amax(dim=-1)
    scale = torch.where(absmax == 0, torch.ones_like(absmax), absmax / _FP8_E4M3_MAX)
    scaled = y_f32 / scale[:, None, None]
    # E4M3 无 Inf 编码；输出溢出时按既有 FP8 producer 协议饱和，而不是依赖 Inf/Inf。
    scaled = torch.where(torch.isinf(y_f32), y_f32.sign() * _FP8_E4M3_MAX, scaled)
    return scaled.clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn), scale
