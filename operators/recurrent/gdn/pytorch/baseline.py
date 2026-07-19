"""GDN Gated RMSNorm + FP8 activation quant 与 decode core 的独立 PyTorch oracle。

该实现刻意不导入 CUDA backend 或现有 fused-quant helper。它复现 Qwen3.5 reference
的舍入顺序：每个 value head 独立 RMSNorm，先回到 model dtype 与权重相乘，再以
FP32 SiLU gate 相乘并再次舍回 model dtype；量化 scale 覆盖同一 token 的全部 value heads。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

__all__ = ["gated_rmsnorm_quantized_fp8_ref", "gated_rmsnorm_quantized_ref", "gdn_decode_core_ref"]

_FP8_E4M3_MAX = 448.0
_SYM_MAX = 127.0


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


def gated_rmsnorm_quantized_ref(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """计算 Qwen3.5 GDN Gated RMSNorm 并量化为 per-token 对称 INT8。

    与 `gated_rmsnorm_quantized_fp8_ref` 共用同一套 RMSNorm/SiLU-gate 数学与舍入顺序，
    只有量化网格与非有限值口径不同：INT8 没有可表示的 Inf/NaN，NaN 走 rint 的 NaN
    传播规则最终 clamp 到 -127；scale = absmax==0 ? 1.0 : absmax/127。

    Args:
        x: ``[M, H, K]`` FP16/BF16 tensor，GDN recurrent readout。
        gate: 与 ``x`` 同 shape/dtype 的 pre-projection gate ``z``。
        weight: ``[K]``，与 ``x`` 同 dtype。
        eps: RMSNorm 方差 epsilon。

    Returns:
        ``(q, scale)``：``q`` 为 ``x.shape`` 的 ``int8``；``scale`` 为 ``[M]`` 的
        float32 per-token scale。全零 token 的 scale 固定为 1.0。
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
    scale = torch.where(absmax == 0, torch.ones_like(absmax), absmax / _SYM_MAX)
    ratio = y_f32 / scale[:, None, None]
    quantized = ratio.round().clamp(-_SYM_MAX, _SYM_MAX)
    return quantized.to(torch.int8), scale


def gdn_decode_core_ref(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    recurrent_state: torch.Tensor,
    state_slots: torch.Tensor,
    *,
    num_key_heads: int = 16,
    head_dim: int = 128,
    scale: float | None = None,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Qwen3.5 GDN 单 token decode core 的 FP64 oracle。

    每个 ``(b, hv)``、``h = hv // (HV // H)``，按阶段 2 计划 §3.2：

        q̂ = q / sqrt(Σq² + eps) · scale        k̂ = k / sqrt(Σk² + eps)
        g  = -exp(A_log[hv]) · softplus(a + dt_bias)     （softplus 阈值 20，与 PyTorch 一致）
        β  = float(BF16(sigmoid(b)))                     生产路径在 BF16 上算 sigmoid，这次舍入必须复现
        S  = e^g · S ;  δ = β · (v − k̂ᵀ S) ;  S += k̂ δᵀ ;  o = q̂ᵀ S

    Args:
        mixed_qkv: ``[B, C]`` BF16，packed ``[Q | K | V]``，``C = 2·H·K + HV·V``。
        a, b: ``[B, HV]``，任意浮点 dtype（生产为 BF16）。
        A_log: ``[HV]`` FP32。
        dt_bias: ``[HV]``，任意浮点 dtype（BF16 模型下是 BF16）。
        recurrent_state: ``[capacity, HV, K, V]`` FP32；只读。
        state_slots: ``[B]`` int64。
        scale: ``None`` 表示 ``K ** -0.5``。

    Returns:
        ``(output, new_rows)``：``output`` ``[B, HV, V]`` BF16（FP64 结果直接舍到 BF16）；
        ``new_rows`` ``[B, HV, K, V]`` FP32，``new_rows[i]`` 是 ``state_slots[i]`` 的下一步 state。
        不改写 ``recurrent_state``。
    """
    num_value_heads = a.shape[1]
    key_dim = num_key_heads * head_dim
    repeats = num_value_heads // num_key_heads
    if scale is None:
        scale = head_dim ** -0.5
    batch = mixed_qkv.shape[0]

    m = mixed_qkv.double()
    q = m[:, :key_dim].view(batch, num_key_heads, head_dim)
    k = m[:, key_dim: 2 * key_dim].view(batch, num_key_heads, head_dim)
    v = m[:, 2 * key_dim:].view(batch, num_value_heads, head_dim)
    q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + eps) * scale        # (B, H, K)
    k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + eps)                # (B, H, K)
    q = q.repeat_interleave(repeats, dim=1)                                # (B, HV, K)
    k = k.repeat_interleave(repeats, dim=1)                                # (B, HV, K)

    x = a.double() + dt_bias.double()[None, :]
    softplus = torch.where(x > 20.0, x, torch.log1p(torch.exp(x)))
    g = -torch.exp(A_log.double())[None, :] * softplus                     # (B, HV)
    beta = torch.sigmoid(b.double()).to(torch.bfloat16).double()           # (B, HV)

    state = recurrent_state.index_select(0, state_slots).double()          # (B, HV, K, V)
    state = state * torch.exp(g)[:, :, None, None]
    pred = torch.einsum("bhk,bhkv->bhv", k, state)                         # (B, HV, V)
    delta = beta[:, :, None] * (v - pred)                                  # (B, HV, V)
    state = state + k[:, :, :, None] * delta[:, :, None, :]
    output = torch.einsum("bhk,bhkv->bhv", q, state)                       # (B, HV, V)
    return output.to(torch.bfloat16), state.float()
