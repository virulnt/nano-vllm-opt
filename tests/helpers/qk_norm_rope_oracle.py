"""Qwen3 decode Q/K RMSNorm + NeoX RoPE 的独立 PyTorch oracle。

该模块只写直接 FP32 公式，不导入生产 RMSNorm、RoPE 或 KV kernel。生产
Torch 2.10/Inductor 基线把 RMSNorm 的归一、weight 乘法融合后一次舍回模型 dtype；
RoPE 再在 FP32 中计算并第二次舍回。源码 eager 在 weight 前多一次 cast，不是生产口径。
"""

from __future__ import annotations

import torch


def rms_norm_oracle(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """按生产 compile 口径执行逐 head RMSNorm。

    Args:
        x: ``(..., head_dim)`` FP16/BF16 输入。
        weight: ``(head_dim,)``，dtype/device 与 ``x`` 相同。
        eps: 加到 FP32 mean-square 的正数。

    Returns:
        与 ``x`` 同 shape/dtype/device 的 RMSNorm 输出。
    """
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("x 必须为 float16 或 bfloat16")
    if weight.dtype != x.dtype or weight.device != x.device:
        raise ValueError("weight 必须与 x 同 dtype/device")
    if weight.ndim != 1 or weight.shape[0] != x.shape[-1]:
        raise ValueError("weight 必须为 (head_dim,)")
    if not isinstance(eps, (float, int)) or eps <= 0:
        raise ValueError("eps 必须为正数")

    x_fp32 = x.float()
    rstd = torch.rsqrt(x_fp32.square().mean(dim=-1, keepdim=True) + float(eps))
    return (x_fp32 * rstd * weight.float()).to(x.dtype)


def neox_rope_oracle(
    x: torch.Tensor,
    cos_sin: torch.Tensor,
) -> torch.Tensor:
    """按 half-split NeoX 配对执行 full RoPE，并在末尾舍回模型 dtype。"""
    if x.shape[-1] % 2:
        raise ValueError("NeoX full RoPE 要求偶数 head_dim")
    if cos_sin.dtype != torch.float32 or cos_sin.device != x.device:
        raise ValueError("cos_sin 必须为与 x 同 device 的 float32 tensor")
    if cos_sin.shape[-1] != x.shape[-1]:
        raise ValueError("cos_sin 最后一维必须等于 head_dim")

    cos, sin = cos_sin.chunk(2, dim=-1)
    first, second = x.float().chunk(2, dim=-1)
    return torch.cat(
        (first * cos - second * sin, second * cos + first * sin), dim=-1
    ).to(x.dtype)


def qk_norm_rope_oracle(
    query: torch.Tensor,
    key: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """执行独立 Q/K RMSNorm + NeoX full RoPE 公式。

    Args:
        query: ``(tokens, q_heads, head_dim)`` FP16/BF16。
        key: ``(tokens, kv_heads, head_dim)``，dtype/device 与 query 相同。
        q_weight/k_weight: 各自 ``(head_dim,)`` RMSNorm weight。
        eps: RMSNorm epsilon。
        cos_sin_cache: ``(max_position, 1, head_dim)`` FP32 预计算缓存。
        positions: ``(tokens,)`` int64 绝对位置。

    Returns:
        两个新 tensor，分别是 post-RoPE Q/K；输入不被修改。
    """
    if query.ndim != 3 or key.ndim != 3:
        raise ValueError("query/key 必须为三维 token-head-dim tensor")
    if query.shape[0] != key.shape[0] or query.shape[-1] != key.shape[-1]:
        raise ValueError("query/key 的 tokens 与 head_dim 必须一致")
    if query.dtype != key.dtype or query.device != key.device:
        raise ValueError("query/key 必须同 dtype/device")
    if positions.dtype != torch.int64 or positions.device != query.device:
        raise ValueError("positions 必须为与 query 同 device 的 int64 tensor")
    if positions.ndim != 1 or positions.shape[0] != query.shape[0]:
        raise ValueError("positions 必须为 (tokens,)")
    if (
        cos_sin_cache.ndim != 3
        or cos_sin_cache.shape[1] != 1
        or cos_sin_cache.shape[2] != query.shape[2]
    ):
        raise ValueError("cos_sin_cache 必须为 (max_position, 1, head_dim)")

    query_norm = rms_norm_oracle(query, q_weight, eps)
    key_norm = rms_norm_oracle(key, k_weight, eps)
    cos_sin = cos_sin_cache[positions]
    return neox_rope_oracle(query_norm, cos_sin), neox_rope_oracle(
        key_norm, cos_sin
    )
