"""GDN 检查点递归状态 INT8 / FP8 量化的数学 oracle（逐元素 torch 实现，供 Triton / CUDA kernel 逐位对拍）。"""

import torch

from operators.recurrent.gdn.checkpoint_contracts import GDN_CKPT_SCALE_MIN, state_qmax


def quantize_state_ref(
    state: torch.Tensor, payload_dtype: torch.dtype = torch.int8
) -> tuple[torch.Tensor, torch.Tensor]:
    """``state`` 末两维为 ``(K, V)`` 的 FP32 递归状态 → ``(负载同形状, FP32 缩放因子去掉 K 维)``。

    每个 v 列沿 K 取 absmax，缩放因子为 ``max(absmax / qmax, 下限)``；非有限元素按 +inf 参与归约，
    该列写 0 负载、1.0 缩放因子。除法依赖 torch FP32 ``/`` 的 IEEE 最近舍入，与 kernel 的 ``div.rn`` 对齐。
    ``payload_dtype`` 为 int8 时 round-half-up 到 [-127, 127]；为 float8_e4m3fn 时钳位到 ±448 后
    按 round-to-nearest-even 转 E4M3FN（与 CUDA ``cvt.rn.satfinite`` 同口径，±0 保留符号）。
    """
    if state.dtype != torch.float32:
        raise TypeError(f"GDN 检查点量化输入必须是 FP32，实际 {state.dtype}")
    qmax = state_qmax(payload_dtype)
    magnitude = torch.where(torch.isfinite(state), state.abs(), torch.full_like(state, float("inf")))
    amax = magnitude.amax(dim=-2)
    invalid = ~torch.isfinite(amax)
    # 除数必须是张量：CUDA 上「张量 / Python 标量」会改写成乘倒数，与 div.rn 差 1 ulp。
    scale = torch.clamp_min(amax / torch.full_like(amax, qmax), GDN_CKPT_SCALE_MIN)
    scale = torch.where(invalid, torch.ones_like(scale), scale)
    normalized = state / scale.unsqueeze(-2)
    if payload_dtype == torch.int8:
        # round-half-up：floor(x + 0.5)，不是 torch.round 的 half-to-even。
        normalized = torch.floor(normalized + 0.5)
    payload = normalized.clamp(-qmax, qmax)
    payload = torch.where(invalid.unsqueeze(-2), torch.zeros_like(payload), payload)
    return payload.to(payload_dtype), scale


def dequantize_state_ref(payload: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """``quantize_state_ref`` 的逆：FP32 负载乘以本列缩放因子。"""
    return payload.to(torch.float32) * scale.unsqueeze(-2)
