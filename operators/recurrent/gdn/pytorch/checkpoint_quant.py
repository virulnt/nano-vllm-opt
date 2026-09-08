"""GDN 检查点递归状态 INT8 量化的数学 oracle（逐元素 torch 实现，供 Triton kernel 逐位对拍）。"""

import torch

from operators.recurrent.gdn.checkpoint_contracts import GDN_CKPT_QMAX, GDN_CKPT_SCALE_MIN


def quantize_state_ref(state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``state`` 末两维为 ``(K, V)`` 的 FP32 递归状态 → ``(int8 负载同形状, FP32 缩放因子去掉 K 维)``。

    每个 v 列沿 K 取 absmax；非有限元素按 +inf 参与归约，该列写 0 负载、1.0 缩放因子。除法依赖
    torch FP32 ``/`` 的 IEEE 最近舍入，与 kernel 的 ``div.rn`` 对齐。
    """
    if state.dtype != torch.float32:
        raise TypeError(f"GDN 检查点量化输入必须是 FP32，实际 {state.dtype}")
    magnitude = torch.where(torch.isfinite(state), state.abs(), torch.full_like(state, float("inf")))
    amax = magnitude.amax(dim=-2)
    invalid = ~torch.isfinite(amax)
    # 除数必须是张量：CUDA 上「张量 / Python 标量」会改写成乘倒数，与 div.rn 差 1 ulp。
    scale = torch.clamp_min(amax / torch.full_like(amax, GDN_CKPT_QMAX), GDN_CKPT_SCALE_MIN)
    scale = torch.where(invalid, torch.ones_like(scale), scale)
    # round-half-up：floor(x + 0.5)，不是 torch.round 的 half-to-even。
    payload = torch.floor(state / scale.unsqueeze(-2) + 0.5).clamp(-GDN_CKPT_QMAX, GDN_CKPT_QMAX)
    payload = torch.where(invalid.unsqueeze(-2), torch.zeros_like(payload), payload)
    return payload.to(torch.int8), scale


def dequantize_state_ref(payload: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """``quantize_state_ref`` 的逆：FP32 负载乘以本列缩放因子。"""
    return payload.to(torch.float32) * scale.unsqueeze(-2)
