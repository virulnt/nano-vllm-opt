import torch
from torch import nn
import torch.nn.functional as F

from myvllm.kernels.triton_fused_quant import silu_and_mul_quantized


class SiluAndMul(nn.Module):
    """把末维等分为 gate/up，计算 ``silu(gate) * up``。

    W8A8 producer-fused 路径可直接返回 per-token A8 与 scale，避免把 FP
    中间激活写回显存后再量化。
    """

    @torch.compile
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, y = x.chunk(2, -1)
        return F.silu(x) * y

    def forward_quantized(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """SiluAndMul 直接产生 A8，避免写回 FP 中间激活。"""
        return silu_and_mul_quantized(x)
