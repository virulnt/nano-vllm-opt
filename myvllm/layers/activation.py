import torch
import torch.nn.functional as F
from torch import nn

from myvllm.layers.linear import (
    get_execution_plan,
    get_w8a8_fp8_producer_backend,
)
from myvllm.quant.scheme import ExecutionPlan
from operators.quant.cuda import (
    silu_and_mul_quantized_fp8 as silu_and_mul_quantized_fp8_cuda,
)


class SiluAndMul(nn.Module):
    """把末维等分为 gate/up，计算 ``silu(gate) * up``。

    W8A8 producer-fused 路径可直接返回 per-token A8 与 scale，避免把 FP
    中间激活写回显存后再量化。
    """

    def __init__(self) -> None:
        super().__init__()
        # 捕获构造时的配置，避免后续全局重置影响已有层。
        self.execution_plan = get_execution_plan()
        self.fp8_producer_backend = (
            get_w8a8_fp8_producer_backend() if self.execution_plan is ExecutionPlan.W8A8_FP8 else None
        )

    @torch.compile
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, y = x.chunk(2, -1)
        return F.silu(x) * y

    def forward_quantized(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """SiluAndMul 直接产生 A8，避免写回 FP 中间激活。"""
        assert self.execution_plan in (ExecutionPlan.W8A8_FP8,), (
            f"forward_quantized 只应在 producer fusion 启用时调用，构造期捕获的执行"
            f"方案 {self.execution_plan!r} 未注册融合量化核"
        )
        backend = self.fp8_producer_backend
        if backend != "cuda":
            raise ValueError(f"未知 fused activation producer backend: {backend!r}")
        return silu_and_mul_quantized_fp8_cuda(x)
