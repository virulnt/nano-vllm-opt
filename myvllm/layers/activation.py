import torch
from torch import nn
import torch.nn.functional as F

from operators.fused_quant.cuda import silu_and_mul_quantized as silu_and_mul_quantized_cuda
from operators.fused_quant.cuda import (
    silu_and_mul_quantized_fp8 as silu_and_mul_quantized_fp8_cuda,
)
from myvllm.layers.linear import (
    get_execution_plan,
    get_w8a8_fp8_producer_backend,
    get_w8a8_int8_producer_backend,
)
from myvllm.quant.scheme import ExecutionPlan

def _silu_and_mul_quantized_impl(plan: ExecutionPlan, backend: str):
    """只导入显式选择的 producer backend，CUDA 主线不加载 Triton 模块。"""
    if backend == "cuda":
        return (
            silu_and_mul_quantized_cuda
            if plan is ExecutionPlan.W8A8_INT8
            else silu_and_mul_quantized_fp8_cuda
        )
    if backend != "triton":
        raise ValueError(f"未知 fused activation producer backend: {backend!r}")
    from operators.fused_quant.triton import (
        silu_and_mul_quantized,
        silu_and_mul_quantized_fp8,
    )

    return (
        silu_and_mul_quantized
        if plan is ExecutionPlan.W8A8_INT8
        else silu_and_mul_quantized_fp8
    )


class SiluAndMul(nn.Module):
    """把末维等分为 gate/up，计算 ``silu(gate) * up``。

    W8A8 producer-fused 路径可直接返回 per-token A8 与 scale，避免把 FP
    中间激活写回显存后再量化。
    """

    def __init__(self) -> None:
        super().__init__()
        # 与 RMSNorm 同一模式（见 layernorm.py 的注释）：构造期捕获一次执行方案，
        # 不在 forward_quantized 里重读可能已被重置的进程级模块状态。
        self.execution_plan = get_execution_plan()
        self.int8_producer_backend = (
            get_w8a8_int8_producer_backend()
            if self.execution_plan is ExecutionPlan.W8A8_INT8
            else None
        )
        self.fp8_producer_backend = (
            get_w8a8_fp8_producer_backend()
            if self.execution_plan is ExecutionPlan.W8A8_FP8
            else None
        )

    @torch.compile
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, y = x.chunk(2, -1)
        return F.silu(x) * y

    def forward_quantized(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """SiluAndMul 直接产生 A8，避免写回 FP 中间激活。"""
        assert self.execution_plan in (
            ExecutionPlan.W8A8_INT8,
            ExecutionPlan.W8A8_FP8,
        ), (
            f"forward_quantized 只应在 producer fusion 启用时调用，构造期捕获的执行"
            f"方案 {self.execution_plan!r} 未注册融合量化核"
        )
        backend = (
            self.int8_producer_backend
            if self.execution_plan is ExecutionPlan.W8A8_INT8
            else self.fp8_producer_backend
        )
        return _silu_and_mul_quantized_impl(self.execution_plan, backend)(x)
