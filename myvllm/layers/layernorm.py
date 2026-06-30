import torch
from torch import nn

from operators.fused_quant.cuda import rmsnorm_quantized as rmsnorm_quantized_cuda
from operators.fused_quant.cuda import rmsnorm_quantized_fp8 as rmsnorm_quantized_fp8_cuda
from myvllm.layers.linear import (
    get_execution_plan,
    get_w8a8_fp8_producer_backend,
    get_w8a8_int8_producer_backend,
)
from myvllm.quant.scheme import ExecutionPlan

def _rmsnorm_quantized_impl(plan: ExecutionPlan, backend: str):
    """只导入显式选择的 producer backend，CUDA 主线不加载 Triton 模块。"""
    if backend == "cuda":
        return (
            rmsnorm_quantized_cuda
            if plan is ExecutionPlan.W8A8_INT8
            else rmsnorm_quantized_fp8_cuda
        )
    if backend != "triton":
        raise ValueError(f"未知 fused RMSNorm producer backend: {backend!r}")
    from operators.fused_quant.triton import (
        rmsnorm_quantized,
        rmsnorm_quantized_fp8,
    )

    return (
        rmsnorm_quantized
        if plan is ExecutionPlan.W8A8_INT8
        else rmsnorm_quantized_fp8
    )


class RMSNorm(nn.Module):
    """支持 residual-add 融合与 W8A8 producer 融合的 RMSNorm。

    传入 residual 时先做 FP32 加法并返回更新后的 residual；量化入口在同一
    opmath 结果上直接产生 per-token INT8，保证通用路径与融合路径舍入口径一致。
    """

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))
        # 与 LinearBase.execution_plan 同一模式：构造期捕获一次，不在 forward_quantized
        # 里重读进程级模块状态——调用方（如 ModelRunner）常在 set_quant_mode 的
        # 上下文里构造完各层后就把开关重置回 None，构造之后再调用 forward_quantized
        # 时如果去读实时全局状态会读到错误的（已重置的）模式。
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
    def rms_forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        orig_dtype = x.dtype
        x = x.float()
        var = x.pow(2).mean(dim=-1, keepdim=True)
        x.mul_(torch.rsqrt(var + self.eps))
        x = x.to(orig_dtype).mul_(self.weight)
        return x

    @torch.compile
    def add_rms_forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_dtype = x.dtype
        x = x.float().add_(residual.float())
        residual = x.to(orig_dtype)
        var = x.pow(2).mean(dim=-1, keepdim=True)
        x.mul_(torch.rsqrt(var + self.eps))
        x = x.to(orig_dtype).mul_(self.weight)
        return x, residual

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            return self.rms_forward(x)
        else:
            return self.add_rms_forward(x, residual)

    def forward_quantized(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[
        torch.Tensor, torch.Tensor, torch.Tensor
    ]:
        """RMSNorm 直接产生 A8；有 residual 时同时返回更新后的 residual。"""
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
        return _rmsnorm_quantized_impl(self.execution_plan, backend)(
            x, self.weight, self.eps, residual
        )
