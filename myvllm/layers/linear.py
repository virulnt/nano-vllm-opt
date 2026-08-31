import torch
import torch.nn.functional as F
from torch import nn

from myvllm.layers.quant import (
    fp8_quant_per_token,
    quant_per_channel,
    quant_per_token,
)
from myvllm.quant.backend import resolve_linear_backend
from myvllm.quant.scheme import TORCH_WEIGHT_DTYPE, ExecutionPlan

_ACTIVATION_QUANT_BY_PLAN = {
    ExecutionPlan.W8A8_INT8: quant_per_token,
    ExecutionPlan.W8A8_FP8: fp8_quant_per_token,
}

_QUANT_MODE: str | None = None
_QUANTIZED_MODULE_NAMES: frozenset[str] = frozenset()
_W8A8_PRODUCER_FUSION = True
_W8A8_INT8_PRODUCER_BACKEND = "triton"
_W8A8_FP8_PRODUCER_BACKEND = "triton"
_W8A8_INT8_GEMM_BACKEND = "triton"
_W8A8_FP8_GEMM_BACKEND = "triton_epilogue"

_EXECUTION_PLAN_BY_QUANT_MODE: dict[str, ExecutionPlan] = {
    "int8": ExecutionPlan.W8A8_INT8,
    "w8a8_int8": ExecutionPlan.W8A8_INT8,
    "w8a8_fp8": ExecutionPlan.W8A8_FP8,
}


def set_quant_mode(mode: str | None):
    """设置后续 Linear 层的量化模式。"""
    global _QUANT_MODE
    assert mode in (None, "int8", "w8a8_int8", "w8a8_fp8")
    _QUANT_MODE = mode


def get_quant_mode() -> str | None:
    return _QUANT_MODE


def get_execution_plan() -> ExecutionPlan | None:
    """返回当前量化模式对应的执行方案。"""
    return _EXECUTION_PLAN_BY_QUANT_MODE.get(_QUANT_MODE)


def set_quantized_module_names(names) -> None:
    """设置当前 artifact 里实际量化的 Linear checkpoint 全名集合。

    与 `_QUANT_MODE` 分工不同：`_QUANT_MODE` 只回答"已量化模块按哪套执行方案跑"，
    这个集合回答"某个具体 checkpoint 模块是否属于已量化集合"——由
    `QuantArtifactMetadata.quantized_modules`（compressed-tensors `ignore` 逐模块
    校验的结果）决定，不能从 `_QUANT_MODE` 反推：同为 `w8a8_int8` 的不同 artifact，
    GDN 投影是否量化可能不同（见 rules/quantization.md 的血缘分离）。
    """
    global _QUANTIZED_MODULE_NAMES
    _QUANTIZED_MODULE_NAMES = frozenset(names)


def is_module_quantized(name: str) -> bool:
    """按 checkpoint 全名查询该模块是否属于当前 artifact 的已量化集合。"""
    return name in _QUANTIZED_MODULE_NAMES


def set_w8a8_producer_fusion(enabled: bool) -> None:
    """控制 W8A8 是否消费上游直接产生的 A8。"""
    global _W8A8_PRODUCER_FUSION
    if type(enabled) is not bool:
        raise TypeError("W8A8 producer fusion 开关必须是 bool")
    _W8A8_PRODUCER_FUSION = enabled


def set_w8a8_int8_producer_backend(backend: str) -> None:
    global _W8A8_INT8_PRODUCER_BACKEND
    if backend not in ("triton", "cuda"):
        raise ValueError("W8A8 INT8 producer backend 必须是 'triton' 或 'cuda'")
    _W8A8_INT8_PRODUCER_BACKEND = backend


def get_w8a8_int8_producer_backend() -> str:
    return _W8A8_INT8_PRODUCER_BACKEND


def set_w8a8_fp8_producer_backend(backend: str) -> None:
    global _W8A8_FP8_PRODUCER_BACKEND
    if backend not in ("triton", "cuda"):
        raise ValueError("W8A8 FP8 producer backend 必须是 'triton' 或 'cuda'")
    _W8A8_FP8_PRODUCER_BACKEND = backend


def get_w8a8_fp8_producer_backend() -> str:
    return _W8A8_FP8_PRODUCER_BACKEND


def set_w8a8_int8_gemm_backend(backend: str) -> None:
    global _W8A8_INT8_GEMM_BACKEND
    if backend not in ("triton", "cuda", "cutlass"):
        raise ValueError("W8A8 INT8 GEMM backend 必须是 'triton'、'cuda' 或 'cutlass'")
    _W8A8_INT8_GEMM_BACKEND = backend


def set_w8a8_fp8_gemm_backend(backend: str) -> None:
    global _W8A8_FP8_GEMM_BACKEND
    assert backend in (
        "scaled_mm",
        "triton_epilogue",
        "cutlass",
        "cuda",
    )
    _W8A8_FP8_GEMM_BACKEND = backend


def divide(numerator, denominator):
    """执行要求整除的维度划分。"""
    assert numerator % denominator == 0
    return numerator // denominator


class LinearBase(nn.Module):
    """FP / W8A8 Linear 的公共存储与执行入口。"""

    quantizable = False

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
        tp_dim: int | None = None,
        *,
        quantize: bool = True,
    ):
        super().__init__()
        self.tp_dim = tp_dim
        self.tp_rank = 0
        self.tp_size = 1
        self.output_dtype = torch.get_default_dtype()

        self.quant_mode = _QUANT_MODE if self.quantizable and quantize else None
        self.execution_plan = _EXECUTION_PLAN_BY_QUANT_MODE.get(self.quant_mode)
        self.quantized = self.execution_plan is not None
        self.offline_w8a8 = self.quant_mode in (
            "w8a8_int8",
            "w8a8_fp8",
        )
        self.producer_fused = self.offline_w8a8 and _W8A8_PRODUCER_FUSION

        if self.quantized:
            if self.offline_w8a8:
                assert self.tp_size == 1, "compressed-tensors W8A8 当前仅支持 tp=1"

            self._gemm = resolve_linear_backend(
                self.execution_plan,
                fp8_gemm_backend=_W8A8_FP8_GEMM_BACKEND,
                int8_gemm_backend=_W8A8_INT8_GEMM_BACKEND,
            )

            weight_dtype = TORCH_WEIGHT_DTYPE[self.execution_plan]
            self.weight = nn.Parameter(
                torch.empty(
                    output_size,
                    input_size,
                    dtype=weight_dtype,
                ),
                requires_grad=False,
            )

            scale_dtype = torch.float32 if self.offline_w8a8 else torch.float16
            self.register_buffer(
                "weight_scale",
                torch.empty(
                    output_size,
                    dtype=scale_dtype,
                ),
            )
            self.weight_scale.weight_loader = self.weight_loader
        else:
            self.weight = nn.Parameter(torch.empty(output_size, input_size))
            self.weight_scale = None

        self.weight.weight_loader = self.weight_loader

        if bias:
            self.bias = nn.Parameter(torch.empty(output_size))
            self.bias.weight_loader = self.weight_loader
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _copy_loaded_weight(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        output_offset: int | None = None,
        output_size: int | None = None,
    ) -> None:
        """复制权重；packed offset 沿输出维。"""
        target = (
            param.data
            if output_offset is None
            else param.data.narrow(
                0,
                output_offset,
                output_size,
            )
        )

        if not self.quantized or loaded_weight.dtype == self.weight.dtype:
            target.copy_(loaded_weight)
            return

        weight, scale = quant_per_channel(loaded_weight)
        target.copy_(weight)

        scale_target = (
            self.weight_scale
            if output_offset is None
            else self.weight_scale.narrow(
                0,
                output_offset,
                output_size,
            )
        )
        scale_target.copy_(scale)

    def _validate_quantized_input(
        self,
        x_q: torch.Tensor,
        x_scale: torch.Tensor,
    ) -> None:
        if not self.quantized:
            raise RuntimeError("forward_quantized 仅支持 W8A8 Linear")

        expected_dtype = TORCH_WEIGHT_DTYPE[self.execution_plan]
        if x_q.dtype != expected_dtype:
            raise TypeError(f"x_q 必须是 {expected_dtype}，实际为 {x_q.dtype}")
        if x_scale.dtype != torch.float32:
            raise TypeError(f"x_scale 必须是 float32，实际为 {x_scale.dtype}")
        if x_q.ndim != 2:
            raise ValueError(f"x_q 必须是二维 [M,K]，实际 shape={tuple(x_q.shape)}")
        if tuple(x_scale.shape) != (x_q.shape[0],):
            raise ValueError(f"x_scale 必须是逐行 [{x_q.shape[0]}]，实际 shape={tuple(x_scale.shape)}")
        if x_q.shape[1] != self.weight.shape[1]:
            raise ValueError(f"x_q 的 K={x_q.shape[1]} 与权重 K={self.weight.shape[1]} 不一致")
        if not x_q.is_cuda or x_q.device != self.weight.device:
            raise ValueError("x_q 必须与权重位于同一 CUDA device")
        if x_scale.device != x_q.device:
            raise ValueError("x_scale 必须与 x_q 位于同一 device")
        if not x_scale.is_contiguous():
            raise ValueError("x_scale 必须连续")

    def _forward_w8a8(
        self,
        x_q: torch.Tensor,
        x_scale: torch.Tensor,
        *,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        """执行 W8A8 GEMM 与 bias。"""
        self._validate_quantized_input(
            x_q,
            x_scale,
        )

        if x_q.shape[0] == 0:
            y = torch.empty(
                (0, self.weight.shape[0]),
                dtype=out_dtype,
                device=x_q.device,
            )
        else:
            y = self._gemm(
                x_q,
                self.weight,
                x_scale,
                self.weight_scale,
                out_dtype=out_dtype,
            )

        if self.bias is not None:
            y = y + self.bias
        return y

    def forward_quantized(
        self,
        x_q: torch.Tensor,
        x_scale: torch.Tensor,
    ) -> torch.Tensor:
        """消费已量化激活，不重复做动态量化。"""
        return self._forward_w8a8(
            x_q,
            x_scale,
            out_dtype=self.output_dtype,
        )


class ColumnParallelLinear(LinearBase):
    """完整输出维线性投影。"""

    quantizable = True

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
        *,
        quantize: bool = True,
    ):
        tp_size = 1
        super().__init__(
            input_size,
            divide(output_size, tp_size),
            bias,
            0,
            quantize=quantize,
        )

    def weight_loader(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
    ):
        if self.quantized and param is self.weight_scale:
            param.copy_(loaded_weight)
            return

        shard_size = self.weight.size(self.tp_dim)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(
            self.tp_dim,
            start_idx,
            shard_size,
        )
        self._copy_loaded_weight(
            param,
            loaded_weight,
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        if self.quantized:
            x_q, x_scale = _ACTIVATION_QUANT_BY_PLAN[self.execution_plan](x)
            return self._forward_w8a8(
                x_q,
                x_scale,
                out_dtype=x.dtype,
            )
        return F.linear(
            x,
            self.weight,
            self.bias,
        )


class MergedColumnParallelLinear(ColumnParallelLinear):
    """将多个 column projection 打包为连续权重。"""

    def __init__(
        self,
        input_size: int,
        output_sizes: list[int],
        bias: bool = False,
        *,
        quantize: bool = True,
        merge_mode: str = "merged",
    ):
        if merge_mode not in (
            "merged",
            "segmented",
        ):
            raise ValueError(f"merge_mode 必须是 'merged' 或 'segmented'，实际 {merge_mode!r}")

        self.output_sizes = output_sizes
        self.merge_mode = merge_mode

        super().__init__(
            input_size,
            sum(output_sizes),
            bias,
            quantize=quantize,
        )

        if merge_mode == "segmented":
            if self.execution_plan is not None:
                raise ValueError(f"merge_mode='segmented' 只支持浮点权重，执行方案 {self.execution_plan} 请用 'merged'")
            if bias:
                raise ValueError("merge_mode='segmented' 不支持 bias")

            # segmented 是推理专用路径。
            self.weight.requires_grad_(False)

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        if self.merge_mode == "merged":
            return super().forward(x)

        if x.dim() != 2:
            raise ValueError(f"merge_mode='segmented' 只接受二维 [M, K] 输入，实际 shape={tuple(x.shape)}")

        y = torch.empty(
            (x.shape[0], self.weight.shape[0]),
            dtype=x.dtype,
            device=x.device,
        )

        # 分段 GEMM 保持与独立 Linear 相同的归约形状。
        offset = 0
        for size in self.output_sizes:
            torch.mm(
                x,
                self.weight[offset : offset + size].t(),
                out=y[
                    :,
                    offset : offset + size,
                ],
            )
            offset += size

        return y

    def weight_loader(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: int,
    ):
        shard_offset = sum(self.output_sizes[:loaded_shard_id]) // self.tp_size
        shard_size = self.output_sizes[loaded_shard_id] // self.tp_size

        if self.quantized and param is self.weight_scale:
            param.narrow(
                0,
                shard_offset,
                shard_size,
            ).copy_(loaded_weight)
            return

        loaded_weight = loaded_weight.chunk(
            self.tp_size,
            self.tp_dim,
        )[self.tp_rank]

        self._copy_loaded_weight(
            param,
            loaded_weight,
            shard_offset,
            shard_size,
        )


class QKVParallelLinear(ColumnParallelLinear):
    """打包 Q/K/V 的线性投影。"""

    def __init__(
        self,
        hidden_size: int,
        head_size: int,
        total_num_heads: int,
        total_num_kv_heads: int | None = None,
        bias: bool = False,
        *,
        quantize: bool = True,
    ):
        tp_size = 1
        total_num_kv_heads = total_num_kv_heads or total_num_heads

        self.head_size = head_size
        self.num_heads = divide(
            total_num_heads,
            tp_size,
        )
        self.num_kv_heads = divide(
            total_num_kv_heads,
            tp_size,
        )

        output_size = (total_num_heads + 2 * total_num_kv_heads) * self.head_size

        super().__init__(
            hidden_size,
            output_size,
            bias,
            quantize=quantize,
        )

    def weight_loader(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: str,
    ):
        assert loaded_shard_id in (
            "q",
            "k",
            "v",
        )

        if loaded_shard_id == "q":
            shard_size = self.num_heads * self.head_size
            shard_offset = 0
        elif loaded_shard_id == "k":
            shard_size = self.num_kv_heads * self.head_size
            shard_offset = self.num_heads * self.head_size
        else:
            shard_size = self.num_kv_heads * self.head_size
            shard_offset = self.num_heads * self.head_size + self.num_kv_heads * self.head_size

        if self.quantized and param is self.weight_scale:
            param.narrow(
                0,
                shard_offset,
                shard_size,
            ).copy_(loaded_weight)
            return

        loaded_weight = loaded_weight.chunk(
            self.tp_size,
            self.tp_dim,
        )[self.tp_rank]

        self._copy_loaded_weight(
            param,
            loaded_weight,
            shard_offset,
            shard_size,
        )


class RowParallelLinear(LinearBase):
    """完整输入维线性投影。"""

    quantizable = True

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
        *,
        quantize: bool = True,
    ):
        tp_size = 1
        super().__init__(
            divide(input_size, tp_size),
            output_size,
            bias,
            1,
            quantize=quantize,
        )

    def weight_loader(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
    ):
        if self.quantized and param is self.weight_scale:
            param.copy_(loaded_weight)
            return

        if param.data.ndim == 1:
            param.data.copy_(loaded_weight)
            return

        shard_size = self.weight.size(self.tp_dim)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(
            self.tp_dim,
            start_idx,
            shard_size,
        )
        self._copy_loaded_weight(
            param,
            loaded_weight,
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        if self.quantized:
            x_q, x_scale = _ACTIVATION_QUANT_BY_PLAN[self.execution_plan](x)
            return self._forward_w8a8(
                x_q,
                x_scale,
                out_dtype=x.dtype,
            )

        return F.linear(
            x,
            self.weight,
            self.bias,
        )
