import torch
import torch.nn.functional as F
from torch import nn

from operators.gemm.fp8 import fp8_gemm
from operators.quant import fp8_quant_per_token

_QUANT_MODE: str | None = None
_QUANTIZED_MODULE_NAMES: frozenset[str] = frozenset()
_W8A8_PRODUCER_FUSION = True


def set_quant_mode(mode: str | None):
    """设置后续 Linear 层的量化模式；只接受 compressed-tensors W8A8 执行方案。"""
    global _QUANT_MODE
    if mode not in (None, "w8a8_fp8"):
        raise ValueError(f"quant mode 必须是 None 或 'w8a8_fp8'，实际 {mode!r}")
    _QUANT_MODE = mode


def fp8_enabled() -> bool:
    return _QUANT_MODE == "w8a8_fp8"


def set_quantized_module_names(names) -> None:
    """设置产物实际量化的 Linear checkpoint 全名集合。

    集合来自 QuantArtifactMetadata.quantized_modules；同一量化模式下，不同产物的
    GDN 投影也可能不同，不能从 _QUANT_MODE 推断。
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


class Linear(nn.Module):
    """单卡完整线性投影，按 checkpoint 元数据使用原精度或 W8A8 FP8。"""

    generic = False

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
        *,
        quantize: bool = True,
    ):
        super().__init__()
        self.output_dtype = torch.get_default_dtype()

        self.quantized = quantize and fp8_enabled()
        self.producer_fused = self.quantized and _W8A8_PRODUCER_FUSION

        if self.quantized:
            self.weight = nn.Parameter(
                torch.empty(
                    output_size,
                    input_size,
                    dtype=torch.float8_e4m3fn,
                ),
                requires_grad=False,
            )

            self.register_buffer("weight_scale", torch.empty(output_size, dtype=torch.float32))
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

    def _copy_loaded_weight(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        output_offset: int | None = None,
        output_size: int | None = None,
    ) -> None:
        """复制权重；packed offset 沿输出维。

        量化权重必须来自 compressed-tensors 产物、按运行时 dtype 原样加载：这里不做在线量化，
        dtype 不符说明产物与执行方案不匹配，显式报错。
        """
        if self.quantized and param is self.weight and loaded_weight.dtype != param.dtype:
            raise TypeError(f"W8A8 权重必须以 {param.dtype} 原样加载，实际 {loaded_weight.dtype}；不做在线量化")
        target = param.data if output_offset is None else param.data.narrow(0, output_offset, output_size)
        target.copy_(loaded_weight)

    def _validate_quantized_input(
        self,
        x_q: torch.Tensor,
        x_scale: torch.Tensor,
    ) -> None:
        if not self.quantized:
            raise RuntimeError("forward_quantized 仅支持 W8A8 Linear")

        if x_q.dtype != torch.float8_e4m3fn:
            raise TypeError(f"x_q 必须是 torch.float8_e4m3fn，实际为 {x_q.dtype}")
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
            y = fp8_gemm(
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

    def weight_loader(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
    ):
        if self.quantized and param is self.weight_scale:
            param.copy_(loaded_weight)
            return
        self._copy_loaded_weight(param, loaded_weight)

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        if self.quantized and self.generic:
            from myvllm.generic import w8a8_linear

            y = w8a8_linear(x, self.weight, self.weight_scale)
            return y if self.bias is None else y + self.bias
        if self.quantized:
            x_q, x_scale = fp8_quant_per_token(x)
            return self._forward_w8a8(x_q, x_scale, out_dtype=x.dtype)
        return F.linear(x, self.weight, self.bias)


class MergedLinear(Linear):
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
            if self.quantized:
                raise ValueError("merge_mode='segmented' 只支持浮点权重，FP8 请用 'merged'")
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
        shard_offset = sum(self.output_sizes[:loaded_shard_id])
        shard_size = self.output_sizes[loaded_shard_id]

        if self.quantized and param is self.weight_scale:
            param.narrow(
                0,
                shard_offset,
                shard_size,
            ).copy_(loaded_weight)
            return

        self._copy_loaded_weight(
            param,
            loaded_weight,
            shard_offset,
            shard_size,
        )
