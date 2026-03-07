import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist

from myvllm.kernels.triton_int8_gemm import int8_gemm
from myvllm.layers.quant import quant_per_token, quant_per_channel

# 量化开关（照搬 attention.py 的模块级后端开关惯例），由 ModelRunner 设置
_QUANT_MODE: str | None = None


def set_quant_mode(mode: str | None):
    global _QUANT_MODE
    assert mode in (None, "int8")
    _QUANT_MODE = mode


def divide(numerator, denominator):
    assert numerator % denominator == 0
    return numerator // denominator


class LinearBase(nn.Module):

    quantizable = False

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
        tp_dim: int | None = None,
    ):
        super().__init__()
        self.tp_dim = tp_dim
        self.tp_rank = dist.get_rank()
        self.tp_size = dist.get_world_size()
        self.quantized = _QUANT_MODE == "int8" and self.quantizable
        if self.quantized:
            self.weight = nn.Parameter(torch.empty(output_size, input_size, dtype=torch.int8), requires_grad=False)
            self.register_buffer("weight_scale", torch.empty(output_size, dtype=torch.float16))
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


class ReplicatedLinear(LinearBase):

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
    ):
        super().__init__(input_size, output_size, bias)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        param.data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


class ColumnParallelLinear(LinearBase):

    quantizable = True

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
    ):
        tp_size = dist.get_world_size()
        super().__init__(input_size, divide(output_size, tp_size), bias, 0)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        shard_size = self.weight.size(self.tp_dim)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)
        if self.quantized:
            w_q, w_scale = quant_per_channel(loaded_weight)
            param.data.copy_(w_q)
            self.weight_scale.copy_(w_scale)
        else:
            param.data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.quantized:
            x_q, x_scale = quant_per_token(x)
            y = int8_gemm(x_q, self.weight, x_scale, self.weight_scale, out_dtype=x.dtype)
            if self.bias is not None:
                y = y + self.bias
            return y
        return F.linear(x, self.weight, self.bias)


class MergedColumnParallelLinear(ColumnParallelLinear):

    def __init__(
        self,
        input_size: int,
        output_sizes: list[int],
        bias: bool = False,
    ):
        self.output_sizes = output_sizes
        super().__init__(input_size, sum(output_sizes), bias)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: int):
        shard_offset = sum(self.output_sizes[:loaded_shard_id]) // self.tp_size
        shard_size = self.output_sizes[loaded_shard_id] // self.tp_size
        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
        if self.quantized:
            w_q, w_scale = quant_per_channel(loaded_weight)
            param.data.narrow(self.tp_dim, shard_offset, shard_size).copy_(w_q)
            self.weight_scale.narrow(0, shard_offset, shard_size).copy_(w_scale)
        else:
            param.data.narrow(self.tp_dim, shard_offset, shard_size).copy_(loaded_weight)


class QKVParallelLinear(ColumnParallelLinear):

    def __init__(
        self,
        hidden_size: int,
        head_size: int,
        total_num_heads: int,
        total_num_kv_heads: int | None = None,
        bias: bool = False,
    ):
        tp_size = dist.get_world_size()
        total_num_kv_heads = total_num_kv_heads or total_num_heads
        self.head_size = head_size
        self.num_heads = divide(total_num_heads, tp_size)
        self.num_kv_heads = divide(total_num_kv_heads, tp_size)
        output_size = (total_num_heads + 2 * total_num_kv_heads) * self.head_size
        super().__init__(hidden_size, output_size, bias)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: str):
        assert loaded_shard_id in ["q", "k", "v"]
        if loaded_shard_id == "q":
            shard_size = self.num_heads * self.head_size
            shard_offset = 0
        elif loaded_shard_id == "k":
            shard_size = self.num_kv_heads * self.head_size
            shard_offset = self.num_heads * self.head_size
        else:
            shard_size = self.num_kv_heads * self.head_size
            shard_offset = self.num_heads * self.head_size + self.num_kv_heads * self.head_size
        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
        if self.quantized:
            w_q, w_scale = quant_per_channel(loaded_weight)
            param.data.narrow(self.tp_dim, shard_offset, shard_size).copy_(w_q)
            self.weight_scale.narrow(0, shard_offset, shard_size).copy_(w_scale)
        else:
            param.data.narrow(self.tp_dim, shard_offset, shard_size).copy_(loaded_weight)


class RowParallelLinear(LinearBase):

    quantizable = True

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
    ):
        tp_size = dist.get_world_size()
        super().__init__(divide(input_size, tp_size), output_size, bias, 1)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        if param.data.ndim == 1:  # bias，不量化
            param.data.copy_(loaded_weight)
            return
        shard_size = self.weight.size(self.tp_dim)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)
        if self.quantized:
            w_q, w_scale = quant_per_channel(loaded_weight)
            param.data.copy_(w_q)
            self.weight_scale.copy_(w_scale)
        else:
            param.data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.quantized:
            x_q, x_scale = quant_per_token(x)
            y = int8_gemm(x_q, self.weight, x_scale, self.weight_scale, out_dtype=x.dtype)
            if self.bias is not None and self.tp_rank == 0:
                y = y + self.bias
        else:
            y = F.linear(x, self.weight, self.bias if self.tp_rank == 0 else None)
        if self.tp_size > 1:
            dist.all_reduce(y)
        return y
