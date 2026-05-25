import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist

from myvllm.kernels.triton_int8_gemm import int8_gemm
from myvllm.kernels.w4a16 import w4a16_gemm
from myvllm.layers.quant import quant_per_token, quant_per_channel

# 量化开关（照搬 attention.py 的模块级后端开关惯例），由 ModelRunner 设置
_QUANT_MODE: str | None = None


def set_quant_mode(mode: str | None):
    global _QUANT_MODE
    assert mode in (None, "int8", "w4a16", "w8a8")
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
        self.quant_mode = _QUANT_MODE if self.quantizable else None
        # int8 是加载 FP 权重后在线量化的对照路径；w8a8 是正式离线产物直载路径。
        self.quantized = self.quant_mode in ("int8", "w8a8")
        self.offline_w8a8 = self.quant_mode == "w8a8"
        self.w4a16 = self.quant_mode == "w4a16"
        if self.quantized:
            if self.offline_w8a8:
                assert self.tp_size == 1, "compressed-tensors W8A8 当前仅支持 tp=1"
            self.weight = nn.Parameter(torch.empty(output_size, input_size, dtype=torch.int8), requires_grad=False)
            scale_dtype = torch.float32 if self.offline_w8a8 else torch.float16
            self.register_buffer("weight_scale", torch.empty(output_size, dtype=scale_dtype))
            self.weight_scale.weight_loader = self.weight_loader
        elif self.quant_mode == "w4a16":
            # GPTQ 原生 layout：沿 K（输入维）每 8 个 int4 LSB-first 打包进一个 int32，
            # 输出维在 dim 1，便于 loader 直接 copy checkpoint 的 qweight/scales，
            # 也让 forward 传给 marlin_gemm 的张量稳定（重排缓存可命中）。
            self.g_size = 128
            assert input_size % 8 == 0 and input_size % self.g_size == 0
            self.weight = nn.Parameter(torch.empty(input_size // 8, output_size, dtype=torch.int32), requires_grad=False)
            # weight_scale 设为 Parameter（非 buffer），使 loader 的 get_parameter 能寻址到它
            self.weight_scale = nn.Parameter(torch.empty(input_size // self.g_size, output_size, dtype=torch.float16), requires_grad=False)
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
        if self.quantized and param is self.weight_scale:
            param.copy_(loaded_weight)
            return
        if self.w4a16:
            # GPTQ 直存：qweight/scales 直接 copy（tp=1 无需分片）；输出维在 dim 1
            assert self.tp_size == 1, "w4a16 暂不支持 TP>1（packed 权重分片未实现）"
            param.data.copy_(loaded_weight)
            return
        shard_size = self.weight.size(self.tp_dim)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)
        if self.quantized:
            if loaded_weight.dtype == torch.int8:
                param.data.copy_(loaded_weight)
                return
            w_q, w_scale = quant_per_channel(loaded_weight)
            param.data.copy_(w_q)
            self.weight_scale.copy_(w_scale)
        else:
            param.data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.w4a16:
            y = w4a16_gemm(x, self.weight, self.weight_scale, self.g_size)
            if self.bias is not None:
                y = y + self.bias
            return y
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
        if self.w4a16:
            # GPTQ 直存：按输出维（dim 1）把该 shard 放进合并权重/scale 的对应区段
            assert self.tp_size == 1, "w4a16 暂不支持 TP>1（packed 权重分片未实现）"
            shard_offset = sum(self.output_sizes[:loaded_shard_id])
            shard_size = self.output_sizes[loaded_shard_id]
            param.data.narrow(1, shard_offset, shard_size).copy_(loaded_weight)
            return
        shard_offset = sum(self.output_sizes[:loaded_shard_id]) // self.tp_size
        shard_size = self.output_sizes[loaded_shard_id] // self.tp_size
        if self.quantized and param is self.weight_scale:
            param.narrow(0, shard_offset, shard_size).copy_(loaded_weight)
            return
        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
        if self.quantized:
            if loaded_weight.dtype == torch.int8:
                param.data.narrow(self.tp_dim, shard_offset, shard_size).copy_(loaded_weight)
                return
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
        if self.w4a16:
            # GPTQ 直存：按输出维（dim 1）把 q/k/v 放进合并 qkv 权重/scale 的对应区段
            assert self.tp_size == 1, "w4a16 暂不支持 TP>1（packed 权重分片未实现）"
            param.data.narrow(1, shard_offset, shard_size).copy_(loaded_weight)
            return
        if self.quantized and param is self.weight_scale:
            param.narrow(0, shard_offset, shard_size).copy_(loaded_weight)
            return
        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
        if self.quantized:
            if loaded_weight.dtype == torch.int8:
                param.data.narrow(self.tp_dim, shard_offset, shard_size).copy_(loaded_weight)
                return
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
        if self.quantized and param is self.weight_scale:
            param.copy_(loaded_weight)
            return
        if param.data.ndim == 1:  # bias，不量化
            param.data.copy_(loaded_weight)
            return
        if self.w4a16:
            # GPTQ 直存：qweight/scales 直接 copy（tp=1 无需沿输入维分片）
            assert self.tp_size == 1, "w4a16 暂不支持 TP>1（packed 权重分片未实现）"
            param.data.copy_(loaded_weight)
            return
        shard_size = self.weight.size(self.tp_dim)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)
        if self.quantized:
            if loaded_weight.dtype == torch.int8:
                param.data.copy_(loaded_weight)
                return
            w_q, w_scale = quant_per_channel(loaded_weight)
            param.data.copy_(w_q)
            self.weight_scale.copy_(w_scale)
        else:
            param.data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.w4a16:
            y = w4a16_gemm(x, self.weight, self.weight_scale, self.g_size)
            if self.bias is not None and self.tp_rank == 0:
                y = y + self.bias
        elif self.quantized:
            x_q, x_scale = quant_per_token(x)
            y = int8_gemm(x_q, self.weight, x_scale, self.weight_scale, out_dtype=x.dtype)
            if self.bias is not None and self.tp_rank == 0:
                y = y + self.bias
        else:
            y = F.linear(x, self.weight, self.bias if self.tp_rank == 0 else None)
        if self.tp_size > 1:
            dist.all_reduce(y)
        return y
