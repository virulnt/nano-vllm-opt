import torch
import torch.nn.functional as F
from torch import nn

from myvllm.layers.quant import fp8_quant_per_token, quant_per_channel, quant_per_token
from myvllm.quant.backend import resolve_linear_backend
from myvllm.quant.scheme import TORCH_WEIGHT_DTYPE, ExecutionPlan

# 未融合路径（producer 没有直接吐出预量化 A8）时，按执行方案选激活量化 kernel——
# W8A8_INT8 与 W8A8_FP8 的权重/GEMM 已经分叉，激活量化如果仍硬调 INT8 版
# quant_per_token，会把 FP8 层的激活错误量化成 int8 传给 FP8 GEMM（dtype 不匹配，
# _validate_quantized_input 会当场报错，但那已经是运行期才发现的错误，应该在这里
# 就用正确的表堵掉）。
_ACTIVATION_QUANT_BY_PLAN = {
    ExecutionPlan.W8A8_INT8: quant_per_token,
    ExecutionPlan.W8A8_FP8: fp8_quant_per_token,
}

# 进程级量化开关，由 ModelRunner 在构造各层之前设置（与 myvllm/engine/kv/backend.py
# 的模块级 backend 开关同一惯例）。
_QUANT_MODE: str | None = None
_W8A8_PRODUCER_FUSION = True
_W8A8_INT8_PRODUCER_BACKEND = "triton"
_W8A8_FP8_PRODUCER_BACKEND = "triton"
_W8A8_INT8_GEMM_BACKEND = "triton"
_W8A8_FP8_GEMM_BACKEND = "auto_probe"

# quant_mode 字符串 -> 执行方案。"int8" 是在线对照路径，"w8a8_int8"/"w8a8_fp8" 是
# 离线 compressed-tensors 产物路径；三者在 GEMM 语义上分别对应
# `myvllm/quant/scheme.py:match_execution_plan` 匹配表的 W8A8_INT8/W8A8_FP8 两行
# （在线 int8 与离线 int8 复用同一执行方案，权重/激活语义
# 逐位相同，区别只在权重来自在线量化还是产物直载）。
_EXECUTION_PLAN_BY_QUANT_MODE: dict[str, ExecutionPlan] = {
    "int8": ExecutionPlan.W8A8_INT8,
    "w8a8_int8": ExecutionPlan.W8A8_INT8,
    "w8a8_fp8": ExecutionPlan.W8A8_FP8,
}


def set_quant_mode(mode: str | None):
    """设置后续构造 Linear 层使用的进程级量化模式。"""
    global _QUANT_MODE
    assert mode in (None, "int8", "w8a8_int8", "w8a8_fp8")
    _QUANT_MODE = mode


def get_quant_mode() -> str | None:
    """返回当前进程中后续 Linear 使用的量化模式。"""
    return _QUANT_MODE


def get_execution_plan() -> ExecutionPlan | None:
    """当前进程级量化模式对应的执行方案。

    供 RMSNorm/SiluAndMul 的 producer fusion（`forward_quantized`）按方案选择
    INT8 还是 FP8 融合量化核，避免在 layernorm.py/activation.py 里重复维护一份
    quant_mode -> ExecutionPlan 的映射。
    """
    return _EXECUTION_PLAN_BY_QUANT_MODE.get(_QUANT_MODE)


def set_w8a8_producer_fusion(enabled: bool) -> None:
    """控制 W8A8 层是否消费上游直接产生的 per-token A8。"""
    global _W8A8_PRODUCER_FUSION
    if type(enabled) is not bool:
        raise TypeError("W8A8 producer fusion 开关必须是 bool")
    _W8A8_PRODUCER_FUSION = enabled


def set_w8a8_int8_producer_backend(backend: str) -> None:
    """设置后续构造 W8A8_INT8 producer-fused 层的显式后端。"""
    global _W8A8_INT8_PRODUCER_BACKEND
    if backend not in ("triton", "cuda"):
        raise ValueError("W8A8 INT8 producer backend 必须是 'triton' 或 'cuda'")
    _W8A8_INT8_PRODUCER_BACKEND = backend


def get_w8a8_int8_producer_backend() -> str:
    """返回构造期捕获的 W8A8_INT8 producer backend。"""
    return _W8A8_INT8_PRODUCER_BACKEND


def set_w8a8_fp8_producer_backend(backend: str) -> None:
    """设置后续构造 W8A8_FP8 producer-fused 层的显式后端。"""
    global _W8A8_FP8_PRODUCER_BACKEND
    if backend not in ("triton", "cuda"):
        raise ValueError("W8A8 FP8 producer backend 必须是 'triton' 或 'cuda'")
    _W8A8_FP8_PRODUCER_BACKEND = backend


def get_w8a8_fp8_producer_backend() -> str:
    """返回构造期捕获的 W8A8_FP8 producer backend。"""
    return _W8A8_FP8_PRODUCER_BACKEND


def set_w8a8_int8_gemm_backend(backend: str) -> None:
    """设置后续构造 W8A8_INT8 层使用的 GEMM 后端（见 myvllm/quant/backend.py）。"""
    global _W8A8_INT8_GEMM_BACKEND
    if backend not in ("triton", "cuda", "cutlass"):
        raise ValueError("W8A8 INT8 GEMM backend 必须是 'triton'、'cuda' 或 'cutlass'")
    _W8A8_INT8_GEMM_BACKEND = backend


def set_w8a8_fp8_gemm_backend(mode: str) -> None:
    """设置后续构造 W8A8_FP8 层使用的 GEMM 后端（见 myvllm/quant/backend.py）。"""
    global _W8A8_FP8_GEMM_BACKEND
    assert mode in ("auto_probe", "scaled_mm", "triton_epilogue", "cutlass", "cuda")
    _W8A8_FP8_GEMM_BACKEND = mode


def divide(numerator, denominator):
    """执行要求整除的维度划分，避免形状被静默截断。"""
    assert numerator % denominator == 0
    return numerator // denominator


class LinearBase(nn.Module):
    """单卡 FP、W8A8 与在线 INT8 线性层的公共存储和执行入口。

    权重遵循 ``[out_features, in_features]``；``forward_quantized`` 只接受上游已经
    生成的 per-token A8，不允许再次动态量化。
    """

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
        # 预量化输入不再携带原始 FP 激活，输出 dtype 必须在模型构造期固定。
        self.output_dtype = torch.get_default_dtype()
        self.quant_mode = _QUANT_MODE if self.quantizable and quantize else None
        # int8 是加载 FP 权重后在线量化的对照路径；w8a8_int8/w8a8_fp8 是正式离线
        # 产物直载路径，两者共享同一张 quant_mode -> ExecutionPlan 表（见模块顶部）。
        self.execution_plan = _EXECUTION_PLAN_BY_QUANT_MODE.get(self.quant_mode)
        self.quantized = self.execution_plan is not None
        self.offline_w8a8 = self.quant_mode in ("w8a8_int8", "w8a8_fp8")
        self.producer_fused = self.offline_w8a8 and _W8A8_PRODUCER_FUSION
        if self.quantized:
            if self.offline_w8a8:
                assert self.tp_size == 1, "compressed-tensors W8A8 当前仅支持 tp=1"
            # 按后端解析，不在模块 import 期硬绑定 kernel：只有真正构造
            # 量化层时才 import 对应 operators 实现；GEMM 后端本身不可用（如显式指定
            # 了未实现的方案组合，见 backend.py）会在这里立即显式报错，不做静默回退。
            self._gemm = resolve_linear_backend(
                self.execution_plan,
                n=output_size,
                k=input_size,
                output_dtype=self.output_dtype,
                fp8_gemm_backend=_W8A8_FP8_GEMM_BACKEND,
                int8_gemm_backend=_W8A8_INT8_GEMM_BACKEND,
            )
            weight_dtype = TORCH_WEIGHT_DTYPE[self.execution_plan]
            self.weight = nn.Parameter(torch.empty(output_size, input_size, dtype=weight_dtype), requires_grad=False)
            scale_dtype = torch.float32 if self.offline_w8a8 else torch.float16
            self.register_buffer("weight_scale", torch.empty(output_size, dtype=scale_dtype))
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
        """复制加载权重；packed offset 始终沿输出维。"""
        target = param.data if output_offset is None else param.data.narrow(0, output_offset, output_size)
        if not self.quantized or loaded_weight.dtype == self.weight.dtype:
            target.copy_(loaded_weight)
            return
        weight, scale = quant_per_channel(loaded_weight)
        target.copy_(weight)
        scale_target = (
            self.weight_scale if output_offset is None else self.weight_scale.narrow(0, output_offset, output_size)
        )
        scale_target.copy_(scale)

    def _validate_quantized_input(self, x_q: torch.Tensor, x_scale: torch.Tensor) -> None:
        if not self.quantized:
            raise RuntimeError("forward_quantized 仅支持 W8A8 Linear")
        expected_dtype = TORCH_WEIGHT_DTYPE[self.execution_plan]
        if x_q.dtype != expected_dtype:
            raise TypeError(f"x_q 必须是 {expected_dtype}，实际为 {x_q.dtype}")
        # 激活 scale 的运行时 ABI 恒为 FP32，与执行方案无关：产物侧 scale dtype
        # 可以是任意浮点，但运行时统一归一化到 FP32，这是我们守的边界。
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
        """四类量化 Linear 共用的 GEMM 与 bias 路径。

        GEMM 后端由 ``self.execution_plan`` 在构造期解析（见 __init__），本方法
        不关心具体是 INT8 还是 FP8 kernel——两条方案共用同一调用约定
        ``(a_q, b_q, a_scale, b_scale, out_dtype) -> Tensor``（backend.py）。
        """
        self._validate_quantized_input(x_q, x_scale)
        if x_q.shape[0] == 0:
            y = torch.empty((0, self.weight.shape[0]), dtype=out_dtype, device=x_q.device)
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

    def forward_quantized(self, x_q: torch.Tensor, x_scale: torch.Tensor) -> torch.Tensor:
        """消费已量化激活；不得再次调用动态 per-token 量化。"""
        return self._forward_w8a8(x_q, x_scale, out_dtype=self.output_dtype)


class ColumnParallelLinear(LinearBase):
    """完整输出维的线性投影。"""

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
        super().__init__(input_size, divide(output_size, tp_size), bias, 0, quantize=quantize)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        if self.quantized and param is self.weight_scale:
            param.copy_(loaded_weight)
            return
        shard_size = self.weight.size(self.tp_dim)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)
        self._copy_loaded_weight(param, loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.quantized:
            x_q, x_scale = _ACTIVATION_QUANT_BY_PLAN[self.execution_plan](x)
            return self._forward_w8a8(x_q, x_scale, out_dtype=x.dtype)
        return F.linear(x, self.weight, self.bias)


class MergedColumnParallelLinear(ColumnParallelLinear):
    """把 gate/up 等多个 column-parallel 投影合并到一个连续权重。

    ``merge_mode`` 只决定 packed 权重怎么执行，不改变模块对外的 ``[M, sum(output_sizes)]`` 输出：

    - ``"merged"``：一次 GEMM。量化路径（CUTLASS / Triton 逐列独立）与 MLP 的 gate_up 用它。
    - ``"segmented"``：逐段 ``torch.mm(x, W_seg.t(), out=y[:, off:off+n])`` 写进同一块预分配输出。
      cuBLAS BF16 对不同 N 会选不同 kernel / 归约顺序（N=12288 vs 8192+4096、N=64 vs 32 在部分 M
      下约一半元素差 1 ULP，经 GDN 512 步 recurrence 放大到 NLL +1.2%），分段 GEMM 与独立
      Linear 逐位一致；``out=`` 的列段视图直接作为 cuBLAS 的 ldc，没有 cat / copy。只支持浮点、
      ``bias=False``、2D 输入的推理用法，其它组合在构造期拒绝，不做 fallback。

    与 ``LinearBase._gemm``（量化 GEMM 的 backend）是两个概念：前者是"几次 GEMM"，后者是"哪个 kernel"。
    """

    def __init__(
        self,
        input_size: int,
        output_sizes: list[int],
        bias: bool = False,
        *,
        quantize: bool = True,
        merge_mode: str = "merged",
    ):
        if merge_mode not in ("merged", "segmented"):
            raise ValueError(f"merge_mode 必须是 'merged' 或 'segmented'，实际 {merge_mode!r}")
        self.output_sizes = output_sizes
        self.merge_mode = merge_mode
        super().__init__(input_size, sum(output_sizes), bias, quantize=quantize)
        if merge_mode == "segmented":
            if self.execution_plan is not None:
                raise ValueError(
                    f"merge_mode='segmented' 只支持浮点权重，执行方案 {self.execution_plan} 请用 'merged'"
                )
            if bias:
                raise ValueError("merge_mode='segmented' 不支持 bias")
            # `torch.mm(out=)` 不记录 autograd；这是推理专用路径，权重在构造期就声明不求导，
            # 而不是等 forward 时报 "out= ... requires grad"。
            self.weight.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.merge_mode == "merged":
            return super().forward(x)
        if x.dim() != 2:
            raise ValueError(f"merge_mode='segmented' 只接受二维 [M, K] 输入，实际 shape={tuple(x.shape)}")
        y = torch.empty((x.shape[0], self.weight.shape[0]), dtype=x.dtype, device=x.device)
        offset = 0
        for size in self.output_sizes:
            torch.mm(x, self.weight[offset : offset + size].t(), out=y[:, offset : offset + size])
            offset += size
        return y

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: int):
        shard_offset = sum(self.output_sizes[:loaded_shard_id]) // self.tp_size
        shard_size = self.output_sizes[loaded_shard_id] // self.tp_size
        if self.quantized and param is self.weight_scale:
            param.narrow(0, shard_offset, shard_size).copy_(loaded_weight)
            return
        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
        self._copy_loaded_weight(param, loaded_weight, shard_offset, shard_size)


class QKVParallelLinear(ColumnParallelLinear):
    """打包 Q/K/V 的单卡线性投影。"""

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
        self.num_heads = divide(total_num_heads, tp_size)
        self.num_kv_heads = divide(total_num_kv_heads, tp_size)
        output_size = (total_num_heads + 2 * total_num_kv_heads) * self.head_size
        super().__init__(hidden_size, output_size, bias, quantize=quantize)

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
        if self.quantized and param is self.weight_scale:
            param.narrow(0, shard_offset, shard_size).copy_(loaded_weight)
            return
        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
        self._copy_loaded_weight(param, loaded_weight, shard_offset, shard_size)


class RowParallelLinear(LinearBase):
    """完整输入维的线性投影。"""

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
        super().__init__(divide(input_size, tp_size), output_size, bias, 1, quantize=quantize)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        if self.quantized and param is self.weight_scale:
            param.copy_(loaded_weight)
            return
        if param.data.ndim == 1:  # bias，不量化
            param.data.copy_(loaded_weight)
            return
        shard_size = self.weight.size(self.tp_dim)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)
        self._copy_loaded_weight(param, loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.quantized:
            x_q, x_scale = _ACTIVATION_QUANT_BY_PLAN[self.execution_plan](x)
            return self._forward_w8a8(x_q, x_scale, out_dtype=x.dtype)
        else:
            y = F.linear(x, self.weight, self.bias)
        return y
