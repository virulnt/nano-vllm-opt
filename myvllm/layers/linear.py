import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist

from myvllm.layers.quant import fp8_quant_per_token, quant_per_token, quant_per_channel
from myvllm.layers.w4a16_triton import w4a16_gemm
from myvllm.quant.backend import resolve_linear_backend
from myvllm.quant.dispatch import record_w8a8_path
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

# 量化开关（照搬 attention.py 的模块级后端开关惯例），由 ModelRunner 设置
_QUANT_MODE: str | None = None
_W8A8_PATH_METRICS: torch.Tensor | None = None
_W8A8_PRODUCER_FUSION = True
_W8A8_INT8_PRODUCER_BACKEND = "triton"
_W8A8_FP8_PRODUCER_BACKEND = "triton"
_W8A8_INT8_GEMM_BACKEND = "triton"
_W8A8_FP8_GEMM_BACKEND = "auto_probe"

# quant_mode 字符串 -> 执行方案。"int8" 是在线对照路径，"w8a8_int8"/"w8a8_fp8" 是
# 离线 compressed-tensors 产物路径；三者在 GEMM 语义上分别对应 §3 匹配表的
# W8A8_INT8/W8A8_FP8 两行（在线 int8 与离线 int8 复用同一执行方案，权重/激活语义
# 逐位相同，区别只在权重来自在线量化还是产物直载）。"w4a16" 不在这张表里，
# 走 LinearBase 里独立的 packed-int4 分支，不经 QuantScheme。
_EXECUTION_PLAN_BY_QUANT_MODE: dict[str, ExecutionPlan] = {
    "int8": ExecutionPlan.W8A8_INT8,
    "w8a8_int8": ExecutionPlan.W8A8_INT8,
    "w8a8_fp8": ExecutionPlan.W8A8_FP8,
}


def set_quant_mode(mode: str | None):
    """设置后续构造 Linear 层使用的进程级量化模式。"""
    global _QUANT_MODE
    assert mode in (None, "int8", "w4a16", "w8a8_int8", "w8a8_fp8")
    _QUANT_MODE = mode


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
        raise ValueError(
            "W8A8 INT8 GEMM backend 必须是 'triton'、'cuda' 或 'cutlass'"
        )
    _W8A8_INT8_GEMM_BACKEND = backend


def get_w8a8_int8_gemm_backend() -> str:
    """返回构造期捕获的 W8A8_INT8 GEMM backend。"""
    return _W8A8_INT8_GEMM_BACKEND


def set_w8a8_fp8_gemm_backend(mode: str) -> None:
    """设置后续构造 W8A8_FP8 层使用的 GEMM 后端（见 myvllm/quant/backend.py）。"""
    global _W8A8_FP8_GEMM_BACKEND
    assert mode in ("auto_probe", "scaled_mm", "triton_epilogue", "cutlass", "cuda")
    _W8A8_FP8_GEMM_BACKEND = mode


def set_w8a8_path_metrics(metrics: torch.Tensor | None) -> None:
    """绑定进程内共享 device 计数器；ModelRunner 生命周期结束时必须清空。"""
    global _W8A8_PATH_METRICS
    if metrics is not None and (
        not metrics.is_cuda
        or metrics.dtype != torch.int64
        or tuple(metrics.shape) != (2, 2)
        or not metrics.is_contiguous()
    ):
        raise ValueError("W8A8 path metrics 必须是 CUDA int64 contiguous [2,2]")
    _W8A8_PATH_METRICS = metrics


def divide(numerator, denominator):
    """执行要求整除的维度划分，避免 TP shard 被静默截断。"""
    assert numerator % denominator == 0
    return numerator // denominator


class LinearBase(nn.Module):
    """FP、W8A8、在线 INT8 与 W4A16 线性层的公共存储和执行入口。

    FP/INT8 权重遵循 ``[out_features, in_features]``；W4A16 保持
    ``[K // 8, N]`` 的 GPTQ packed 布局。具体子类决定 TP 分片维与 collective。
    ``forward_quantized`` 只接受上游已经生成的 per-token A8，不允许再次动态量化。
    """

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
        # 预量化输入不再携带原始 FP 激活，输出 dtype 必须在模型构造期固定。
        self.output_dtype = torch.get_default_dtype()
        self.quant_mode = _QUANT_MODE if self.quantizable else None
        # int8 是加载 FP 权重后在线量化的对照路径；w8a8_int8/w8a8_fp8 是正式离线
        # 产物直载路径，两者共享同一张 quant_mode -> ExecutionPlan 表（见模块顶部）。
        self.execution_plan = _EXECUTION_PLAN_BY_QUANT_MODE.get(self.quant_mode)
        self.quantized = self.execution_plan is not None
        self.offline_w8a8 = self.quant_mode in ("w8a8_int8", "w8a8_fp8")
        self.producer_fused = self.offline_w8a8 and _W8A8_PRODUCER_FUSION
        self.w4a16 = self.quant_mode == "w4a16"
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
        elif self.quant_mode == "w4a16":
            # GPTQ 原生 layout：沿 K（输入维）每 8 个 int4 LSB-first 打包进一个 int32，
            # 输出维在 dim 1，便于 loader 直接 copy checkpoint 的 qweight/scales，
            # 也让 forward 传给 w4a16_gemm 的张量稳定（重排缓存可命中）。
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

    def _validate_quantized_input(
        self, x_q: torch.Tensor, x_scale: torch.Tensor
    ) -> None:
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
            raise ValueError(
                f"x_scale 必须是逐行 [{x_q.shape[0]}]，实际 shape={tuple(x_scale.shape)}"
            )
        if x_q.shape[1] != self.weight.shape[1]:
            raise ValueError(
                f"x_q 的 K={x_q.shape[1]} 与权重 K={self.weight.shape[1]} 不一致"
            )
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
        fused_path: bool,
    ) -> torch.Tensor:
        """四类量化 Linear 共用的 GEMM、bias 与 Row-TP 收敛路径。

        GEMM 后端由 ``self.execution_plan`` 在构造期解析（见 __init__），本方法
        不关心具体是 INT8 还是 FP8 kernel——两条方案共用同一调用约定
        ``(a_q, b_q, a_scale, b_scale, out_dtype) -> Tensor``（backend.py）。
        """
        self._validate_quantized_input(x_q, x_scale)
        record_w8a8_path(
            _W8A8_PATH_METRICS,
            fused=fused_path,
            rows=x_q.shape[0],
        )
        if x_q.shape[0] == 0:
            y = torch.empty(
                (0, self.weight.shape[0]), dtype=out_dtype, device=x_q.device
            )
        else:
            y = self._gemm(
                x_q,
                self.weight,
                x_scale,
                self.weight_scale,
                out_dtype=out_dtype,
            )
        if self.bias is not None and (self.tp_dim != 1 or self.tp_rank == 0):
            y = y + self.bias
        if self.tp_dim == 1 and self.tp_size > 1:
            dist.all_reduce(y)
        return y

    def forward_quantized(
        self, x_q: torch.Tensor, x_scale: torch.Tensor
    ) -> torch.Tensor:
        """消费已量化激活；不得再次调用动态 per-token 量化。"""
        return self._forward_w8a8(
            x_q, x_scale, out_dtype=self.output_dtype, fused_path=True
        )


class ReplicatedLinear(LinearBase):
    """每个 TP rank 都保存完整权重、不执行 collective 的线性层。"""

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
    """沿输出维切分权重；每个 rank 返回自己的输出 shard。"""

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
            if loaded_weight.dtype == self.weight.dtype:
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
            x_q, x_scale = _ACTIVATION_QUANT_BY_PLAN[self.execution_plan](x)
            return self._forward_w8a8(
                x_q, x_scale, out_dtype=x.dtype, fused_path=False
            )
        return F.linear(x, self.weight, self.bias)


class MergedColumnParallelLinear(ColumnParallelLinear):
    """把 gate/up 等多个 column-parallel 投影合并到一个连续权重。"""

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
            if loaded_weight.dtype == self.weight.dtype:
                param.data.narrow(self.tp_dim, shard_offset, shard_size).copy_(loaded_weight)
                return
            w_q, w_scale = quant_per_channel(loaded_weight)
            param.data.narrow(self.tp_dim, shard_offset, shard_size).copy_(w_q)
            self.weight_scale.narrow(0, shard_offset, shard_size).copy_(w_scale)
        else:
            param.data.narrow(self.tp_dim, shard_offset, shard_size).copy_(loaded_weight)


class QKVParallelLinear(ColumnParallelLinear):
    """按本 rank 的 query heads 与 KV heads 打包 Q/K/V 投影。"""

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
            if loaded_weight.dtype == self.weight.dtype:
                param.data.narrow(self.tp_dim, shard_offset, shard_size).copy_(loaded_weight)
                return
            w_q, w_scale = quant_per_channel(loaded_weight)
            param.data.narrow(self.tp_dim, shard_offset, shard_size).copy_(w_q)
            self.weight_scale.narrow(0, shard_offset, shard_size).copy_(w_scale)
        else:
            param.data.narrow(self.tp_dim, shard_offset, shard_size).copy_(loaded_weight)


class RowParallelLinear(LinearBase):
    """沿输入维切分权重，并用 all-reduce 汇总各 rank 的部分输出。"""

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
            if loaded_weight.dtype == self.weight.dtype:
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
            x_q, x_scale = _ACTIVATION_QUANT_BY_PLAN[self.execution_plan](x)
            return self._forward_w8a8(
                x_q, x_scale, out_dtype=x.dtype, fused_path=False
            )
        else:
            y = F.linear(x, self.weight, self.bias if self.tp_rank == 0 else None)
        if self.tp_size > 1:
            dist.all_reduce(y)
        return y
