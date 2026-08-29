"""Qwen3.5 hybrid（full attention + GDN）text backbone，支持 BF16 与 W8A8 FP8 producer fusion。"""

from typing import ClassVar

import torch
import torch.nn.functional as F
from torch import nn
from transformers import Qwen3_5TextConfig

from myvllm.layers.activation import SiluAndMul
from myvllm.layers.attention import Attention
from myvllm.layers.embed_head import ParallelLMHead, VocabParallelEmbedding
from myvllm.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
    get_execution_plan,
    get_quant_mode,
    get_w8a8_fp8_producer_backend,
)
from myvllm.layers.quant import fp8_quant_per_token
from myvllm.layers.rotary_embedding import get_rope
from myvllm.quant.scheme import ExecutionPlan
from myvllm.utils.context import get_context


def _fla_gated_delta_rule(decode: bool, *args, **kwargs):
    """调用显式要求的 FLA GDN kernel；缺依赖时禁止退回 PyTorch recurrence。"""
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
    except ImportError as exc:
        raise ImportError(
            "Qwen3.5 GDN 需要 flash-linear-attention；请安装项目锁定的 CUDA extra"
        ) from exc
    impl = fused_recurrent_gated_delta_rule if decode else chunk_gated_delta_rule
    return impl(*args, **kwargs)


class Qwen3_5RMSNorm(nn.Module):
    """Qwen3.5 的 1-centered RMSNorm；checkpoint 权重以零为中心。

    ``forward`` 传 ``residual`` 时先做 FP32 residual add 再归一化，并返回舍回模型 dtype 的新 residual
    （与 ``hidden + mixer_out`` 的 BF16 加法逐位相同：两者都是 FP32 相加后一次舍入）；归一化读的是
    未舍入的 FP32 和，与 ``layers.layernorm.RMSNorm`` 及 producer kernel 同口径。
    ``forward_quantized`` 是 W8A8 FP8 的 producer 入口：同一 kernel 里完成 residual add、归一化、
    ``(1 + w)`` 与 per-token FP8 量化，喂给下游 ``forward_quantized`` 的 GEMM。
    """

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        # 与 layers.layernorm.RMSNorm 同一模式：构造期捕获执行方案与 producer backend，
        # forward_quantized 不重读 ModelRunner 已重置的进程级状态。
        self.execution_plan = get_execution_plan()
        self.fp8_producer_backend = (
            get_w8a8_fp8_producer_backend() if self.execution_plan is ExecutionPlan.W8A8_FP8 else None
        )

    def forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        x_f32 = x.float()
        if residual is not None:
            x_f32 = x_f32 + residual.float()
            residual = x_f32.to(x.dtype)
        output = x_f32 * torch.rsqrt(x_f32.pow(2).mean(-1, keepdim=True) + self.eps)
        output = (output * (1.0 + self.weight.float())).to(x.dtype)
        return output if residual is None else (output, residual)

    def forward_quantized(
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """直接产生 per-token FP8 A8；有 residual 时同时返回更新后的 residual。

        数值口径与 ``forward`` 相同：FP32 相加、FP32 归一化、``(1 + float(w))`` 在 FP32 里算、舍回
        模型 dtype 后再取 absmax 量化——与 ``fp8_quant_per_token(forward(x))`` 只差归约顺序。
        """
        if self.execution_plan is not ExecutionPlan.W8A8_FP8:
            raise RuntimeError(
                f"Qwen3_5RMSNorm.forward_quantized 只支持 W8A8_FP8，构造期执行方案为 {self.execution_plan!r}"
            )
        if self.fp8_producer_backend == "cuda":
            from operators.quant.cuda import rmsnorm_quantized_fp8
        elif self.fp8_producer_backend == "triton":
            from operators.quant.triton import rmsnorm_quantized_fp8
        else:
            raise ValueError(f"未知 fused RMSNorm producer backend: {self.fp8_producer_backend!r}")
        return rmsnorm_quantized_fp8(x, self.weight, self.eps, residual, weight_offset=1.0)


class Qwen3_5RMSNormGated(nn.Module):
    """GDN 输出的 per-value-head RMSNorm + SiLU gate。"""

    def __init__(self, head_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(head_dim))
        # 与通用 RMSNorm producer 一致，构造期捕获执行方案；ModelRunner 构造模型后会
        # 重置进程级 quant mode，forward 时再读取会丢失真实 dispatch。
        self.execution_plan = get_execution_plan()
        self.fp8_producer_backend = (
            get_w8a8_fp8_producer_backend() if self.execution_plan is ExecutionPlan.W8A8_FP8 else None
        )
        self.fp8_quantized_output = (
            self.execution_plan is ExecutionPlan.W8A8_FP8 and self.fp8_producer_backend == "cuda"
        )

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        normalized = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        normalized = self.weight * normalized.to(x.dtype)
        return (normalized * F.silu(gate.float())).to(x.dtype)

    def forward_quantized(self, x: torch.Tensor, gate: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """对 ``[M, H, K]`` 直接产生供 GDN out_proj 消费的 per-token FP8 A8。"""
        assert self.fp8_quantized_output, (
            "Qwen3.5 GDN forward_quantized 仅支持构造期选择 W8A8_FP8 CUDA producer backend"
        )
        from operators.recurrent.gdn.cuda import gated_rmsnorm_quantized_fp8

        return gated_rmsnorm_quantized_fp8(x, gate, self.weight, self.eps)


class Qwen3_5Attention(nn.Module):
    """8 个 full-attention layer 使用的 gated GQA + partial RoPE。"""

    def __init__(self, config: Qwen3_5TextConfig) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5

        # q_proj 的后半部分是 attention output gate，不属于 attention query。
        self.q_proj = ColumnParallelLinear(config.hidden_size, self.q_size * 2, bias=config.attention_bias)
        self.k_proj = ColumnParallelLinear(config.hidden_size, self.kv_size, bias=config.attention_bias)
        self.v_proj = ColumnParallelLinear(config.hidden_size, self.kv_size, bias=config.attention_bias)
        self.o_proj = RowParallelLinear(self.q_size, config.hidden_size, bias=config.attention_bias)
        # 与 GDN 一样在构造期捕获配置，forward 不重读 ModelRunner 已重置的全局状态。
        self.attention_fp8_fused = (
            self.o_proj.producer_fused
            and self.o_proj.execution_plan is ExecutionPlan.W8A8_FP8
            and get_w8a8_fp8_producer_backend() == "cuda"
        )
        self.q_norm = Qwen3_5RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = Qwen3_5RMSNorm(self.head_dim, config.rms_norm_eps)

        rope = config.rope_parameters
        rotary_dim = int(self.head_dim * rope.get("partial_rotary_factor", 1.0))
        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=rotary_dim,
            max_position=config.max_position_embeddings,
            base=rope["rope_theta"],
        )
        self.attn = Attention(self.num_heads, self.head_dim, self.scaling, self.num_kv_heads)
        # 三个输入投影能否共同消费 input_layernorm producer 出的一份 A8：与 GDN 的
        # decode_shared_fp8_quant 同一判据（同为 W8A8_FP8 producer-fused）。
        self.input_fp8_fused = all(
            proj.producer_fused and proj.execution_plan is ExecutionPlan.W8A8_FP8
            for proj in (self.q_proj, self.k_proj, self.v_proj)
        )

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        return self._forward_projected(
            positions, self.q_proj(hidden_states), self.k_proj(hidden_states), self.v_proj(hidden_states)
        )

    def forward_quantized(self, positions: torch.Tensor, x_q: torch.Tensor, x_scale: torch.Tensor) -> torch.Tensor:
        """消费 input_layernorm producer 出的 ``(x_q, x_scale)``，三个投影共享同一份 A8。"""
        if not self.input_fp8_fused:
            raise RuntimeError("Qwen3_5Attention.forward_quantized 要求 q/k/v_proj 同为 W8A8_FP8 producer-fused")
        return self._forward_projected(
            positions,
            self.q_proj.forward_quantized(x_q, x_scale),
            self.k_proj.forward_quantized(x_q, x_scale),
            self.v_proj.forward_quantized(x_q, x_scale),
        )

    def _forward_projected(
        self, positions: torch.Tensor, q_and_gate: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        query, gate = q_and_gate.view(-1, self.num_heads, self.head_dim * 2).chunk(2, dim=-1)
        key = k.view(-1, self.num_kv_heads, self.head_dim)
        value = v.view(-1, self.num_kv_heads, self.head_dim)
        query = self.q_norm(query)
        key = self.k_norm(key)
        query, key = self.rotary_emb(positions, query, key)
        output = self.attn(query, key, value).view(-1, self.num_heads, self.head_dim)
        return self._project_output(output, gate)

    def _project_output(self, output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """消费 attention readout，融合时保留 gate 的 Q/G split stride，避免展平拷贝。"""
        if self.attention_fp8_fused:
            from operators.quant.cuda import attention_gate_quantized_fp8

            output_q, output_scale = attention_gate_quantized_fp8(output, gate)
            return self.o_proj.forward_quantized(output_q.flatten(1), output_scale)
        output = output.flatten(1) * torch.sigmoid(gate.flatten(1))
        return self.o_proj(output)


def _resolve_in_proj_merge_mode(quantize: bool) -> str:
    """按执行方案决定 GDN 输入投影是一次 GEMM 还是分段 GEMM（`MergedColumnParallelLinear.merge_mode`）。

    逻辑 packing 与物理融合分开：模块永远输出完整的 ``[q|k|v|z]`` / ``[b|a]``，这里只决定 backend。

    - ``W8A8_FP8``：CUTLASS 逐列独立，合并 GEMM 与独立 GEMM 逐位一致（qkvz pilot 实测）→ merged。
    - ``W8A8_INT8``（在线 int8 对照）：triton / cuda / cutlass 三个 INT8 backend 的合并与分段结果在
      M∈[1, 2048] 逐位一致（2026-09-16 oracle，tests 常驻）→ merged。
    - 浮点（RedHatAI INT8 产物的 BF16 GDN 投影、纯 BF16）：cuBLAS 对 N=12288 / N=64 与独立 N 在部分
      M 下选不同 kernel，约一半元素差 1 ULP，经 512 步 recurrence 放大到 NLL +1.2% → segmented。

    按 ``quantized`` bool 猜会把在线 int8 一并纳入未验证的语义，因此显式按 plan 枚举；
    未列出的方案直接报错，不做 fallback。
    """
    plan = get_execution_plan() if quantize else None
    if plan is None:
        return "segmented"
    if plan in (ExecutionPlan.W8A8_FP8, ExecutionPlan.W8A8_INT8):
        return "merged"
    raise NotImplementedError(f"GDN 输入投影没有为执行方案 {plan} 定义 merge_mode")


class Qwen3_5GatedDeltaNet(nn.Module):
    """FLA Gated DeltaNet over packed token-major sequences.

    ``conv_state_cache`` has layout ``(capacity, conv_dim, kernel)`` in model
    dtype; ``recurrent_state_cache`` is ``(capacity, value_heads, key_dim,
    value_dim)`` FP32. ModelRunner binds one layer slice after warmup.
    """

    def __init__(self, config: Qwen3_5TextConfig) -> None:
        super().__init__()
        self.num_key_heads = config.linear_num_key_heads
        self.num_value_heads = config.linear_num_value_heads
        self.key_head_dim = config.linear_key_head_dim
        self.value_head_dim = config.linear_value_head_dim
        self.key_dim = self.num_key_heads * self.key_head_dim
        self.value_dim = self.num_value_heads * self.value_head_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv_kernel_size = config.linear_conv_kernel_dim

        # RedHatAI INT8 工件把全部 linear-attention projections 留为 BF16；Shashwat42
        # FP8_DYNAMIC 工件则量化这五类 Linear。构造布局必须逐产物血缘匹配，不能把
        # FP8 的 in_proj 权重当成普通浮点权重加载。
        quantize_gdn_projections = get_quant_mode() != "w8a8_int8"
        # 输入投影收口为两个 logical packed projection（与 vLLM 的 in_proj_qkvz / in_proj_ba 同构）：
        # 输出列固定为 ``[q | k | v | z]`` 与 ``[b | a]``；checkpoint 里仍是四份独立权重，由
        # packed_modules_mapping 拼接。物理上是一次还是多次 GEMM 由 merge_mode 按执行方案决定，
        # 见 _resolve_in_proj_merge_mode。
        in_proj_merge_mode = _resolve_in_proj_merge_mode(quantize_gdn_projections)
        self.in_proj_qkvz = MergedColumnParallelLinear(
            config.hidden_size,
            [self.conv_dim, self.value_dim],
            bias=False,
            quantize=quantize_gdn_projections,
            merge_mode=in_proj_merge_mode,
        )
        self.in_proj_ba = MergedColumnParallelLinear(
            config.hidden_size,
            [self.num_value_heads, self.num_value_heads],
            bias=False,
            quantize=quantize_gdn_projections,
            merge_mode=in_proj_merge_mode,
        )
        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            self.conv_kernel_size,
            groups=self.conv_dim,
            bias=False,
        )
        self.dt_bias = nn.Parameter(torch.ones(self.num_value_heads))
        self.A_log = nn.Parameter(torch.empty(self.num_value_heads, dtype=torch.float32))
        self.norm = Qwen3_5RMSNormGated(self.value_head_dim, config.rms_norm_eps)
        self.out_proj = RowParallelLinear(
            self.value_dim, config.hidden_size, bias=False, quantize=quantize_gdn_projections
        )
        # GDN kernel 只实现 CUDA FP8 producer；Triton producer、关闭 fusion 及非 FP8 模式
        # 保持 norm 后由 Linear 自行量化的既有路径，不能暗中换 backend。
        self.gdn_fp8_fused = (
            self.out_proj.producer_fused
            and self.out_proj.execution_plan is ExecutionPlan.W8A8_FP8
            and self.norm.fp8_quantized_output
        )

        # 空张量表示 warmup/no-cache；正式请求前由 hybrid state layout 绑定。
        self.conv_state_cache = torch.tensor([])
        self.recurrent_state_cache = torch.tensor([])
        # decode frontend 的执行路径在构造期定死，forward 不读进程级临时状态。
        # ModelRunner 在 warmup 前用 set_gdn_decode_frontend_backend 显式改写。
        self.decode_frontend_backend = "unfused"
        # decode core 同理：构造期定死为 FLA 参考路径，set_gdn_decode_core_backend 改写。
        self.decode_core_backend = "fla"
        # prefill / 混批的 causal conv 前端：构造期定死为逐序列 torch 路径（对照），
        # set_gdn_prefill_conv_backend 改写为 FLA packed kernel。
        self.prefill_conv_backend = "torch"
        # 两个输入投影是否共享一次 per-token FP8 量化（G0）：只由构造期的执行方案决定，forward
        # 不再读进程级 quant mode（ModelRunner 在构造后会把它重置）。名字里的 decode 是历史沿革——
        # 现在 prefill / FLA decode / CUDA decode 三条路径都经 `_input_projections` 共享同一份 A8，
        # benchmark harness 按此属性名做对照臂开关，故不改名。
        self.decode_shared_fp8_quant = self._resolve_decode_shared_fp8_quant()
        # 同一判据的不可变副本：decoder layer 据此决定是否把 input_layernorm producer 的 A8 直接喂给本层
        # （`forward_quantized`）；harness 翻 decode_shared_fp8_quant 做对照时不影响它。
        self.input_fp8_fused = self.decode_shared_fp8_quant

    @property
    def _decode_input_projection_modules(self) -> tuple[tuple[str, ColumnParallelLinear], ...]:
        return (
            ("in_proj_qkvz", self.in_proj_qkvz),
            ("in_proj_ba", self.in_proj_ba),
        )

    def _resolve_decode_shared_fp8_quant(self) -> bool:
        """判定两个输入投影能否共享一份 FP8 A8。

        条件：两个投影同为 W8A8_FP8、同一 output dtype。全部浮点（RedHatAI INT8 产物的 GDN 投影）
        或全部 INT8（在线 int8 对照）走原路径、逐 Linear 自行量化；部分量化的混合状态既不是任何
        产物血缘，也无法用一份 A8 喂给所有 GEMM，直接报错而不是静默退回原路径。

        Raises:
            RuntimeError: 两个投影的执行方案或 output dtype 不一致。
        """
        modules = self._decode_input_projection_modules
        plans = {name: module.execution_plan for name, module in modules}
        if len(set(plans.values())) != 1:
            raise RuntimeError(f"GDN 输入投影执行方案不一致，无法决定共享量化: {plans}")
        plan = next(iter(plans.values()))
        if plan is not ExecutionPlan.W8A8_FP8:
            return False
        output_dtypes = {name: module.output_dtype for name, module in modules}
        if len(set(output_dtypes.values())) != 1:
            raise RuntimeError(f"GDN 输入投影 output dtype 不一致: {output_dtypes}")
        return True

    def _input_projections(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """两个输入投影 ``(qkvz, ba)``，prefill / FLA decode / CUDA decode 共用的唯一入口。

        FP8 分支只量化一次 `hidden_states`，再经 `forward_quantized` 喂给两个 GEMM——与逐 Linear
        `forward(x)` 走的是同一量化 kernel、同一 GEMM、同一 out dtype，输出逐位相同。三条路径都从
        这里取投影，FLA 参考路径与 CUDA core 的性能对比才不会混入共享量化本身的差异。
        `forward_quantized` 按构造期 `output_dtype` 出结果，而 `forward(x)` 按 `x.dtype`；两者只有
        在 hidden dtype 等于构造期 dtype 时才是同一函数，这里显式核对而不是假定。
        浮点与在线 INT8 走各自 Linear 的 forward（segmented / merged 由构造期 merge_mode 决定）。
        """
        if not self.decode_shared_fp8_quant:
            return self.in_proj_qkvz(hidden_states), self.in_proj_ba(hidden_states)
        output_dtype = self.in_proj_qkvz.output_dtype
        if hidden_states.dtype != output_dtype:
            raise RuntimeError(
                f"GDN 共享 FP8 量化要求 hidden dtype 等于投影 output dtype {output_dtype}，实际 {hidden_states.dtype}"
            )
        x_q, x_scale = fp8_quant_per_token(hidden_states)
        return (
            self.in_proj_qkvz.forward_quantized(x_q, x_scale),
            self.in_proj_ba.forward_quantized(x_q, x_scale),
        )

    def _split_qkvz(self, qkvz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """把 ``[T, C + value_dim]`` 拆成 ``(qkv [T, C], z [T, HV, V])``，都是行步长为 C + value_dim 的视图。

        不做 contiguous：conv / decode core 入口接受行步长，`gated_rmsnorm_quant` 只要求最后维连续。
        z 直接 view 成 ``[T, HV, V]``——strided 二维切片不能 view 成 ``[-1, V]``，而 norm 的 gate 本来
        就按 3D 消费。
        """
        projected_qkv, z = qkvz.split((self.conv_dim, self.value_dim), dim=-1)
        return projected_qkv, z.view(-1, self.num_value_heads, self.value_head_dim)

    def _causal_conv(self, mixed_qkv: torch.Tensor) -> torch.Tensor:
        context = get_context()
        lengths = context.query_lengths or (mixed_qkv.shape[0],)
        if sum(lengths) != mixed_qkv.shape[0]:
            raise ValueError(f"GDN query_lengths 覆盖 {sum(lengths)}/{mixed_qkv.shape[0]} 个 token")
        has_cache = self.conv_state_cache.numel() > 0
        if has_cache:
            if context.state_slots is None or context.state_slots.numel() != len(lengths):
                raise RuntimeError("GDN state cache 已绑定，但 Context.state_slots 与序列数不一致")
            states = self.conv_state_cache.index_select(0, context.state_slots)
        else:
            states = None
        if self.prefill_conv_backend == "fla":
            return self._fla_causal_conv(mixed_qkv, states, context)
        if self.prefill_conv_backend != "torch":
            raise RuntimeError(f"未知 GDN prefill conv backend {self.prefill_conv_backend!r}")
        if states is None:
            states = mixed_qkv.new_zeros((len(lengths), self.conv_dim, self.conv_kernel_size))

        outputs = []
        next_states = []
        offset = 0
        for index, length in enumerate(lengths):
            current = mixed_qkv[offset : offset + length].transpose(0, 1)
            history_and_current = torch.cat((states[index], current), dim=-1)
            # valid depthwise convolution 的第 0 行只覆盖旧 history；从第 1 行起
            # 才依次对应本轮 token，避免 packed sequences 在卷积窗口内串扰。
            convolved = F.conv1d(history_and_current.unsqueeze(0), self.conv1d.weight, groups=self.conv_dim)
            outputs.append(F.silu(convolved[0, :, 1:].transpose(0, 1)))
            next_states.append(history_and_current[:, -self.conv_kernel_size :])
            offset += length
        if has_cache:
            self.conv_state_cache.index_copy_(0, context.state_slots, torch.stack(next_states))
        return torch.cat(outputs, dim=0)

    def _fla_causal_conv(self, mixed_qkv: torch.Tensor, states: torch.Tensor | None, context) -> torch.Tensor:
        """FLA `causal_conv1d`：packed ``cu_seqlens`` 一次算完所有序列的 conv + SiLU，initial / final
        state 按 ``[N, C, W]`` 一次进出。

        语义与 torch 路径相同：输出第 t 行用 ``state[1:]`` 与本轮 token 组成的窗口，final state 是
        ``cat(state, x)`` 的最后 W 列（conv state 逐位一致）。数值上 FLA 在 FP32 内做完累加与 SiLU 只舍一次
        BF16，torch 路径在 SiLU 前多一次 BF16 中间舍入；对 FP64 oracle 前者 ≤ 1 步、后者 ≤ 3 步。
        ``mixed_qkv`` 可以是 in_proj_qkvz 的行步长视图，kernel 按 stride 读；输出新分配、contiguous。
        """
        try:
            from fla.modules.convolution import causal_conv1d
        except ImportError as exc:
            raise ImportError("gdn_prefill_conv_backend='fla' 需要 flash-linear-attention") from exc
        if context.cu_seqlens_q is None:
            raise RuntimeError("FLA causal conv 需要 packed cu_seqlens_q")
        output, final_state = causal_conv1d(
            mixed_qkv.unsqueeze(0),
            self.conv1d.weight.squeeze(1),
            None,
            initial_state=states,
            output_final_state=states is not None,
            activation="silu",
            cu_seqlens=context.cu_seqlens_q,
        )
        if states is not None:
            self.conv_state_cache.index_copy_(0, context.state_slots, final_state)
        return output.squeeze(0)

    def _cuda_decode_frontend(self, projected_qkv: torch.Tensor, context) -> tuple:
        """decode 专用 CUDA frontend：按 slot 原地更新 conv state 并直接给出连续 grouped Q/K/V。

        只在合法的 cached decode 上调用。缺 cache 或 metadata 不一致时显式报错——临时分配一份
        零 history 会让这一步算出与真实历史无关的 QKV，并把它写进 pool，比直接失败更难发现。
        """
        from operators.recurrent.gdn.cuda import causal_conv_update_qkv

        if self.conv_state_cache.numel() == 0:
            raise RuntimeError("gdn_decode_frontend_backend='cuda' 需要已绑定的 GDN conv state cache")
        lengths = context.query_lengths
        if lengths is None or any(length != 1 for length in lengths):
            raise RuntimeError(f"CUDA GDN decode frontend 要求每条序列恰好 1 个 query token，实际 {lengths}")
        if len(lengths) != projected_qkv.shape[0]:
            raise RuntimeError(
                f"GDN query_lengths 覆盖 {len(lengths)} 条序列，projected token 数为 {projected_qkv.shape[0]}"
            )
        if context.state_slots is None or context.state_slots.numel() != len(lengths):
            raise RuntimeError("GDN state cache 已绑定，但 Context.state_slots 与序列数不一致")
        # conv1d.weight 是 [C, 1, W]；squeeze 只是视图，仍然连续，不产生拷贝。
        return causal_conv_update_qkv(
            projected_qkv,
            self.conv_state_cache,
            self.conv1d.weight.squeeze(1),
            context.state_slots,
            num_key_heads=self.num_key_heads,
            head_dim=self.key_head_dim,
        )

    def _cuda_decode_core(self, qkvz: torch.Tensor, ba: torch.Tensor, context) -> torch.Tensor:
        """decode 专用 CUDA core：packed conv 原地更新 → 直接寻址 pool 的 recurrence → 既有 producer。

        输入是已算好的投影 ``(qkvz, ba)``（`forward` / `forward_quantized` 各自负责）。校验与
        `_cuda_decode_frontend` 相同；recurrent cache 未绑定同样显式报错——core 直接写 pool，没有
        batch-local state 可以临时替代。
        """
        from operators.recurrent.gdn.cuda import causal_conv_update_packed, gdn_decode_core_packed

        # preflight 已拒绝 frontend≠cuda 的组合；这里再守一次，绕过 Config 的 harness 不会静默换 conv 路径。
        if self.decode_frontend_backend != "cuda":
            raise RuntimeError(
                f"decode_core_backend='cuda' 要求 decode_frontend_backend='cuda'，实际 {self.decode_frontend_backend!r}"
            )
        if self.conv_state_cache.numel() == 0 or self.recurrent_state_cache.numel() == 0:
            raise RuntimeError("gdn_decode_core_backend='cuda' 需要已绑定的 GDN conv/recurrent state cache")
        lengths = context.query_lengths
        if lengths is None or any(length != 1 for length in lengths):
            raise RuntimeError(f"CUDA GDN decode core 要求每条序列恰好 1 个 query token，实际 {lengths}")
        if len(lengths) != qkvz.shape[0]:
            raise RuntimeError(f"GDN query_lengths 覆盖 {len(lengths)} 条序列，hidden token 数为 {qkvz.shape[0]}")
        if context.state_slots is None or context.state_slots.numel() != len(lengths):
            raise RuntimeError("GDN state cache 已绑定，但 Context.state_slots 与序列数不一致")
        projected_qkv, z = self._split_qkvz(qkvz)
        # 原地 conv：strided 视图时 SiLU 结果写回 qkvz 的前 C 列，core 再按同一行步长读。
        mixed_qkv = causal_conv_update_packed(
            projected_qkv, self.conv_state_cache, self.conv1d.weight.squeeze(1), context.state_slots
        )
        core_out = gdn_decode_core_packed(
            mixed_qkv,
            ba,
            self.A_log,
            self.dt_bias,
            self.recurrent_state_cache,
            context.state_slots,
            num_key_heads=self.num_key_heads,
            head_dim=self.key_head_dim,
        )
        return self._project_output(core_out, z)

    def _unfused_frontend(self, projected_qkv: torch.Tensor) -> tuple:
        """既有 PyTorch frontend：逐序列 conv/SiLU，再把 Q/K 显式复制到 value head 数。"""
        mixed_qkv = self._causal_conv(projected_qkv)
        query, key, value = mixed_qkv.split((self.key_dim, self.key_dim, self.value_dim), dim=-1)
        repeats = self.num_value_heads // self.num_key_heads
        return (
            query.view(1, -1, self.num_key_heads, self.key_head_dim).repeat_interleave(repeats, dim=2),
            key.view(1, -1, self.num_key_heads, self.key_head_dim).repeat_interleave(repeats, dim=2),
            value.view(1, -1, self.num_value_heads, self.value_head_dim),
        )

    def _project_output(self, output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """按构造期 dispatch 将 per-head GDN 输出投影回 hidden size。"""
        output = output.view(-1, self.num_value_heads, self.value_head_dim)
        gate = gate.view(-1, self.num_value_heads, self.value_head_dim)
        if self.gdn_fp8_fused:
            output_q, output_scale = self.norm.forward_quantized(output, gate)
            return self.out_proj.forward_quantized(output_q.flatten(1), output_scale)
        output = self.norm(output, gate)
        return self.out_proj(output.flatten(1))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        qkvz, ba = self._input_projections(hidden_states)
        return self._forward_projected(qkvz, ba)

    def forward_quantized(self, x_q: torch.Tensor, x_scale: torch.Tensor) -> torch.Tensor:
        """消费 input_layernorm producer 出的 ``(x_q, x_scale)``：两个输入投影直接吃这份 A8，本层不再量化。"""
        if not self.input_fp8_fused:
            raise RuntimeError("Qwen3_5GatedDeltaNet.forward_quantized 要求两个输入投影同为 W8A8_FP8")
        return self._forward_projected(
            self.in_proj_qkvz.forward_quantized(x_q, x_scale), self.in_proj_ba.forward_quantized(x_q, x_scale)
        )

    def _forward_projected(self, qkvz: torch.Tensor, ba: torch.Tensor) -> torch.Tensor:
        context = get_context()
        if context.cu_seqlens_q is None:
            raise RuntimeError("Qwen3.5 GDN 需要 packed sequence cu_seqlens_q")

        if self.decode_core_backend == "cuda" and not context.is_prefill:
            # core 隐含 cuda frontend（preflight 已拒绝其它组合）。prefill / 混批仍走下面的既有路径。
            return self._cuda_decode_core(qkvz, ba, context)
        projected_qkv, z = self._split_qkvz(qkvz)
        # prefill、chunked prefill、prefix hit 与混批的 is_prefill=True 一律走既有路径；
        # CUDA frontend 只覆盖每序列恰好 1 个 query token 的 cached decode。
        if self.decode_frontend_backend == "cuda" and not context.is_prefill:
            query, key, value = self._cuda_decode_frontend(projected_qkv, context)
        else:
            query, key, value = self._unfused_frontend(projected_qkv)
        # [b | a] 按列切开：FP8 CUTLASS 逐列独立、浮点 segmented 与独立 GEMM 逐位一致，
        # sigmoid / softplus 的 dtype 与舍入顺序与独立投影时相同。
        b, a = ba.split(self.num_value_heads, dim=-1)
        beta = b.sigmoid().view(1, -1, self.num_value_heads)
        gate = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        gate = gate.view(1, -1, self.num_value_heads)

        has_cache = self.recurrent_state_cache.numel() > 0
        initial_state = (
            self.recurrent_state_cache.index_select(0, context.state_slots) if has_cache else None
        )
        output, final_state = _fla_gated_delta_rule(
            not context.is_prefill,
            query,
            key,
            value,
            g=gate,
            beta=beta,
            initial_state=initial_state,
            output_final_state=has_cache,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=context.cu_seqlens_q,
        )
        if has_cache:
            self.recurrent_state_cache.index_copy_(0, context.state_slots, final_state.float())
        return self._project_output(output, z)


class Qwen3_5MLP(nn.Module):
    def __init__(self, config: Qwen3_5TextConfig) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            config.hidden_size, [config.intermediate_size, config.intermediate_size], bias=False
        )
        self.down_proj = RowParallelLinear(config.intermediate_size, config.hidden_size, bias=False)
        self.act_fn = SiluAndMul()
        # 与 Qwen3MLP 同一判据：gate_up / down 同为 W8A8_FP8 producer-fused 时，post_attention_layernorm
        # producer 的 A8 直接喂 gate_up，SiLU·mul 也用 producer 直接出 down_proj 的 A8。
        self.input_fp8_fused = all(
            proj.producer_fused and proj.execution_plan is ExecutionPlan.W8A8_FP8
            for proj in (self.gate_up_proj, self.down_proj)
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_up_proj(hidden_states)))

    def forward_quantized(self, x_q: torch.Tensor, x_scale: torch.Tensor) -> torch.Tensor:
        """消费 post_attention_layernorm producer 出的 ``(x_q, x_scale)``，SiLU·mul 直接产出 down_proj 的 A8。"""
        if not self.input_fp8_fused:
            raise RuntimeError("Qwen3_5MLP.forward_quantized 要求 gate_up_proj / down_proj 同为 W8A8_FP8 producer-fused")
        gate_up = self.gate_up_proj.forward_quantized(x_q, x_scale)
        down_q, down_scale = self.act_fn.forward_quantized(gate_up)
        return self.down_proj.forward_quantized(down_q, down_scale)


class Qwen3_5DecoderLayer(nn.Module):
    """一层 = input_layernorm → mixer（GDN 或 attention）→ post_attention_layernorm → MLP。

    residual 按 Qwen3 的约定在层间显式传递：norm 负责 FP32 residual add 并返回新的 residual，
    W8A8 FP8 下两个 norm 都是 producer——同一 kernel 出 residual 与下游 GEMM 的 A8，层内不再有
    独立的 add / norm / quant kernel。融合与否在构造期按下游投影的执行方案定死（INT8 产物的 GDN
    投影是浮点，这些层保持非融合路径），forward 不读进程级状态。
    """

    def __init__(self, config: Qwen3_5TextConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_type = config.layer_types[layer_idx]
        if self.layer_type == "linear_attention":
            self.linear_attn = Qwen3_5GatedDeltaNet(config)
            mixer = self.linear_attn
        elif self.layer_type == "full_attention":
            self.self_attn = Qwen3_5Attention(config)
            mixer = self.self_attn
        else:
            raise ValueError(f"未知 Qwen3.5 layer type: {self.layer_type!r}")
        self.mlp = Qwen3_5MLP(config)
        self.input_layernorm = Qwen3_5RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3_5RMSNorm(config.hidden_size, config.rms_norm_eps)
        norm_fp8 = self.input_layernorm.execution_plan is ExecutionPlan.W8A8_FP8
        self.input_norm_fused = norm_fp8 and mixer.input_fp8_fused
        self.post_norm_fused = norm_fp8 and self.mlp.input_fp8_fused

    def _mix(self, positions: torch.Tensor, normalized: torch.Tensor) -> torch.Tensor:
        if self.layer_type == "linear_attention":
            return self.linear_attn(normalized)
        return self.self_attn(positions, normalized)

    def _mix_quantized(self, positions: torch.Tensor, x_q: torch.Tensor, x_scale: torch.Tensor) -> torch.Tensor:
        if self.layer_type == "linear_attention":
            return self.linear_attn.forward_quantized(x_q, x_scale)
        return self.self_attn.forward_quantized(positions, x_q, x_scale)

    def forward(
        self, positions: torch.Tensor, hidden_states: torch.Tensor, residual: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.input_norm_fused:
            if residual is None:
                hidden_q, hidden_scale = self.input_layernorm.forward_quantized(hidden_states)
                residual = hidden_states
            else:
                hidden_q, hidden_scale, residual = self.input_layernorm.forward_quantized(hidden_states, residual)
            hidden_states = self._mix_quantized(positions, hidden_q, hidden_scale)
        else:
            if residual is None:
                normalized, residual = self.input_layernorm(hidden_states), hidden_states
            else:
                normalized, residual = self.input_layernorm(hidden_states, residual)
            hidden_states = self._mix(positions, normalized)
        if self.post_norm_fused:
            hidden_q, hidden_scale, residual = self.post_attention_layernorm.forward_quantized(hidden_states, residual)
            return self.mlp.forward_quantized(hidden_q, hidden_scale), residual
        normalized, residual = self.post_attention_layernorm(hidden_states, residual)
        return self.mlp(normalized), residual


class Qwen3_5Model(nn.Module):
    def __init__(self, config: Qwen3_5TextConfig) -> None:
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [Qwen3_5DecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Qwen3_5RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(positions, hidden_states, residual)
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


class Qwen3_5ForCausalLM(nn.Module):
    """只加载官方 multimodal checkpoint 的 language model 权重。"""

    packed_modules_mapping: ClassVar[dict[str, tuple[str, int]]] = {
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
        # GDN 输入投影收口为 [q | k | v | z] 与 [b | a] 两个 packed module；列序固定，conv / core
        # kernel 按此偏移读 Q/K/V 与 gate。
        "in_proj_qkv": ("in_proj_qkvz", 0),
        "in_proj_z": ("in_proj_qkvz", 1),
        "in_proj_b": ("in_proj_ba", 0),
        "in_proj_a": ("in_proj_ba", 1),
    }

    def __init__(self, config: Qwen3_5TextConfig) -> None:
        super().__init__()
        self.model = Qwen3_5Model(config)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        if not config.tie_word_embeddings:
            raise ValueError("Qwen3.5 text-only 首阶段只支持 tied embeddings")
        self.lm_head.weight = self.model.embed_tokens.weight

    @staticmethod
    def map_checkpoint_weight_name(name: str) -> str | None:
        """把 conditional-generation checkpoint 映射到 text-only module tree。"""
        if name.startswith(("model.visual.", "mtp.")):
            return None
        prefix = "model.language_model."
        if name.startswith(prefix):
            return "model." + name[len(prefix) :]
        return name

    def set_gdn_decode_frontend_backend(self, backend: str) -> int:
        """把 decode frontend backend 绑定到本模型的每个 GDN module，返回绑定层数。

        入口刻意只开在 Qwen3.5 上：这是本模型独有的执行路径，改所有模型的构造签名去传一个
        只有它用得上的开关，代价和风险都不该由其它模型承担。

        Args:
            backend: ``"unfused"`` 或 ``"cuda"``。

        Returns:
            实际绑定的 GDN 层数。

        Raises:
            ValueError: backend 取值未知。
        """
        if backend not in ("unfused", "cuda"):
            raise ValueError(f"未知 GDN decode frontend backend {backend!r}")
        layers = 0
        for module in self.modules():
            if isinstance(module, Qwen3_5GatedDeltaNet):
                module.decode_frontend_backend = backend
                layers += 1
        return layers

    def set_gdn_prefill_conv_backend(self, backend: str) -> int:
        """把 prefill conv backend 绑定到本模型的每个 GDN module，返回绑定层数。

        Args:
            backend: ``"torch"`` 或 ``"fla"``。

        Raises:
            ValueError: backend 取值未知。
        """
        if backend not in ("torch", "fla"):
            raise ValueError(f"未知 GDN prefill conv backend {backend!r}")
        layers = 0
        for module in self.modules():
            if isinstance(module, Qwen3_5GatedDeltaNet):
                module.prefill_conv_backend = backend
                layers += 1
        return layers

    def set_gdn_decode_core_backend(self, backend: str) -> int:
        """把 decode core backend 绑定到本模型的每个 GDN module，返回绑定层数。

        Args:
            backend: ``"fla"`` 或 ``"cuda"``。

        Raises:
            ValueError: backend 取值未知。
        """
        if backend not in ("fla", "cuda"):
            raise ValueError(f"未知 GDN decode core backend {backend!r}")
        layers = 0
        for module in self.modules():
            if isinstance(module, Qwen3_5GatedDeltaNet):
                module.decode_core_backend = backend
                layers += 1
        return layers

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids, positions)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)

    def producer_fusion_capability(self) -> dict[str, bool]:
        """报告实际接线的 producer fusion，而不是配置意图。

        FP8 产物下：input_layernorm(+residual) 直接产出 GDN 两个输入投影 / attention q,k,v_proj 的 A8
        （`rmsnorm_qkv`，三个 q/k/v 投影仍是独立 GEMM），post_attention_layernorm 产出 gate_up 的 A8
        （`rmsnorm_gate_up`），SiLU·mul 产出 down_proj 的 A8（`silu_mul_down`）；CUDA producer 另有
        GDN gated RMSNorm -> out_proj 与 attention sigmoid gate -> o_proj。
        """
        layers = list(self.model.layers)
        gdn = [layer.linear_attn for layer in layers if layer.layer_type == "linear_attention"]
        attention = [layer.self_attn for layer in layers if layer.layer_type == "full_attention"]
        post_fused = all(layer.post_norm_fused for layer in layers) if layers else False
        return {
            "gdn_norm_out_proj": all(module.gdn_fp8_fused for module in gdn) if gdn else False,
            "rmsnorm_qkv": all(layer.input_norm_fused for layer in layers) if layers else False,
            "rmsnorm_gate_up": post_fused,
            "silu_mul_down": post_fused,
            "o_proj": all(module.attention_fp8_fused for module in attention) if attention else False,
        }
