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
    """Qwen3.5 的 1-centered RMSNorm；checkpoint 权重以零为中心。"""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (output * (1.0 + self.weight.float())).to(x.dtype)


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
        from operators.gdn.cuda import gated_rmsnorm_quantized_fp8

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

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        query, gate = self.q_proj(hidden_states).view(-1, self.num_heads, self.head_dim * 2).chunk(2, dim=-1)
        key = self.k_proj(hidden_states).view(-1, self.num_kv_heads, self.head_dim)
        value = self.v_proj(hidden_states).view(-1, self.num_kv_heads, self.head_dim)
        query = self.q_norm(query)
        key = self.k_norm(key)
        query, key = self.rotary_emb(positions, query, key)
        output = self.attn(query, key, value).view(-1, self.num_heads, self.head_dim)
        return self._project_output(output, gate)

    def _project_output(self, output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """消费 attention readout，融合时保留 gate 的 Q/G split stride，避免展平拷贝。"""
        if self.attention_fp8_fused:
            from operators.fused_quant.cuda import attention_gate_quantized_fp8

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
        # CUDA decode 的两个输入投影是否共享一次 per-token FP8 量化（G0）：只由构造期的执行方案
        # 决定，forward 不再读进程级 quant mode（ModelRunner 在构造后会把它重置）。
        self.decode_shared_fp8_quant = self._resolve_decode_shared_fp8_quant()

    @property
    def _decode_input_projection_modules(self) -> tuple[tuple[str, ColumnParallelLinear], ...]:
        return (
            ("in_proj_qkvz", self.in_proj_qkvz),
            ("in_proj_ba", self.in_proj_ba),
        )

    def _resolve_decode_shared_fp8_quant(self) -> bool:
        """判定 CUDA decode 能否让两个输入投影共享一份 FP8 A8。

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

    def _decode_input_projections(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """CUDA decode 的两个输入投影 ``(qkvz, ba)``。

        FP8 分支只量化一次 `hidden_states`，再经 `forward_quantized` 喂给两个 GEMM——与逐 Linear
        `forward(x)` 走的是同一量化 kernel、同一 GEMM、同一 out dtype，输出逐位相同。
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

    def _cuda_decode_frontend(self, projected_qkv: torch.Tensor, context) -> tuple:
        """decode 专用 CUDA frontend：按 slot 原地更新 conv state 并直接给出连续 grouped Q/K/V。

        只在合法的 cached decode 上调用。缺 cache 或 metadata 不一致时显式报错——临时分配一份
        零 history 会让这一步算出与真实历史无关的 QKV，并把它写进 pool，比直接失败更难发现。
        """
        from operators.gdn.cuda import causal_conv_update_qkv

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

    def _cuda_decode_core(self, hidden_states: torch.Tensor, context) -> torch.Tensor:
        """decode 专用 CUDA core：共享量化的输入投影 → packed conv 原地更新 → 直接寻址 pool 的
        recurrence → 既有 producer。

        校验与 `_cuda_decode_frontend` 相同，并且先于投影执行；recurrent cache 未绑定同样显式报错——
        core 直接写 pool，没有 batch-local state 可以临时替代。
        """
        from operators.gdn.cuda import causal_conv_update_packed, gdn_decode_core_packed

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
        if len(lengths) != hidden_states.shape[0]:
            raise RuntimeError(
                f"GDN query_lengths 覆盖 {len(lengths)} 条序列，hidden token 数为 {hidden_states.shape[0]}"
            )
        if context.state_slots is None or context.state_slots.numel() != len(lengths):
            raise RuntimeError("GDN state cache 已绑定，但 Context.state_slots 与序列数不一致")
        qkvz, ba = self._decode_input_projections(hidden_states)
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
        context = get_context()
        if context.cu_seqlens_q is None:
            raise RuntimeError("Qwen3.5 GDN 需要 packed sequence cu_seqlens_q")

        if self.decode_core_backend == "cuda" and not context.is_prefill:
            # core 隐含 cuda frontend（preflight 已拒绝其它组合）；分支在 qkvz 投影之前，两个输入投影
            # 才能共享一份 FP8 A8。prefill / 混批仍走下面的既有路径。
            return self._cuda_decode_core(hidden_states, context)
        projected_qkv, z = self._split_qkvz(self.in_proj_qkvz(hidden_states))
        # prefill、chunked prefill、prefix hit 与混批的 is_prefill=True 一律走既有路径；
        # CUDA frontend 只覆盖每序列恰好 1 个 query token 的 cached decode。
        if self.decode_frontend_backend == "cuda" and not context.is_prefill:
            query, key, value = self._cuda_decode_frontend(projected_qkv, context)
        else:
            query, key, value = self._unfused_frontend(projected_qkv)
        # [b | a] 按列切开：FP8 CUTLASS 逐列独立、浮点 segmented 与独立 GEMM 逐位一致，
        # sigmoid / softplus 的 dtype 与舍入顺序与独立投影时相同。
        b, a = self.in_proj_ba(hidden_states).split(self.num_value_heads, dim=-1)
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

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_up_proj(hidden_states)))


class Qwen3_5DecoderLayer(nn.Module):
    def __init__(self, config: Qwen3_5TextConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_type = config.layer_types[layer_idx]
        if self.layer_type == "linear_attention":
            self.linear_attn = Qwen3_5GatedDeltaNet(config)
        elif self.layer_type == "full_attention":
            self.self_attn = Qwen3_5Attention(config)
        else:
            raise ValueError(f"未知 Qwen3.5 layer type: {self.layer_type!r}")
        self.mlp = Qwen3_5MLP(config)
        self.input_layernorm = Qwen3_5RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3_5RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        normalized = self.input_layernorm(hidden_states)
        if self.layer_type == "linear_attention":
            hidden_states = hidden_states + self.linear_attn(normalized)
        else:
            hidden_states = hidden_states + self.self_attn(positions, normalized)
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))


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
        for layer in self.layers:
            hidden_states = layer(positions, hidden_states)
        return self.norm(hidden_states)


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

        CUDA FP8 支持 GDN gated RMSNorm -> out_proj 和 attention sigmoid gate -> o_proj。
        attention 的 q/k/v_proj 仍分离，MLP 仍走未融合的 down_proj(act_fn(gate_up_proj))。
        """
        gdn = [layer.linear_attn for layer in self.model.layers if layer.layer_type == "linear_attention"]
        attention = [layer.self_attn for layer in self.model.layers if layer.layer_type == "full_attention"]
        return {
            "gdn_norm_out_proj": all(module.gdn_fp8_fused for module in gdn) if gdn else False,
            "rmsnorm_qkv": False,
            "rmsnorm_gate_up": False,
            "silu_mul_down": False,
            "o_proj": all(module.attention_fp8_fused for module in attention) if attention else False,
        }
