"""Qwen3.5 hybrid text backbone：full attention + GDN。"""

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
    get_w8a8_fp8_producer_backend,
    get_w8a8_int8_producer_backend,
    is_module_quantized,
)
from myvllm.layers.quant import fp8_quant_per_token, get_fp8_quant_backend, get_int8_quant_backend, quant_per_token
from myvllm.layers.rotary_embedding import get_rope
from myvllm.quant.scheme import ExecutionPlan
from myvllm.utils.context import get_context, use_context


def _fla_gated_delta_rule(decode: bool, *args, **kwargs):
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
    except ImportError as exc:
        raise ImportError("Qwen3.5 GDN 需要 flash-linear-attention") from exc
    impl = fused_recurrent_gated_delta_rule if decode else chunk_gated_delta_rule
    return impl(*args, **kwargs)


class Qwen3_5RMSNorm(nn.Module):
    """Qwen3.5 1-centered RMSNorm。"""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.execution_plan = get_execution_plan()
        self.int8_producer_backend = (
            get_w8a8_int8_producer_backend() if self.execution_plan is ExecutionPlan.W8A8_INT8 else None
        )
        self.fp8_producer_backend = (
            get_w8a8_fp8_producer_backend() if self.execution_plan is ExecutionPlan.W8A8_FP8 else None
        )

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None):
        x_f32 = x.float()
        if residual is not None:
            x_f32 = x_f32 + residual.float()
            residual = x_f32.to(x.dtype)
        output = x_f32 * torch.rsqrt(x_f32.pow(2).mean(-1, keepdim=True) + self.eps)
        output = (output * (1.0 + self.weight.float())).to(x.dtype)
        return output if residual is None else (output, residual)

    def forward_quantized(self, x: torch.Tensor, residual: torch.Tensor | None = None):
        """融合 1-centered RMSNorm + per-token quant；INT8/FP8 共用同一 `weight_offset=1.0`。"""
        if self.execution_plan is ExecutionPlan.W8A8_INT8:
            backend = self.int8_producer_backend
            if backend == "cuda":
                from operators.quant.cuda import rmsnorm_quantized
            elif backend == "triton":
                from operators.quant.triton import rmsnorm_quantized
            else:
                raise ValueError(f"未知 RMSNorm producer backend: {backend!r}")
            return rmsnorm_quantized(x, self.weight, self.eps, residual, weight_offset=1.0)
        if self.execution_plan is ExecutionPlan.W8A8_FP8:
            backend = self.fp8_producer_backend
            if backend == "cuda":
                from operators.quant.cuda import rmsnorm_quantized_fp8
            elif backend == "triton":
                from operators.quant.triton import rmsnorm_quantized_fp8
            else:
                raise ValueError(f"未知 RMSNorm producer backend: {backend!r}")
            return rmsnorm_quantized_fp8(x, self.weight, self.eps, residual, weight_offset=1.0)
        raise RuntimeError(f"forward_quantized 只支持 W8A8_INT8/W8A8_FP8，实际 {self.execution_plan!r}")


class Qwen3_5RMSNormGated(nn.Module):
    """GDN per-head RMSNorm + SiLU gate。

    producer fusion（gated RMSNorm 直接产 A8）只有 CUDA backend 实现，INT8/FP8 都没有
    Triton 版本——与 attention gate producer 同理，backend != "cuda" 时不融合，不报错、
    不 fallback，只是退回未融合路径。
    """

    def __init__(self, head_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(head_dim))
        self.execution_plan = get_execution_plan()
        self.int8_producer_backend = (
            get_w8a8_int8_producer_backend() if self.execution_plan is ExecutionPlan.W8A8_INT8 else None
        )
        self.fp8_producer_backend = (
            get_w8a8_fp8_producer_backend() if self.execution_plan is ExecutionPlan.W8A8_FP8 else None
        )
        self.int8_quantized_output = (
            self.execution_plan is ExecutionPlan.W8A8_INT8 and self.int8_producer_backend == "cuda"
        )
        self.fp8_quantized_output = (
            self.execution_plan is ExecutionPlan.W8A8_FP8 and self.fp8_producer_backend == "cuda"
        )

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        normalized = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        normalized = self.weight * normalized.to(x.dtype)
        return (normalized * F.silu(gate.float())).to(x.dtype)

    def forward_quantized(self, x: torch.Tensor, gate: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.int8_quantized_output:
            from operators.recurrent.gdn.cuda import gated_rmsnorm_quantized

            return gated_rmsnorm_quantized(x, gate, self.weight, self.eps)
        assert self.fp8_quantized_output
        from operators.recurrent.gdn.cuda import gated_rmsnorm_quantized_fp8

        return gated_rmsnorm_quantized_fp8(x, gate, self.weight, self.eps)


class Qwen3_5Attention(nn.Module):
    """Gated GQA + partial RoPE。"""

    def __init__(self, config: Qwen3_5TextConfig) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5

        # q_proj 后半部分是 output gate。
        self.q_proj = ColumnParallelLinear(config.hidden_size, self.q_size * 2, bias=config.attention_bias)
        self.k_proj = ColumnParallelLinear(config.hidden_size, self.kv_size, bias=config.attention_bias)
        self.v_proj = ColumnParallelLinear(config.hidden_size, self.kv_size, bias=config.attention_bias)
        self.o_proj = RowParallelLinear(self.q_size, config.hidden_size, bias=config.attention_bias)

        # attention gate producer fusion 只有 CUDA backend 实现，INT8/FP8 都没有 Triton
        # 版本；backend 不是 cuda 时不融合，退回未融合路径而非报错。
        self.attention_quant_fused = self.o_proj.producer_fused and (
            (self.o_proj.execution_plan is ExecutionPlan.W8A8_INT8 and get_w8a8_int8_producer_backend() == "cuda")
            or (self.o_proj.execution_plan is ExecutionPlan.W8A8_FP8 and get_w8a8_fp8_producer_backend() == "cuda")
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
        qkv_plans = {proj.execution_plan for proj in (self.q_proj, self.k_proj, self.v_proj)}
        self.input_quant_fused = (
            len(qkv_plans) == 1
            and next(iter(qkv_plans)) in (ExecutionPlan.W8A8_INT8, ExecutionPlan.W8A8_FP8)
            and all(proj.producer_fused for proj in (self.q_proj, self.k_proj, self.v_proj))
        )

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        return self._forward_projected(
            positions,
            self.q_proj(hidden_states),
            self.k_proj(hidden_states),
            self.v_proj(hidden_states),
        )

    def forward_quantized(self, positions: torch.Tensor, x_q: torch.Tensor, x_scale: torch.Tensor) -> torch.Tensor:
        if not self.input_quant_fused:
            raise RuntimeError("q/k/v_proj 必须同为同一 W8A8 执行方案的 producer-fused")
        return self._forward_projected(
            positions,
            self.q_proj.forward_quantized(x_q, x_scale),
            self.k_proj.forward_quantized(x_q, x_scale),
            self.v_proj.forward_quantized(x_q, x_scale),
        )

    def _forward_projected(
        self,
        positions: torch.Tensor,
        q_and_gate: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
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
        if self.attention_quant_fused:
            if self.o_proj.execution_plan is ExecutionPlan.W8A8_INT8:
                from operators.quant.cuda import attention_gate_quantized

                output_q, output_scale = attention_gate_quantized(output, gate)
            else:
                from operators.quant.cuda import attention_gate_quantized_fp8

                output_q, output_scale = attention_gate_quantized_fp8(output, gate)
            return self.o_proj.forward_quantized(output_q.flatten(1), output_scale)
        return self.o_proj(output.flatten(1) * torch.sigmoid(gate.flatten(1)))


def _resolve_in_proj_merge_mode(quantize: bool) -> str:
    """量化投影用 merged，浮点 GDN 投影用 segmented。"""
    plan = get_execution_plan() if quantize else None
    if plan is None:
        return "segmented"
    if plan in (ExecutionPlan.W8A8_FP8, ExecutionPlan.W8A8_INT8):
        return "merged"
    raise NotImplementedError(f"未定义执行方案 {plan} 的 merge_mode")


def _gdn_projection_quantized(layer_idx: int, name: str) -> bool:
    """按 artifact 实际量化集合判定某个 GDN Linear 是否量化。

    不能从 `_QUANT_MODE`（int8/fp8 这个 dtype）反推：同为 `w8a8_int8` 的不同
    compressed-tensors 产物，GDN 投影是否量化并不一致——RedHatAI 的 W8A8 把
    `linear_attn.*` 整体放进 `ignore`（GDN 保持 BF16），NotaMG 的
    `Qwen3.5-4B-W8A8-Dynamic` 只 ignore `conv1d`，其余投影是真正的 INT8 权重。
    量化边界的唯一事实源是 `QuantArtifactMetadata.quantized_modules`
    （`myvllm/quant/compressed_tensors.py` 按架构 + `ignore` 计算），经
    `set_quantized_module_names` 注入进程状态。
    """
    checkpoint_name = f"model.language_model.layers.{layer_idx}.linear_attn.{name}"
    return is_module_quantized(checkpoint_name)


class Qwen3_5GatedDeltaNet(nn.Module):
    """Qwen3.5 Gated DeltaNet。"""

    def __init__(self, config: Qwen3_5TextConfig, layer_idx: int) -> None:
        super().__init__()
        self.num_key_heads = config.linear_num_key_heads
        self.num_value_heads = config.linear_num_value_heads
        self.key_head_dim = config.linear_key_head_dim
        self.value_head_dim = config.linear_value_head_dim
        self.key_dim = self.num_key_heads * self.key_head_dim
        self.value_dim = self.num_value_heads * self.value_head_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv_kernel_size = config.linear_conv_kernel_dim

        quantize_qkv = _gdn_projection_quantized(layer_idx, "in_proj_qkv")
        quantize_z = _gdn_projection_quantized(layer_idx, "in_proj_z")
        if quantize_qkv != quantize_z:
            raise RuntimeError(
                f"layer {layer_idx}: linear_attn.in_proj_qkv/in_proj_z 量化状态不一致"
                f"（{quantize_qkv} vs {quantize_z}），packed module in_proj_qkvz 的"
                "两个 source 必须同为量化或同为浮点"
            )
        quantize_qkvz = quantize_qkv
        merge_mode_qkvz = _resolve_in_proj_merge_mode(quantize_qkvz)

        quantize_b = _gdn_projection_quantized(layer_idx, "in_proj_b")
        quantize_a = _gdn_projection_quantized(layer_idx, "in_proj_a")
        if quantize_b != quantize_a:
            raise RuntimeError(
                f"layer {layer_idx}: linear_attn.in_proj_b/in_proj_a 量化状态不一致"
                f"（{quantize_b} vs {quantize_a}），packed module in_proj_ba 的"
                "两个 source 必须同为量化或同为浮点"
            )
        quantize_ba = quantize_b
        merge_mode_ba = _resolve_in_proj_merge_mode(quantize_ba)

        quantize_out = _gdn_projection_quantized(layer_idx, "out_proj")

        # Packed layout: [q | k | v | z] / [b | a].
        self.in_proj_qkvz = MergedColumnParallelLinear(
            config.hidden_size,
            [self.conv_dim, self.value_dim],
            bias=False,
            quantize=quantize_qkvz,
            merge_mode=merge_mode_qkvz,
        )
        self.in_proj_ba = MergedColumnParallelLinear(
            config.hidden_size,
            [self.num_value_heads, self.num_value_heads],
            bias=False,
            quantize=quantize_ba,
            merge_mode=merge_mode_ba,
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
            self.value_dim,
            config.hidden_size,
            bias=False,
            quantize=quantize_out,
        )

        self.gdn_quant_fused = self.out_proj.producer_fused and (
            (self.out_proj.execution_plan is ExecutionPlan.W8A8_INT8 and self.norm.int8_quantized_output)
            or (self.out_proj.execution_plan is ExecutionPlan.W8A8_FP8 and self.norm.fp8_quantized_output)
        )

        # warmup 后由 HybridStatePool 绑定。
        self.conv_state_cache = torch.tensor([])
        self.recurrent_state_cache = torch.tensor([])
        # INT8 / FP8 活动态时为本层缩放因子视图 (capacity, HV, V)，recurrent_state_cache 为 8-bit 负载；
        # FP32 活动态时为空，recurrent_state_cache 就是 FP32 状态。
        self.recurrent_scale_cache = torch.tensor([])
        # 本层在 GDN 检查点池里的视图，仅供 in_kernel 前向中途导出；由 HybridStateCheckpointPool 绑定。
        self.checkpoint_conv_states = torch.tensor([])
        self.checkpoint_recurrent_states = torch.tensor([])
        # INT8 / FP8 检查点池时为本层缩放因子视图 (capacity, HV, V)，FP32 池时为空。
        self.checkpoint_recurrent_scales = torch.tensor([])

        # core 内 per-token 量化的计数器（int32，全 0、自复位）；只在 graph capture 之外分配或扩容，
        # 扩容时旧 buffer 留在 _retired_token_counters 里，已捕获的 graph 仍引用它们。
        self._token_counters = torch.tensor([], dtype=torch.int32)
        self._retired_token_counters: list[torch.Tensor] = []

        self.decode_frontend_backend = "unfused"
        self.decode_core_backend = "fla"
        self.prefill_conv_backend = "torch"

        self.decode_shared_quant = self._resolve_decode_shared_quant()
        self.input_quant_fused = self.decode_shared_quant

    @property
    def _decode_input_projection_modules(self):
        return (
            ("in_proj_qkvz", self.in_proj_qkvz),
            ("in_proj_ba", self.in_proj_ba),
        )

    def _resolve_decode_shared_quant(self) -> bool:
        """GDN 两路输入投影是否同属一个 W8A8 方案、可共享一次 per-token 激活量化。"""
        modules = self._decode_input_projection_modules
        plans = {name: module.execution_plan for name, module in modules}
        if len(set(plans.values())) != 1:
            raise RuntimeError(f"GDN 输入投影执行方案不一致: {plans}")

        plan = next(iter(plans.values()))
        if plan not in (ExecutionPlan.W8A8_INT8, ExecutionPlan.W8A8_FP8):
            return False

        output_dtypes = {name: module.output_dtype for name, module in modules}
        if len(set(output_dtypes.values())) != 1:
            raise RuntimeError(f"GDN 输入投影 output dtype 不一致: {output_dtypes}")
        return True

    def _input_projections(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.decode_shared_quant:
            return (
                self.in_proj_qkvz(hidden_states),
                self.in_proj_ba(hidden_states),
            )

        output_dtype = self.in_proj_qkvz.output_dtype
        if hidden_states.dtype != output_dtype:
            raise RuntimeError(f"GDN 共享量化要求 hidden dtype={output_dtype}，实际 {hidden_states.dtype}")

        plan = self.in_proj_qkvz.execution_plan
        x_q, x_scale = quant_per_token(hidden_states) if plan is ExecutionPlan.W8A8_INT8 else fp8_quant_per_token(hidden_states)
        return (
            self.in_proj_qkvz.forward_quantized(x_q, x_scale),
            self.in_proj_ba.forward_quantized(x_q, x_scale),
        )

    def _split_qkvz(self, qkvz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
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
                raise RuntimeError("GDN state_slots 与序列数不一致")
            states = self.conv_state_cache.index_select(0, context.state_slots)
        else:
            states = None

        if self.prefill_conv_backend == "fla":
            return self._fla_causal_conv(mixed_qkv, states, context)
        if self.prefill_conv_backend != "torch":
            raise RuntimeError(f"未知 GDN prefill conv backend {self.prefill_conv_backend!r}")

        if states is None:
            states = mixed_qkv.new_zeros((len(lengths), self.conv_dim, self.conv_kernel_size))

        outputs, next_states = [], []
        offset = 0
        for index, length in enumerate(lengths):
            current = mixed_qkv[offset : offset + length].transpose(0, 1)
            history = torch.cat((states[index], current), dim=-1)
            convolved = F.conv1d(
                history.unsqueeze(0),
                self.conv1d.weight,
                groups=self.conv_dim,
            )
            # 第 0 个输出只对应旧 history。
            outputs.append(F.silu(convolved[0, :, 1:].transpose(0, 1)))
            next_states.append(history[:, -self.conv_kernel_size :])
            offset += length

        if has_cache:
            self.conv_state_cache.index_copy_(0, context.state_slots, torch.stack(next_states))
        return torch.cat(outputs, dim=0)

    def _fla_causal_conv(self, mixed_qkv: torch.Tensor, states: torch.Tensor | None, context) -> torch.Tensor:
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
        from operators.recurrent.gdn.cuda import causal_conv_update_qkv

        if self.conv_state_cache.numel() == 0:
            raise RuntimeError("CUDA GDN frontend 需要已绑定 conv state")

        lengths = context.query_lengths
        if lengths is None or any(length != 1 for length in lengths):
            raise RuntimeError(f"CUDA GDN frontend 要求每条序列 1 个 query token，实际 {lengths}")
        if len(lengths) != projected_qkv.shape[0]:
            raise RuntimeError("GDN query_lengths 与 token 数不一致")
        if context.state_slots is None or context.state_slots.numel() != len(lengths):
            raise RuntimeError("GDN state_slots 与序列数不一致")

        return causal_conv_update_qkv(
            projected_qkv,
            self.conv_state_cache,
            self.conv1d.weight.squeeze(1),
            context.state_slots,
            num_key_heads=self.num_key_heads,
            head_dim=self.key_head_dim,
        )

    def _cuda_decode_core(self, qkvz: torch.Tensor, ba: torch.Tensor, context) -> torch.Tensor:
        from operators.recurrent.gdn.cuda import (
            causal_conv_update_packed,
            gdn_decode_core_gated_norm_packed,
        )

        if self.decode_frontend_backend != "cuda":
            raise RuntimeError("CUDA GDN core 要求 decode_frontend_backend='cuda'")
        if self.conv_state_cache.numel() == 0 or self.recurrent_state_cache.numel() == 0:
            raise RuntimeError("CUDA GDN core 需要已绑定 conv/recurrent state")

        lengths = context.query_lengths
        if lengths is None or any(length != 1 for length in lengths):
            raise RuntimeError(f"CUDA GDN core 要求每条序列 1 个 query token，实际 {lengths}")
        if len(lengths) != qkvz.shape[0]:
            raise RuntimeError("GDN query_lengths 与 token 数不一致")
        if context.state_slots is None or context.state_slots.numel() != len(lengths):
            raise RuntimeError("GDN state_slots 与序列数不一致")

        projected_qkv, z = self._split_qkvz(qkvz)
        state_scale = self.recurrent_scale_cache if self.recurrent_scale_cache.numel() else None
        # in_proj GEMM → (conv →) core 以 PDL 串接（sm_90+）：state_slots 是 forward 前写好的 decode metadata，
        # 前驱都不写它，满足 programmatic_launch.cuh 的前驱契约。sm_90+ 上 conv 融进 core（cluster），
        # 更早的架构仍是 causal_conv_update_packed + core 两个 kernel，数值逐位相同。
        conv = {}
        if self.decode_conv_in_core(projected_qkv.device):
            mixed_qkv = projected_qkv
            conv = {"conv_state": self.conv_state_cache, "conv_weight": self.conv1d.weight.squeeze(1)}
        else:
            mixed_qkv = causal_conv_update_packed(
                projected_qkv,
                self.conv_state_cache,
                self.conv1d.weight.squeeze(1),
                context.state_slots,
                programmatic=True,
            )
        if self.decode_quant_in_core():
            from operators.recurrent.gdn.cuda import gdn_decode_core_gated_norm_quant_packed

            output_q, output_scale = gdn_decode_core_gated_norm_quant_packed(
                mixed_qkv,
                ba,
                z,
                self.A_log,
                self.dt_bias,
                self.recurrent_state_cache,
                context.state_slots,
                self.norm.weight,
                self._counters_for(mixed_qkv.shape[0], mixed_qkv.device),
                fp8=self.out_proj.execution_plan is ExecutionPlan.W8A8_FP8,
                state_scale=state_scale,
                num_key_heads=self.num_key_heads,
                head_dim=self.key_head_dim,
                norm_eps=self.norm.eps,
                programmatic=True,
                **conv,
            )
            return self.out_proj.forward_quantized(output_q, output_scale)
        gated_output = gdn_decode_core_gated_norm_packed(
            mixed_qkv,
            ba,
            z,
            self.A_log,
            self.dt_bias,
            self.recurrent_state_cache,
            context.state_slots,
            self.norm.weight,
            state_scale=state_scale,
            num_key_heads=self.num_key_heads,
            head_dim=self.key_head_dim,
            norm_eps=self.norm.eps,
            programmatic=True,
            **conv,
        )
        return self._project_gated_output(gated_output)

    @staticmethod
    def decode_conv_in_core(device: torch.device) -> bool:
        """单 token CUDA decode 是否把 causal conv 融进 core：需要 thread block cluster（cc >= 9.0）。

        这是按设备能力的显式选择，两条路径数值逐位相同；MTP 逐位置路径始终是独立 conv kernel。
        """
        return torch.cuda.get_device_capability(device)[0] >= 9

    def decode_quant_in_core(self) -> bool:
        """CUDA decode core 是否在 epilogue 内完成 out_proj 的 per-token 激活量化。

        条件与 `_project_gated_output` 的量化分支相同（out_proj 为 producer 融合的 W8A8），并要求对应的
        per-token 量化 backend 是 CUDA：core 内量化与 ``operators.quant.cuda`` 逐位一致，与 Triton
        producer 没有这一保证，所以 Triton backend 继续走「BF16 输出 → standalone producer」。
        """
        if not self.gdn_quant_fused:
            return False
        if self.out_proj.execution_plan is ExecutionPlan.W8A8_FP8:
            return get_fp8_quant_backend() == "cuda"
        if self.out_proj.execution_plan is ExecutionPlan.W8A8_INT8:
            return get_int8_quant_backend() == "cuda"
        return False

    def _counters_for(self, rows: int, device: torch.device) -> torch.Tensor:
        """返回至少 ``rows`` 个元素的全 0 计数器；不足时在 graph capture 之外扩容（2 的幂，至少 512）。"""
        counters = self._token_counters
        if counters.numel() >= rows and counters.device == device:
            return counters
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"GDN core 量化计数器容量 {counters.numel()} 不足 {rows} 行，且正在 CUDA graph capture 中无法扩容；"
                "capture 前须先以同一 batch 跑过一次 eager 前向"
            )
        capacity = max(512, 1 << (max(rows, 1) - 1).bit_length())
        if counters.numel():
            self._retired_token_counters.append(counters)
        self._token_counters = torch.zeros(capacity, dtype=torch.int32, device=device)
        return self._token_counters

    def _export_conv_states(self, projected_qkv: torch.Tensor, exports) -> None:
        """把各导出点之前 ``kernel`` 个 token 的卷积输入写进检查点池，即该点的 conv state。

        conv state 是卷积 history 的最后 kernel 列、按时间升序排列，与步末保存的
        ``history[:, -kernel:]`` 同一布局；落点距本步起点至少 64 > kernel，全部取自本步输入。
        """
        if self.checkpoint_conv_states.numel() == 0:
            raise RuntimeError("GDN 导出点需要已绑定检查点池")
        if projected_qkv.dtype != self.checkpoint_conv_states.dtype:
            raise RuntimeError(
                f"GDN conv 输入 dtype {projected_qkv.dtype} 与检查点池 {self.checkpoint_conv_states.dtype} 不一致"
            )
        rows = projected_qkv.index_select(0, exports.conv_rows)  # (M * kernel, conv_dim)
        states = rows.view(-1, self.conv_kernel_size, self.conv_dim).transpose(1, 2)  # (M, conv_dim, kernel)
        self.checkpoint_conv_states.index_copy_(0, exports.slots, states)

    def _unfused_frontend(self, projected_qkv: torch.Tensor) -> tuple:
        exports = get_context().gdn_exports
        if exports is not None:
            self._export_conv_states(projected_qkv, exports)
        mixed_qkv = self._causal_conv(projected_qkv)
        query, key, value = mixed_qkv.split((self.key_dim, self.key_dim, self.value_dim), dim=-1)
        repeats = self.num_value_heads // self.num_key_heads
        return (
            query.view(1, -1, self.num_key_heads, self.key_head_dim).repeat_interleave(repeats, dim=2),
            key.view(1, -1, self.num_key_heads, self.key_head_dim).repeat_interleave(repeats, dim=2),
            value.view(1, -1, self.num_value_heads, self.value_head_dim),
        )

    def _project_gated_output(self, output: torch.Tensor) -> torch.Tensor:
        """消费 CUDA core 已完成 Gated RMSNorm 的 BF16 输出。

        per-token scale 需要跨全部 value heads 归约，继续由现有 INT8/FP8 producer 负责；
        这里不能再调用 ``self.norm.forward_quantized``，否则会重复执行 norm 与 gate。
        ``gdn_quant_fused`` 两个分支调用同一组 per-token 量化与 W8A8 GEMM，只是量化调用位置
        不同；能力上报据此把这一段记为 ``gdn_decode_norm_in_core``，而非 producer 融合。
        量化在本模块内显式调用而不交给 ``out_proj.forward``，使这一量化点可被单独观测与断言。
        """
        flattened = output.flatten(1)
        if self.gdn_quant_fused:
            if self.out_proj.execution_plan is ExecutionPlan.W8A8_INT8:
                output_q, output_scale = quant_per_token(flattened)
            elif self.out_proj.execution_plan is ExecutionPlan.W8A8_FP8:
                output_q, output_scale = fp8_quant_per_token(flattened)
            else:
                raise RuntimeError(f"GDN quant producer 不支持 {self.out_proj.execution_plan!r}")
            return self.out_proj.forward_quantized(output_q, output_scale)
        return self.out_proj(flattened)

    def _project_output(self, output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        output = output.view(-1, self.num_value_heads, self.value_head_dim)
        gate = gate.view(-1, self.num_value_heads, self.value_head_dim)

        if self.gdn_quant_fused:
            output_q, output_scale = self.norm.forward_quantized(output, gate)
            return self.out_proj.forward_quantized(output_q.flatten(1), output_scale)
        return self.out_proj(self.norm(output, gate).flatten(1))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        qkvz, ba = self._input_projections(hidden_states)
        return self._forward_projected(qkvz, ba)

    def forward_quantized(self, x_q: torch.Tensor, x_scale: torch.Tensor) -> torch.Tensor:
        if not self.input_quant_fused:
            raise RuntimeError("GDN 输入投影必须同为同一 W8A8 执行方案的共享量化")
        return self._forward_projected(
            self.in_proj_qkvz.forward_quantized(x_q, x_scale),
            self.in_proj_ba.forward_quantized(x_q, x_scale),
        )

    def _verify_forward(self, qkvz: torch.Tensor, ba: torch.Tensor, verify) -> torch.Tensor:
        """MTP 验证步：批首验证行逐位置推进并写 k+1 个状态槽，批尾 prefill 行走原路径。"""
        from operators.recurrent.gdn.cuda import (
            causal_conv_update_packed_multi,
            gdn_decode_core_gated_norm_multi_packed,
        )

        if self.decode_core_backend != "cuda":
            raise RuntimeError("MTP 验证步要求 gdn_decode_core_backend='cuda'")
        if self.conv_state_cache.numel() == 0 or self.recurrent_state_cache.numel() == 0:
            raise RuntimeError("MTP 验证步需要已绑定 conv/recurrent state")
        rows = verify.num_rows
        projected_qkv, z = self._split_qkvz(qkvz[:rows])
        # 与单 token 路径同一条 PDL 链：verify 的 slot 与行区间在 forward 前由 H2D 拷贝写好。
        mixed_qkv = causal_conv_update_packed_multi(
            projected_qkv,
            self.conv_state_cache,
            self.conv1d.weight.squeeze(1),
            verify.state_slots,
            verify.out_slots,
            verify.verify_cu,
            programmatic=True,
        )
        state_scale = self.recurrent_scale_cache if self.recurrent_scale_cache.numel() else None
        if self.decode_quant_in_core():
            from operators.recurrent.gdn.cuda import gdn_decode_core_gated_norm_quant_multi_packed

            output_q, output_scale = gdn_decode_core_gated_norm_quant_multi_packed(
                mixed_qkv,
                ba[:rows],
                z,
                self.A_log,
                self.dt_bias,
                self.recurrent_state_cache,
                verify.state_slots,
                verify.out_slots,
                verify.verify_cu,
                self.norm.weight,
                self._counters_for(rows, mixed_qkv.device),
                fp8=self.out_proj.execution_plan is ExecutionPlan.W8A8_FP8,
                state_scale=state_scale,
                num_key_heads=self.num_key_heads,
                head_dim=self.key_head_dim,
                norm_eps=self.norm.eps,
                programmatic=True,
            )
            verified = self.out_proj.forward_quantized(output_q, output_scale)
        else:
            gated_output = gdn_decode_core_gated_norm_multi_packed(
                mixed_qkv,
                ba[:rows],
                z,
                self.A_log,
                self.dt_bias,
                self.recurrent_state_cache,
                verify.state_slots,
                verify.out_slots,
                verify.verify_cu,
                self.norm.weight,
                state_scale=state_scale,
                num_key_heads=self.num_key_heads,
                head_dim=self.key_head_dim,
                norm_eps=self.norm.eps,
                programmatic=True,
            )
            verified = self._project_gated_output(gated_output)
        if verify.rest is None:
            return verified
        with use_context(verify.rest):
            rest = self._forward_projected(qkvz[rows:], ba[rows:])
        return torch.cat((verified, rest))

    def _forward_projected(self, qkvz: torch.Tensor, ba: torch.Tensor) -> torch.Tensor:
        context = get_context()
        if context.gdn_verify is not None:
            return self._verify_forward(qkvz, ba, context.gdn_verify)
        if context.cu_seqlens_q is None:
            raise RuntimeError("Qwen3.5 GDN 需要 packed cu_seqlens_q")

        if self.decode_core_backend == "cuda" and not context.is_prefill:
            return self._cuda_decode_core(qkvz, ba, context)

        projected_qkv, z = self._split_qkvz(qkvz)
        if self.decode_frontend_backend == "cuda" and not context.is_prefill:
            query, key, value = self._cuda_decode_frontend(projected_qkv, context)
        else:
            query, key, value = self._unfused_frontend(projected_qkv)

        b, a = ba.split(self.num_value_heads, dim=-1)
        beta = b.sigmoid().view(1, -1, self.num_value_heads)
        gate = (-self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)).view(1, -1, self.num_value_heads)

        has_cache = self.recurrent_state_cache.numel() > 0
        initial_state = self._read_recurrent_state(context.state_slots) if has_cache else None

        if context.gdn_exports is not None:
            output, final_state = self._chunk_with_exports(query, key, value, gate, beta, initial_state, context)
        else:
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
            self._write_recurrent_state(context.state_slots, final_state)
        return self._project_output(output, z)

    def _read_recurrent_state(self, slots: torch.Tensor) -> torch.Tensor:
        """取 ``slots`` 行的 FP32 递归状态 ``(n, HV, K, V)``；8-bit 活动态在这里反量化。"""
        if self.recurrent_scale_cache.numel() == 0:
            return self.recurrent_state_cache.index_select(0, slots)
        from operators.recurrent.gdn.cuda import checkpoint_dequantize_state

        payload = self.recurrent_state_cache.index_select(0, slots)
        state = torch.empty(payload.shape, dtype=torch.float32, device=payload.device)
        checkpoint_dequantize_state(payload, self.recurrent_scale_cache.index_select(0, slots), state)
        return state

    def _write_recurrent_state(self, slots: torch.Tensor, state: torch.Tensor) -> None:
        """把 FP32 递归状态写回 ``slots`` 行；8-bit 活动态按与 decode core 相同的列 absmax 量化。"""
        state = state.float()
        if self.recurrent_scale_cache.numel() == 0:
            self.recurrent_state_cache.index_copy_(0, slots, state)
            return
        from operators.recurrent.gdn.cuda import checkpoint_quantize_state

        state = state.contiguous()
        payload = torch.empty(state.shape, dtype=self.recurrent_state_cache.dtype, device=state.device)
        scale = torch.empty(state.shape[:-2] + state.shape[-1:], dtype=torch.float32, device=state.device)
        checkpoint_quantize_state(state, payload, scale)
        # float8 没有 index_copy_ 实现，按字节视图拷贝；两种 8-bit 负载都是纯字节搬运。
        self.recurrent_state_cache.view(torch.uint8).index_copy_(0, slots, payload.view(torch.uint8))
        self.recurrent_scale_cache.index_copy_(0, slots, scale)


    def _chunk_with_exports(self, query, key, value, gate, beta, initial_state, context):
        """与 FLA 公共入口逐位相同的分块前向，另把导出点的块起点状态写进检查点池本层（8-bit 池就地量化）。"""
        from operators.recurrent.gdn.triton.chunk_export import chunk_gated_delta_rule_export_into

        if not context.is_prefill or initial_state is None:
            raise RuntimeError("GDN 前向中途导出只发生在已绑定 state 的 prefill")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("GDN 前向中途导出不能进入 CUDA graph capture")
        if self.checkpoint_recurrent_states.numel() == 0:
            raise RuntimeError("GDN 导出点需要已绑定检查点池")
        return chunk_gated_delta_rule_export_into(
            query,
            key,
            value,
            gate,
            beta,
            initial_state,
            context.cu_seqlens_q,
            context.gdn_exports.export_slot,
            self.checkpoint_recurrent_states,
            use_qk_l2norm_in_kernel=True,
            export_scales=self.checkpoint_recurrent_scales if self.checkpoint_recurrent_scales.numel() else None,
        )


class Qwen3_5MLP(nn.Module):
    def __init__(self, config: Qwen3_5TextConfig) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [config.intermediate_size, config.intermediate_size],
            bias=False,
        )
        self.down_proj = RowParallelLinear(config.intermediate_size, config.hidden_size, bias=False)
        self.act_fn = SiluAndMul()
        mlp_plans = {proj.execution_plan for proj in (self.gate_up_proj, self.down_proj)}
        self.input_quant_fused = (
            len(mlp_plans) == 1
            and next(iter(mlp_plans)) in (ExecutionPlan.W8A8_INT8, ExecutionPlan.W8A8_FP8)
            and all(proj.producer_fused for proj in (self.gate_up_proj, self.down_proj))
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_up_proj(hidden_states)))

    def forward_quantized(self, x_q: torch.Tensor, x_scale: torch.Tensor) -> torch.Tensor:
        if not self.input_quant_fused:
            raise RuntimeError("gate_up_proj / down_proj 必须同为同一 W8A8 执行方案的 producer-fused")
        gate_up = self.gate_up_proj.forward_quantized(x_q, x_scale)
        down_q, down_scale = self.act_fn.forward_quantized(gate_up)
        return self.down_proj.forward_quantized(down_q, down_scale)


class Qwen3_5DecoderLayer(nn.Module):
    """Qwen3.5 decoder layer。"""

    def __init__(self, config: Qwen3_5TextConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_type = config.layer_types[layer_idx]

        if self.layer_type == "linear_attention":
            self.linear_attn = Qwen3_5GatedDeltaNet(config, layer_idx)
            mixer = self.linear_attn
        elif self.layer_type == "full_attention":
            self.self_attn = Qwen3_5Attention(config)
            mixer = self.self_attn
        else:
            raise ValueError(f"未知 Qwen3.5 layer type: {self.layer_type!r}")

        self.mlp = Qwen3_5MLP(config)
        self.input_layernorm = Qwen3_5RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3_5RMSNorm(config.hidden_size, config.rms_norm_eps)

        norm_quantized = self.input_layernorm.execution_plan in (ExecutionPlan.W8A8_INT8, ExecutionPlan.W8A8_FP8)
        self.input_norm_fused = norm_quantized and mixer.input_quant_fused
        self.post_norm_fused = norm_quantized and self.mlp.input_quant_fused

    def _mix(self, positions: torch.Tensor, normalized: torch.Tensor) -> torch.Tensor:
        if self.layer_type == "linear_attention":
            return self.linear_attn(normalized)
        return self.self_attn(positions, normalized)

    def _mix_quantized(
        self,
        positions: torch.Tensor,
        x_q: torch.Tensor,
        x_scale: torch.Tensor,
    ) -> torch.Tensor:
        if self.layer_type == "linear_attention":
            return self.linear_attn.forward_quantized(x_q, x_scale)
        return self.self_attn.forward_quantized(positions, x_q, x_scale)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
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
                normalized, residual = (
                    self.input_layernorm(hidden_states),
                    hidden_states,
                )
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
        self.layers = nn.ModuleList(Qwen3_5DecoderLayer(config, i) for i in range(config.num_hidden_layers))
        self.norm = Qwen3_5RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(positions, hidden_states, residual)
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


class Qwen3_5ForCausalLM(nn.Module):
    """Qwen3.5 text-only language model。"""

    packed_modules_mapping: ClassVar[dict[str, tuple[str, int]]] = {
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
        "in_proj_qkv": ("in_proj_qkvz", 0),
        "in_proj_z": ("in_proj_qkvz", 1),
        "in_proj_b": ("in_proj_ba", 0),
        "in_proj_a": ("in_proj_ba", 1),
    }

    def __init__(self, config: Qwen3_5TextConfig) -> None:
        super().__init__()
        self.model = Qwen3_5Model(config)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        # tied 时整个 Parameter 对象别名到 embed_tokens.weight（而非只共享 .data）：
        # `named_parameters()` 按对象身份去重，strict loader 据此只要求 checkpoint 提供
        # 一份 embedding 张量——NotaMG 的 W8A8-Dynamic 之类 untied 产物则各自独立加载。
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    @staticmethod
    def map_checkpoint_weight_name(name: str) -> str | None:
        # vision tower 在不同产物里的命名不一致：这仓库自己整理过的文本产物（如
        # Qwen3.5-4B-W8A8-FP8）是顶层 model.visual.*；直接从 HF 原始 VLM checkpoint
        # 派生的产物（如 NotaMG/Qwen3.5-4B-W8A8-Dynamic）把 visual 嵌在
        # model.language_model.visual.* 下。text-only 模型两种都不需要，一并跳过。
        if name.startswith(("model.visual.", "model.language_model.visual.", "mtp.")):
            return None
        prefix = "model.language_model."
        return "model." + name[len(prefix) :] if name.startswith(prefix) else name

    def set_gdn_decode_frontend_backend(self, backend: str) -> int:
        if backend not in ("unfused", "cuda"):
            raise ValueError(f"未知 GDN decode frontend backend {backend!r}")
        return self._set_gdn_backend("decode_frontend_backend", backend)

    def set_gdn_prefill_conv_backend(self, backend: str) -> int:
        if backend not in ("torch", "fla"):
            raise ValueError(f"未知 GDN prefill conv backend {backend!r}")
        return self._set_gdn_backend("prefill_conv_backend", backend)

    def set_gdn_decode_core_backend(self, backend: str) -> int:
        if backend not in ("fla", "cuda"):
            raise ValueError(f"未知 GDN decode core backend {backend!r}")
        return self._set_gdn_backend("decode_core_backend", backend)

    def _set_gdn_backend(self, name: str, value: str) -> int:
        layers = 0
        for module in self.modules():
            if isinstance(module, Qwen3_5GatedDeltaNet):
                setattr(module, name, value)
                layers += 1
        return layers

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids, positions)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)

    def producer_fusion_capability(self) -> dict[str, bool]:
        """返回实际启用的 producer fusion。

        GDN 输出侧按 decode core backend 分成两段口径：
        `gdn_norm_out_proj` 只描述 standalone Gated RMSNorm→A8 producer，它覆盖 prefill，
        以及 core=fla 时的 decode；`gdn_decode_norm_in_core` 为真时，decode 的 Gated RMSNorm
        已在 CUDA core epilogue 内完成；`gdn_decode_quant_in_core` 为真时其后的 per-token 量化也在
        core 内完成（需 out_proj 为 producer 融合的 W8A8 且量化 backend 为 CUDA），否则是「独立量化 +
        同一 W8A8 GEMM」，不能把 decode 期差异归因到 `gdn_norm_out_proj`。
        该键由各层 ``decode_core_backend`` 推出，描述接线配置，不证明 GatedNorm 变体 kernel 已执行。
        """
        layers = list(self.model.layers)
        gdn = [layer.linear_attn for layer in layers if layer.layer_type == "linear_attention"]
        attention = [layer.self_attn for layer in layers if layer.layer_type == "full_attention"]
        post_fused = all(layer.post_norm_fused for layer in layers) if layers else False

        return {
            "gdn_norm_out_proj": (all(module.gdn_quant_fused for module in gdn) if gdn else False),
            "gdn_decode_norm_in_core": (
                all(module.decode_core_backend == "cuda" for module in gdn) if gdn else False
            ),
            "gdn_decode_conv_in_core": (
                all(module.decode_core_backend == "cuda" for module in gdn)
                and Qwen3_5GatedDeltaNet.decode_conv_in_core(torch.device("cuda", torch.cuda.current_device()))
                if gdn
                else False
            ),
            "gdn_decode_quant_in_core": (
                all(module.decode_core_backend == "cuda" and module.decode_quant_in_core() for module in gdn)
                if gdn
                else False
            ),
            "rmsnorm_qkv": (all(layer.input_norm_fused for layer in layers) if layers else False),
            "rmsnorm_gate_up": post_fused,
            "silu_mul_down": post_fused,
            "o_proj": (all(module.attention_quant_fused for module in attention) if attention else False),
        }
