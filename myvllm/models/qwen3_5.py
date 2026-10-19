"""Qwen3.5 hybrid text backbone：full attention + GDN。"""

from functools import cache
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
    is_module_quantized,
)
from myvllm.layers.quant import fp8_quant_per_token, get_fp8_quant_backend
from myvllm.layers.rotary_embedding import get_rope
from myvllm.quant.scheme import ExecutionPlan
from myvllm.utils.context import get_context, use_context


@cache
def _is_rtx5090(device: torch.device) -> bool:
    return torch.cuda.get_device_name(device) == "NVIDIA GeForce RTX 5090"


class Qwen3_5RMSNorm(nn.Module):
    """Qwen3.5 1-centered RMSNorm。"""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.final_backend = "torch"
        self.execution_plan = get_execution_plan()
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

    def forward_final(self, x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        if self.final_backend == "cute":
            from operators.quant.cute import final_rmsnorm

            return final_rmsnorm(x, residual, self.weight, self.eps)
        output, _ = self(x, residual)
        return output

    def forward_quantized(self, x: torch.Tensor, residual: torch.Tensor | None = None):
        """融合 1-centered RMSNorm + per-token FP8 量化，保持 `weight_offset=1.0`。"""
        if self.execution_plan is ExecutionPlan.W8A8_FP8:
            backend = self.fp8_producer_backend
            if backend == "cuda":
                from operators.quant.cuda import rmsnorm_quantized_fp8
            else:
                raise ValueError(f"未知 RMSNorm producer backend: {backend!r}")
            return rmsnorm_quantized_fp8(x, self.weight, self.eps, residual, weight_offset=1.0)
        raise RuntimeError(f"forward_quantized 只支持 W8A8_FP8，实际 {self.execution_plan!r}")


class Qwen3_5RMSNormGated(nn.Module):
    """GDN per-head RMSNorm + SiLU gate。

    FP8 通过 CUDA 融合直接产出 A8。
    """

    def __init__(self, head_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(head_dim))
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

        # attention gate producer fusion 只有 CUDA 实现；未启用 producer 融合时保留模型算子路径。
        self.attention_quant_fused = self.o_proj.producer_fused and (
            self.o_proj.execution_plan is ExecutionPlan.W8A8_FP8 and get_w8a8_fp8_producer_backend() == "cuda"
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
        # 只有 Target 会绑定普通 decode 后端；MTP 递推仍复用 prefill/verify 的 Q/K 实现。
        self.decode_qkv_preprocess_backend: str | None = None
        self.torch_qk_replacement = None
        qkv_plans = {proj.execution_plan for proj in (self.q_proj, self.k_proj, self.v_proj)}
        self.input_quant_fused = (
            len(qkv_plans) == 1
            and next(iter(qkv_plans)) is ExecutionPlan.W8A8_FP8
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
        qk_preprocess = self.torch_qk_replacement
        if self.decode_qkv_preprocess_backend is not None and not get_context().is_prefill:
            if self.decode_qkv_preprocess_backend == "cuda":
                from operators.quant.cuda import qk_rmsnorm_rope

                qk_preprocess = qk_rmsnorm_rope
            else:
                qk_preprocess = None
        if qk_preprocess is not None:
            query, key = qk_preprocess(
                query, key, self.q_norm.weight, self.k_norm.weight, self.rotary_emb.cos_sin_cache, positions,
                self.rotary_emb.rotary_dim, self.q_norm.eps,
            )
        else:
            query = self.q_norm(query)
            key = self.k_norm(key)
            query, key = self.rotary_emb(positions, query, key)
        output = self.attn(query, key, value).view(-1, self.num_heads, self.head_dim)
        return self._project_output(output, gate)

    def _project_output(self, output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        if self.attention_quant_fused:
            from operators.quant.cuda import attention_gate_quantized_fp8

            output_q, output_scale = attention_gate_quantized_fp8(output, gate)
            return self.o_proj.forward_quantized(output_q.flatten(1), output_scale)
        return self.o_proj(output.flatten(1) * torch.sigmoid(gate.flatten(1)))


def _resolve_in_proj_merge_mode(quantize: bool) -> str:
    """量化投影用 merged，浮点 GDN 投影用 segmented。"""
    plan = get_execution_plan() if quantize else None
    if plan is None:
        return "segmented"
    if plan is ExecutionPlan.W8A8_FP8:
        return "merged"
    raise NotImplementedError(f"未定义执行方案 {plan} 的 merge_mode")


def _gdn_projection_quantized(layer_idx: int, name: str) -> bool:
    """按产物的 quantized_modules 判定 GDN 投影是否量化。

    集合由架构与 ignore 规则计算并注入进程；同一全局 dtype 下也可能有未量化投影。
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
            self.out_proj.execution_plan is ExecutionPlan.W8A8_FP8 and self.norm.fp8_quantized_output
        )

        # warmup 后由 HybridStatePool 绑定。
        self.conv_state_cache = torch.tensor([])
        self.recurrent_state_cache = torch.tensor([])
        # FP8 活动态时为本层缩放因子视图 (capacity, HV, V)，recurrent_state_cache 为 8-bit 负载；
        # FP32 活动态时为空，recurrent_state_cache 就是 FP32 状态。
        self.recurrent_scale_cache = torch.tensor([])
        # 本层在 GDN 检查点池里的视图，仅供 in_kernel 前向中途导出；由 HybridStateCheckpointPool 绑定。
        self.checkpoint_conv_states = torch.tensor([])
        self.checkpoint_recurrent_states = torch.tensor([])
        # FP8 检查点池时为本层缩放因子视图 (capacity, HV, V)，FP32 池时为空。
        self.checkpoint_recurrent_scales = torch.tensor([])

        # core 内 per-token 量化的计数器（int32，全 0、自复位）；只在 graph capture 之外分配或扩容，
        # 扩容时旧 buffer 留在 _retired_token_counters 里，已捕获的 graph 仍引用它们。
        self._token_counters = torch.tensor([], dtype=torch.int32)
        self._retired_token_counters: list[torch.Tensor] = []

        # decode frontend 只有 CUDA 实现；None 表示尚未由 set_gdn_decode_frontend_backend 绑定。
        self.verify_core_backend = "cuda"
        self.decode_frontend_backend = None
        self.decode_core_backend = "cuda"
        self.prefill_conv_backend = "torch"
        self.prefill_core_backend = "flashinfer"
        self.prefill_gate_backend = "torch"
        self.flashinfer_workspace = {}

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
        if plan is not ExecutionPlan.W8A8_FP8:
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

        x_q, x_scale = fp8_quant_per_token(hidden_states)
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
        if has_cache and (context.state_slots is None or context.state_slots.numel() != len(lengths)):
            raise RuntimeError("GDN state_slots 与序列数不一致")

        if self.prefill_conv_backend == "cuda":
            # kernel 按 slot 直接读写状态池，不经 index_select / index_copy_；数值口径同下方 torch 路径
            # （FP32 卷积先舍回 BF16 再 SiLU），两者逐位一致。
            if context.cu_seqlens_q is None:
                raise RuntimeError("CUDA prefill conv 需要 packed cu_seqlens_q")
            from operators.recurrent.gdn.cuda import causal_conv1d_prefill_varlen

            return causal_conv1d_prefill_varlen(
                mixed_qkv,
                self.conv1d.weight.squeeze(1),
                context.cu_seqlens_q,
                self.conv_state_cache if has_cache else None,
                context.state_slots if has_cache else None,
            )

        states = self.conv_state_cache.index_select(0, context.state_slots) if has_cache else None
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

    def _cute_decode_core(self, qkvz: torch.Tensor, ba: torch.Tensor, context) -> torch.Tensor:
        from operators.recurrent.gdn.cuda import causal_conv_update_packed
        from operators.recurrent.gdn.cute import gdn_decode_core_packed
        from operators.recurrent.gdn.cute.gated_norm import gated_norm

        if self.conv_state_cache.numel() == 0 or self.recurrent_state_cache.numel() == 0:
            raise RuntimeError("CuTe GDN core 需要已绑定 conv/recurrent state")
        slots, lengths = context.state_slots, context.query_lengths
        if lengths is None or len(lengths) != qkvz.size(0) or any(length != 1 for length in lengths):
            raise RuntimeError("CuTe GDN decode 要求每条序列 1 个 query token")
        if slots is None or slots.numel() != len(lengths):
            raise RuntimeError("GDN state_slots 与序列数不一致")

        qkv, z = self._split_qkvz(qkvz)
        mixed_qkv = causal_conv_update_packed(qkv, self.conv_state_cache, self.conv1d.weight.squeeze(1), slots,
                                              programmatic=True)
        raw = torch.empty_like(z, memory_format=torch.contiguous_format)
        gdn_decode_core_packed(mixed_qkv, ba, self.A_log, self.dt_bias, self.recurrent_state_cache, slots, out=raw)
        return self._project_gated_output(gated_norm(raw, z, self.norm.weight, out=raw, eps=self.norm.eps))

    @staticmethod
    def decode_conv_in_core(device: torch.device) -> bool:
        """单 token CUDA decode 是否把 causal conv 融进 core：需要 thread block cluster（cc >= 9.0）。

        这是按设备能力的显式选择，两条路径数值逐位相同；MTP verify 使用独立的分派规则。
        """
        return torch.cuda.get_device_capability(device)[0] >= 9

    def decode_quant_in_core(self) -> bool:
        """CUDA decode core 是否在 epilogue 内完成 out_proj 的 per-token 激活量化。

        条件与 `_project_gated_output` 的量化分支相同（out_proj 为 producer 融合的 W8A8），并要求对应的
        per-token 量化 backend 是 CUDA：core 内量化与 ``operators.quant.cuda`` 逐位一致。
        """
        if not self.gdn_quant_fused:
            return False
        if self.out_proj.execution_plan is ExecutionPlan.W8A8_FP8:
            return get_fp8_quant_backend() == "cuda"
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
        """返回 ``(query, key, value, qk_normalized)``；qk_normalized 为 True 时 Q/K 已做 L2 归一化。"""
        exports = get_context().gdn_exports
        if exports is not None:
            self._export_conv_states(projected_qkv, exports)
        # FlashInfer 原生支持 GVA，Q/K 保持 num_key_heads，不按 value head 复制。
        if self.prefill_conv_backend == "cuda":
            # 卷积直接写出连续 Q/K/V 并完成 Q/K L2 归一化（与 FlashInfer normalize_qk 逐位一致），
            # 省掉 split 视图进 FlashInfer 前的三次 .contiguous() 与独立 normalize_qk 的一次读写。
            query, key, value = self._cuda_causal_conv_qkv(projected_qkv)
            return query.unsqueeze(0), key.unsqueeze(0), value.unsqueeze(0), True
        mixed_qkv = self._causal_conv(projected_qkv)
        query, key, value = mixed_qkv.split((self.key_dim, self.key_dim, self.value_dim), dim=-1)
        return (
            query.view(1, -1, self.num_key_heads, self.key_head_dim),
            key.view(1, -1, self.num_key_heads, self.key_head_dim),
            value.view(1, -1, self.num_value_heads, self.value_head_dim),
            False,
        )

    def _cuda_causal_conv_qkv(self, projected_qkv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """CUDA 预填充卷积，直接返回 L2 归一化后的连续 Q/K 与连续 V（各为 ``(T, heads, 128)``）。"""
        context = get_context()
        lengths = context.query_lengths or (projected_qkv.shape[0],)
        if sum(lengths) != projected_qkv.shape[0]:
            raise ValueError(f"GDN query_lengths 覆盖 {sum(lengths)}/{projected_qkv.shape[0]} 个 token")
        has_cache = self.conv_state_cache.numel() > 0
        if has_cache and (context.state_slots is None or context.state_slots.numel() != len(lengths)):
            raise RuntimeError("GDN state_slots 与序列数不一致")
        if context.cu_seqlens_q is None:
            raise RuntimeError("CUDA prefill conv 需要 packed cu_seqlens_q")
        from operators.recurrent.gdn.cuda import causal_conv1d_prefill_varlen_qkv

        return causal_conv1d_prefill_varlen_qkv(
            projected_qkv,
            self.conv1d.weight.squeeze(1),
            context.cu_seqlens_q,
            self.conv_state_cache if has_cache else None,
            context.state_slots if has_cache else None,
            key_dim=self.key_dim,
            head_dim=self.key_head_dim,
            normalize_qk=True,
        )

    def _project_gated_output(self, output: torch.Tensor) -> torch.Tensor:
        """消费 CUDA core 已完成 Gated RMSNorm 的 BF16 输出。

        per-token scale 需要跨全部 value heads 归约，继续由现有 FP8 producer 负责；
        这里不能再调用 ``self.norm.forward_quantized``，否则会重复执行 norm 与 gate。
        ``gdn_quant_fused`` 两个分支调用同一组 per-token 量化与 W8A8 GEMM，只是量化调用位置
        不同；能力上报据此把这一段记为 ``gdn_decode_norm_in_core``，而非 producer 融合。
        量化在本模块内显式调用而不交给 ``out_proj.forward``，使这一量化点可被单独观测与断言。
        """
        flattened = output.flatten(1)
        if self.gdn_quant_fused:
            if self.out_proj.execution_plan is ExecutionPlan.W8A8_FP8:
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

    def _stage_verify_quant(self, verify) -> bool:
        # 5090 的 post-conv 对照只支持把这两个满长桶的 FP8 量化移出 core，
        # 不把微基准结论外推到其它状态格式、模型几何或短验证步。
        batch, width = verify.out_slots.shape
        return (
            batch in (1, 4) and width == 5 and verify.num_rows == batch * width
            and self.recurrent_state_cache.dtype == torch.bfloat16
            and (self.num_key_heads, self.num_value_heads, self.key_head_dim, self.value_head_dim) == (16, 32, 128, 128)
            and _is_rtx5090(verify.out_slots.device)
        )

    def _verify_forward(self, qkvz: torch.Tensor, ba: torch.Tensor, verify) -> torch.Tensor:
        """MTP 验证步：批首验证行逐位置推进并写 k+1 个状态槽，批尾 prefill 行走原路径。"""
        from operators.recurrent.gdn.cuda import (
            causal_conv_update_packed_multi,
            gdn_decode_core_gated_norm_multi_packed,
        )

        if self.conv_state_cache.numel() == 0 or self.recurrent_state_cache.numel() == 0:
            raise RuntimeError("MTP 验证步需要已绑定 conv/recurrent state")
        rows = verify.num_rows
        projected_qkv, z = self._split_qkvz(qkvz[:rows])
        # 只对同卡验过的完整 B1T5 桶分派，不读 device metadata；短步及其它 backend 保持原链。
        fused_conv = (self.verify_core_backend == "cute" and rows == 5 and verify.out_slots.shape == (1, 5)
                      and _is_rtx5090(projected_qkv.device))
        taps = self.conv1d.weight.squeeze(1)
        if not fused_conv:
            mixed_qkv = causal_conv_update_packed_multi(
                projected_qkv, self.conv_state_cache, taps, verify.state_slots, verify.out_slots,
                verify.verify_cu, programmatic=True,
            )
        state_scale = self.recurrent_scale_cache if self.recurrent_scale_cache.numel() else None
        if fused_conv:
            from operators.recurrent.gdn.cute.kernel import verify5_conv_gated

            raw = torch.empty_like(z, memory_format=torch.contiguous_format)
            verified = self._project_gated_output(verify5_conv_gated(
                projected_qkv, ba[:rows], z, self.A_log, self.dt_bias, self.recurrent_state_cache,
                verify.state_slots, verify.out_slots, verify.verify_cu, self.conv_state_cache, taps,
                self.norm.weight, out=raw, norm_eps=self.norm.eps,
            ))
        elif self.verify_core_backend == "cute":
            from operators.recurrent.gdn.cute import gdn_decode_core_simt_multi_packed
            from operators.recurrent.gdn.cute.gated_norm import gated_norm

            raw = torch.empty_like(z, memory_format=torch.contiguous_format)
            gdn_decode_core_simt_multi_packed(
                mixed_qkv, ba[:rows], self.A_log, self.dt_bias, self.recurrent_state_cache,
                verify.state_slots, verify.out_slots, verify.verify_cu, out=raw,
            )
            verified = self._project_gated_output(gated_norm(raw, z, self.norm.weight, out=raw, eps=self.norm.eps))
        elif self.decode_quant_in_core() and not self._stage_verify_quant(verify):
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

        if not context.is_prefill:
            if self.decode_core_backend == "cute":
                return self._cute_decode_core(qkvz, ba, context)
            if self.decode_core_backend == "cuda":
                return self._cuda_decode_core(qkvz, ba, context)
            raise RuntimeError(f"未知 GDN decode core backend {self.decode_core_backend!r}")

        # 以下只剩预填充（含混批里的 decode 行，它们按长度 1 的序列走分块 kernel）。
        projected_qkv, z = self._split_qkvz(qkvz)
        query, key, value, qk_normalized = self._unfused_frontend(projected_qkv)

        if self.prefill_gate_backend == "cute":
            from operators.recurrent.gdn.cute.prefill_gate import prefill_gate_beta

            gate, beta = prefill_gate_beta(ba, self.A_log, self.dt_bias)
        else:
            b, a = ba.split(self.num_value_heads, dim=-1)
            beta = b.sigmoid().view(1, -1, self.num_value_heads)
            gate = (-self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)).view(1, -1, self.num_value_heads)

        if self.prefill_core_backend != "flashinfer":
            raise RuntimeError(f"GDN 预填充只有 FlashInfer 实现，当前 prefill_core_backend={self.prefill_core_backend!r}")
        has_cache = self.recurrent_state_cache.numel() > 0
        # FlashInfer 按 state_slots 行直接读写活动状态池（含 8-bit 编解码）。
        if context.gdn_exports is not None:
            output, _ = self._chunk_with_exports(query, key, value, gate, beta, context, qk_normalized)
        else:
            from operators.recurrent.gdn.flashinfer_chunk import chunk_gated_delta_rule_flashinfer

            output, _ = chunk_gated_delta_rule_flashinfer(
                query, key, value, gate, beta, None, context.cu_seqlens_q,
                query_lengths=context.query_lengths, workspace=self.flashinfer_workspace,
                use_qk_l2norm_in_kernel=not qk_normalized,
                state_pool=self.recurrent_state_cache if has_cache else None,
                state_pool_scales=self.recurrent_scale_cache if self.recurrent_scale_cache.numel() else None,
                state_pool_rows=context.state_slots if has_cache else None,
            )
        return self._project_output(output, z)

    def _chunk_with_exports(self, query, key, value, gate, beta, context, qk_normalized=False):
        """FlashInfer 前向，并把块起点状态写进检查点池本层。"""
        from operators.recurrent.gdn.flashinfer_chunk import chunk_gated_delta_rule_flashinfer

        if not context.is_prefill or self.recurrent_state_cache.numel() == 0:
            raise RuntimeError("GDN 前向中途导出只发生在已绑定 state 的 prefill")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("GDN 前向中途导出不能进入 CUDA graph capture")
        if self.checkpoint_recurrent_states.numel() == 0:
            raise RuntimeError("GDN 导出点需要已绑定检查点池")
        return chunk_gated_delta_rule_flashinfer(
            query,
            key,
            value,
            gate,
            beta,
            None,
            context.cu_seqlens_q,
            context.gdn_exports.export_slot,
            self.checkpoint_recurrent_states,
            use_qk_l2norm_in_kernel=not qk_normalized,
            export_scales=self.checkpoint_recurrent_scales if self.checkpoint_recurrent_scales.numel() else None,
            query_lengths=context.query_lengths,
            export_rows=context.gdn_exports.slots,
            export_plan=getattr(context.gdn_exports, "flashinfer_plan", None),
            workspace=self.flashinfer_workspace,
            state_pool=self.recurrent_state_cache,
            state_pool_scales=self.recurrent_scale_cache if self.recurrent_scale_cache.numel() else None,
            state_pool_rows=context.state_slots,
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
            and next(iter(mlp_plans)) is ExecutionPlan.W8A8_FP8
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

        norm_quantized = self.input_layernorm.execution_plan is ExecutionPlan.W8A8_FP8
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
        return self.norm.forward_final(hidden_states, residual)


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
        # 共享 Parameter 而非仅 .data，让 strict loader 按对象去重，只要求一份 embedding。
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    @staticmethod
    def map_checkpoint_weight_name(name: str) -> str | None:
        # text-only 主模型跳过两种命名的视觉权重及独立加载的 MTP 权重。
        if name.startswith(("model.visual.", "model.language_model.visual.", "mtp.")):
            return None
        prefix = "model.language_model."
        return "model." + name[len(prefix) :] if name.startswith(prefix) else name

    def set_gdn_decode_frontend_backend(self, backend: str) -> int:
        if backend != "cuda":
            raise ValueError(f"未知 GDN decode frontend backend {backend!r}")
        return self._set_gdn_backend("decode_frontend_backend", backend)

    def set_gdn_prefill_conv_backend(self, backend: str) -> int:
        if backend not in ("torch", "cuda"):
            raise ValueError(f"未知 GDN prefill conv backend {backend!r}")
        return self._set_gdn_backend("prefill_conv_backend", backend)

    def set_gdn_prefill_gate_backend(self, backend: str) -> int:
        if backend not in ("torch", "cute"):
            raise ValueError(f"未知 GDN prefill gate backend {backend!r}")
        return self._set_gdn_backend("prefill_gate_backend", backend)

    def set_gdn_prefill_core_backend(self, backend: str) -> int:
        if backend != "flashinfer":
            raise ValueError(f"未知 GDN prefill core backend {backend!r}")
        # 所有层在同一流串行消费输出；共享工作区避免每层保留 M 份 FP32 检查点造成显存倍增。
        workspace = {}
        for module in self.modules():
            if isinstance(module, Qwen3_5GatedDeltaNet):
                module.flashinfer_workspace = workspace
        return self._set_gdn_backend("prefill_core_backend", backend)

    def set_decode_qkv_preprocess_backend(self, backend: str) -> int:
        if backend not in ("cuda", "unfused"):
            raise ValueError(f"未知 decode QKV 预处理 backend {backend!r}")
        layers = 0
        for module in self.modules():
            if isinstance(module, Qwen3_5Attention):
                if backend == "cuda" and module.q_norm.eps != module.k_norm.eps:
                    raise ValueError("融合 Q/K norm 要求 q_norm 与 k_norm 的 eps 相同")
                module.decode_qkv_preprocess_backend = backend
                layers += 1
        return layers

    def _check_cute_gdn_core(self) -> None:
        for layer in self.modules():
            if isinstance(layer, Qwen3_5GatedDeltaNet) and (
                (layer.num_key_heads, layer.num_value_heads, layer.key_head_dim, layer.value_head_dim)
                != (16, 32, 128, 128) or layer.norm.weight.dtype != torch.bfloat16
            ):
                raise ValueError("CuTe GDN core 要求 BF16 与 16/32 个 128 维 QK/V heads")

    def set_gdn_verify_core_backend(self, backend: str) -> int:
        if backend not in ("cuda", "cute"):
            raise ValueError(f"未知 GDN Verify backend {backend!r}")
        if backend == "cute":
            self._check_cute_gdn_core()
        return self._set_gdn_backend("verify_core_backend", backend)

    def set_gdn_decode_core_backend(self, backend: str) -> int:
        if backend not in ("cuda", "cute"):
            raise ValueError(f"未知 GDN decode core backend {backend!r}")
        if backend == "cute":
            self._check_cute_gdn_core()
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
        """报告融合接线配置，不证明对应 kernel 已实际执行。

        gdn_norm_out_proj 表示独立归一化量化，覆盖 prefill 路径；
        gdn_decode_norm_in_core / gdn_decode_quant_in_core 分别表示 CUDA core 内融合归一化 / 量化。
        后者需 W8A8 out_proj 融合且量化后端为 CUDA，否则仍独立量化后调用同一 GEMM。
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
