"""Dependency-aware operator-family replay orchestration."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, Protocol

import torch

from benchmarks.timing import (
    ATTRIBUTION_FAMILIES,
    AttributionRow,
    TimingStats,
    measure_cuda_us,
)
from myvllm.engine.kv_quant import KVQuantMode, get_kv_quant_mode

FAMILY_ORDER = ATTRIBUTION_FAMILIES
_PROJECTION_ORDER = ("qkv", "o", "gate_up", "down")


@dataclass(frozen=True)
class ReplayCase:
    """一格 attribution workload 的强类型身份。"""

    case_id: str
    phase: Literal["prefill", "decode"]
    batch_size: int
    query_tokens: int
    context_tokens: int
    baseline_label: str
    execution_mode: Literal["eager", "cuda_graph"]

    def __post_init__(self) -> None:
        for name in ("case_id", "baseline_label"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if self.phase not in {"prefill", "decode"}:
            raise ValueError("phase must be prefill or decode")
        if self.execution_mode not in {"eager", "cuda_graph"}:
            raise ValueError("execution_mode must be eager or cuda_graph")
        for name in ("batch_size", "query_tokens"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if (
            isinstance(self.context_tokens, bool)
            or not isinstance(self.context_tokens, int)
            or self.context_tokens < 0
        ):
            raise ValueError("context_tokens must be a non-negative integer")


@dataclass(frozen=True)
class OperatorInvocation:
    """adapter 从真实模块图观察到的一次 operator dispatch。"""

    family: str
    subfamily: str | None
    layer_index: int | None
    shape_signature: dict[str, int | str]
    input_dtype: str
    weight_dtype: str
    kv_dtype: str
    backend: str
    required: bool = True

    def __post_init__(self) -> None:
        if self.family not in FAMILY_ORDER:
            raise ValueError(f"family must be one of {FAMILY_ORDER}")
        if self.subfamily is not None and (
            not isinstance(self.subfamily, str) or not self.subfamily.strip()
        ):
            raise ValueError("subfamily must be None or a non-empty string")
        if self.layer_index is not None and (
            isinstance(self.layer_index, bool)
            or not isinstance(self.layer_index, int)
            or self.layer_index < 0
        ):
            raise ValueError("layer_index must be None or a non-negative integer")
        if not isinstance(self.shape_signature, dict):
            raise ValueError("shape_signature must be an object")
        for name in ("input_dtype", "weight_dtype", "kv_dtype", "backend"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if type(self.required) is not bool:
            raise ValueError("required must be a boolean")


class OperatorReplayAdapter(Protocol):
    """真实模型或 fake graph 对 replay orchestration 暴露的最小边界。"""

    def describe(self, case: ReplayCase) -> Sequence[OperatorInvocation]: ...

    def run_family(self, family: str, case: ReplayCase) -> None: ...


@dataclass
class _PreparedCase:
    token_ids: torch.Tensor
    positions: torch.Tensor
    hidden: torch.Tensor
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    gate_up: torch.Tensor
    logits: torch.Tensor
    temperatures: torch.Tensor


class Qwen3ReplayAdapter:
    """从已加载的 Qwen3 runner 提取真实模块身份并执行 synthetic replay。"""

    def __init__(self, runner: object, *, seed: int) -> None:
        self.runner = runner
        self.model = getattr(runner, "model")
        self.backbone = getattr(self.model, "model")
        self.layers = tuple(getattr(self.backbone, "layers"))
        if not self.layers:
            raise ValueError("Qwen3 replay requires at least one decoder layer")
        self.seed = seed
        self._prepared: dict[ReplayCase, _PreparedCase] = {}
        self._active_case: ReplayCase | None = None
        config = getattr(runner, "config")
        if getattr(config, "quantization", None) not in ("w8a8_int8", "w8a8_fp8"):
            raise ValueError("Qwen3 replay requires compressed-tensors W8A8")

    @classmethod
    def from_engine(cls, engine: object, *, seed: int) -> "Qwen3ReplayAdapter":
        """接受 LLMEngine 或 ModelRunner，但不在这里加载第二份模型。"""
        runner = getattr(engine, "model_runner", engine)
        for name in ("model", "config", "sampler"):
            if not hasattr(runner, name):
                raise ValueError(f"engine runner is missing {name}")
        return cls(runner, seed=seed)

    def describe(self, case: ReplayCase) -> Sequence[OperatorInvocation]:
        """按 family 分组返回真实融合 dispatch、shape、dtype 与 backend 身份。"""
        self._validate_case_path(case)
        rows = case.batch_size * case.query_tokens
        model_dtype = _dtype_name(self.backbone.embed_tokens.weight.dtype)
        # 判档走 KVQuantMode：Config 会把 "int8" 规范化成 "int8_per_token_head"，
        # 字符串比较会让这里静默报成 FP16 路径。
        kv_mode = get_kv_quant_mode(self.runner.config.kvcache_dtype)
        configured_kv_dtype = _kv_payload_dtype_name(kv_mode, model_dtype)
        attention_kv_dtype = (
            model_dtype if case.phase == "prefill" else configured_kv_dtype
        )
        invocations: list[OperatorInvocation] = [
            OperatorInvocation(
                family="embedding",
                subfamily=None,
                layer_index=None,
                shape_signature={
                    "rows": rows,
                    "vocab": self.backbone.embed_tokens.weight.shape[0],
                    "hidden": self.backbone.embed_tokens.weight.shape[1],
                },
                input_dtype="int64",
                weight_dtype=model_dtype,
                kv_dtype="none",
                backend=type(self.backbone.embed_tokens).__name__,
            )
        ]
        for layer_index, layer in enumerate(self.layers):
            modules = (
                ("qkv", layer.self_attn.qkv_proj),
                ("o", layer.self_attn.o_proj),
                ("gate_up", layer.mlp.gate_up_proj),
                ("down", layer.mlp.down_proj),
            )
            for subfamily, module in modules:
                weight = module.weight
                invocations.append(
                    OperatorInvocation(
                        family="projection",
                        subfamily=subfamily,
                        layer_index=layer_index,
                        shape_signature={
                            "m": rows,
                            "k": weight.shape[1],
                            "n": weight.shape[0],
                            "fused_input": int(
                                bool(getattr(module, "producer_fused", False))
                            ),
                        },
                        input_dtype=(
                            "int8"
                            if getattr(module, "producer_fused", False)
                            else model_dtype
                        ),
                        weight_dtype=_dtype_name(weight.dtype),
                        kv_dtype="none",
                        backend=_linear_backend(module),
                    )
                )
        for layer_index, layer in enumerate(self.layers):
            attention = layer.self_attn
            for subfamily in ("q_norm", "k_norm", "rope"):
                module = (
                    attention.rotary_emb
                    if subfamily == "rope"
                    else getattr(attention, subfamily)
                )
                invocations.append(
                    OperatorInvocation(
                        family="qk_norm_rope",
                        subfamily=subfamily,
                        layer_index=layer_index,
                        shape_signature={
                            "rows": rows,
                            "q_heads": attention.num_heads,
                            "kv_heads": attention.num_kv_heads,
                            "head_dim": attention.head_dim,
                        },
                        input_dtype=model_dtype,
                        weight_dtype=(
                            model_dtype if subfamily != "rope" else "none"
                        ),
                        kv_dtype="none",
                        backend=type(module).__name__,
                    )
                )
        for layer_index, layer in enumerate(self.layers):
            attention = layer.self_attn
            invocations.append(
                OperatorInvocation(
                    family="attention",
                    subfamily=(
                        "fresh_prefill"
                        if case.phase == "prefill"
                        else "paged_decode"
                    ),
                    layer_index=layer_index,
                    shape_signature={
                        "batch": case.batch_size,
                        "query_tokens": case.query_tokens,
                        "context_tokens": case.context_tokens,
                        "q_heads": attention.num_heads,
                        "kv_heads": attention.num_kv_heads,
                        "head_dim": attention.head_dim,
                    },
                    input_dtype=model_dtype,
                    weight_dtype="none",
                    kv_dtype=attention_kv_dtype,
                    backend=getattr(self.runner.config, "attention_backend"),
                )
            )
        for layer_index, layer in enumerate(self.layers):
            for subfamily in ("input", "post_attention"):
                invocations.append(
                    OperatorInvocation(
                        family="residual_rmsnorm",
                        subfamily=subfamily,
                        layer_index=layer_index,
                        shape_signature={
                            "rows": rows,
                            "hidden": self.backbone.embed_tokens.weight.shape[1],
                            "fused_output": int(bool(getattr(layer, "w8a8", False))),
                        },
                        input_dtype=model_dtype,
                        weight_dtype=model_dtype,
                        kv_dtype="none",
                        backend="RMSNorm",
                    )
                )
        for layer_index, layer in enumerate(self.layers):
            intermediate = layer.mlp.down_proj.weight.shape[1]
            invocations.append(
                OperatorInvocation(
                    family="swiglu",
                    subfamily=None,
                    layer_index=layer_index,
                    shape_signature={
                        "rows": rows,
                        "intermediate": intermediate,
                        "fused_output": int(bool(getattr(layer, "w8a8", False))),
                    },
                    input_dtype=model_dtype,
                    weight_dtype="none",
                    kv_dtype="none",
                    backend=type(layer.mlp.act_fn).__name__,
                )
            )
        for layer_index, layer in enumerate(self.layers):
            attention = layer.self_attn
            invocations.append(
                OperatorInvocation(
                    family="kv_store",
                    subfamily=("fresh_prefill" if case.phase == "prefill" else "decode"),
                    layer_index=layer_index,
                    shape_signature={
                        "tokens": rows,
                        "kv_heads": attention.num_kv_heads,
                        "head_dim": attention.head_dim,
                        "block_size": getattr(self.runner, "block_size", 256),
                    },
                    input_dtype=model_dtype,
                    weight_dtype="none",
                    kv_dtype=configured_kv_dtype,
                    backend=_kv_store_backend_name(kv_mode),
                )
            )
        logits_rows = case.batch_size
        invocations.extend(
            [
                OperatorInvocation(
                    family="lm_head",
                    subfamily=None,
                    layer_index=None,
                    shape_signature={
                        "rows": logits_rows,
                        "hidden": self.model.lm_head.weight.shape[1],
                        "vocab": self.model.lm_head.weight.shape[0],
                    },
                    input_dtype=model_dtype,
                    weight_dtype=_dtype_name(self.model.lm_head.weight.dtype),
                    kv_dtype="none",
                    backend=type(self.model.lm_head).__name__,
                ),
                OperatorInvocation(
                    family="sampling",
                    subfamily="greedy",
                    layer_index=None,
                    shape_signature={
                        "batch": case.batch_size,
                        "vocab": self.model.lm_head.weight.shape[0],
                        "temperature_mode": "greedy",
                    },
                    input_dtype=model_dtype,
                    weight_dtype="none",
                    kv_dtype="none",
                    backend=type(self.runner.sampler).__name__,
                ),
            ]
        )
        # 物化随机输入、metadata 与 decode cache 发生在 runner 开始 CUDA timing 之前。
        self._prepare_case(case)
        return invocations

    @torch.inference_mode()
    def run_family(self, family: str, case: ReplayCase) -> None:
        """执行一个 family 的真实模块链；所有随机输入在首次 warmup 前物化。"""
        prepared = self._prepare_case(case)
        if family == "embedding":
            self.backbone.embed_tokens(prepared.token_ids)
        elif family == "projection":
            self._run_projection(prepared.hidden, prepared.positions)
        elif family == "qk_norm_rope":
            self._run_qk_norm_rope(prepared.q, prepared.k, prepared.positions)
        elif family == "attention":
            self._run_attention(case, prepared.q, prepared.k, prepared.v)
        elif family == "residual_rmsnorm":
            self._run_residual_rmsnorm(prepared.hidden)
        elif family == "swiglu":
            self._run_swiglu(prepared.gate_up)
        elif family == "kv_store":
            self._run_kv_store(prepared.k, prepared.v)
        elif family == "lm_head":
            self.model.compute_logits(prepared.hidden)
        elif family == "sampling":
            self.runner.sampler(prepared.logits, prepared.temperatures)
        else:
            raise ValueError(f"unknown family {family!r}")

    def path_identity(self) -> dict[str, int | str]:
        """在 timing 外读取 W8A8 计数器，形成可审计的平面身份字段。"""
        metrics = self.runner.get_w8a8_path_metrics()
        profile = getattr(self.runner, "w8a8_execution_profile", None)
        return {
            "model_class": type(self.model).__name__,
            "quantization": getattr(self.runner.config, "quantization"),
            "kv_dtype": getattr(self.runner.config, "kvcache_dtype"),
            "attention_backend": getattr(self.runner.config, "attention_backend"),
            "producer_fusion": int(
                bool(getattr(self.runner, "w8a8_producer_fusion", False))
            ),
            "profile_id": getattr(profile, "profile_id", None) or "not_configured",
            "fused_calls": metrics["fused"]["calls"],
            "fused_rows": metrics["fused"]["token_rows"],
            "unfused_calls": metrics["unfused"]["calls"],
            "unfused_rows": metrics["unfused"]["token_rows"],
        }

    def _validate_case_path(self, case: ReplayCase) -> None:
        kv_mode = get_kv_quant_mode(self.runner.config.kvcache_dtype)
        if kv_mode is KVQuantMode.FP8_PER_TOKEN_HEAD:
            raise ValueError(
                "operator replay does not support FP8 KV: its attribution config "
                "has no FP8 baseline label; refusing to replay it as FP16"
            )
        expected = (
            "w8a8_int8kv"
            if kv_mode is KVQuantMode.INT8_PER_TOKEN_HEAD
            else "w8a8_fp16kv"
        )
        if case.baseline_label != expected:
            raise ValueError(
                f"baseline_label {case.baseline_label!r} does not match "
                f"configured KV path {expected!r}"
            )

    def _prepare_case(self, case: ReplayCase) -> _PreparedCase:
        cached = self._prepared.get(case)
        if cached is not None:
            if self._active_case != case:
                self._activate_context(case, cached)
                self._active_case = case
            return cached
        self._validate_case_path(case)
        embedding_weight = self.backbone.embed_tokens.weight
        device = embedding_weight.device
        dtype = embedding_weight.dtype
        rows = case.batch_size * case.query_tokens
        generator = torch.Generator(device=device)
        generator.manual_seed(self.seed)
        hidden_size = embedding_weight.shape[1]
        attention = self.layers[0].self_attn
        intermediate = self.layers[0].mlp.down_proj.weight.shape[1]
        positions = torch.arange(
            case.query_tokens, dtype=torch.int64, device=device
        ).repeat(case.batch_size)
        prepared = _PreparedCase(
            token_ids=torch.randint(
                0,
                embedding_weight.shape[0],
                (rows,),
                dtype=torch.int64,
                device=device,
                generator=generator,
            ),
            positions=positions,
            hidden=torch.randn(
                rows,
                hidden_size,
                dtype=dtype,
                device=device,
                generator=generator,
            ),
            q=torch.randn(
                rows,
                attention.num_heads,
                attention.head_dim,
                dtype=dtype,
                device=device,
                generator=generator,
            ),
            k=torch.randn(
                rows,
                attention.num_kv_heads,
                attention.head_dim,
                dtype=dtype,
                device=device,
                generator=generator,
            ),
            v=torch.randn(
                rows,
                attention.num_kv_heads,
                attention.head_dim,
                dtype=dtype,
                device=device,
                generator=generator,
            ),
            gate_up=torch.randn(
                rows,
                2 * intermediate,
                dtype=dtype,
                device=device,
                generator=generator,
            ),
            logits=torch.randn(
                case.batch_size,
                self.model.lm_head.weight.shape[0],
                dtype=dtype,
                device=device,
                generator=generator,
            ),
            temperatures=torch.zeros(
                case.batch_size, dtype=torch.float32, device=device
            ),
        )
        self._prepared[case] = prepared
        self._activate_context(case, prepared)
        self._active_case = case
        self._initialize_decode_cache(case)
        return prepared

    def _activate_context(self, case: ReplayCase, prepared: _PreparedCase) -> None:
        from myvllm.utils.context import set_context

        device = prepared.hidden.device
        rows = case.batch_size * case.query_tokens
        block_size = getattr(self.runner, "block_size", 256)
        if case.phase == "prefill":
            cu = torch.arange(
                0,
                rows + 1,
                case.query_tokens,
                dtype=torch.int32,
                device=device,
            )
            set_context(
                True,
                cu,
                cu,
                case.query_tokens,
                case.query_tokens,
                torch.arange(rows, dtype=torch.int32, device=device),
            )
            return
        blocks_per_sequence = math.ceil(case.context_tokens / block_size)
        total_blocks = case.batch_size * blocks_per_sequence
        block_tables = torch.arange(
            total_blocks, dtype=torch.int32, device=device
        ).reshape(case.batch_size, blocks_per_sequence)
        slot_mapping = (
            block_tables[:, -1] * block_size
            + (case.context_tokens - 1) % block_size
        )
        set_context(
            False,
            slot_mapping=slot_mapping,
            context_lens=torch.full(
                (case.batch_size,),
                case.context_tokens,
                dtype=torch.int32,
                device=device,
            ),
            block_tables=block_tables,
        )

    def _initialize_decode_cache(self, case: ReplayCase) -> None:
        if case.phase != "decode":
            return
        block_size = getattr(self.runner, "block_size", 256)
        blocks = case.batch_size * math.ceil(case.context_tokens / block_size)
        for layer in self.layers:
            attention = getattr(layer.self_attn, "attn", None)
            if attention is None or not attention.k_cache.numel():
                continue
            if blocks > attention.k_cache.shape[0]:
                raise RuntimeError(
                    f"decode case requires {blocks} KV blocks, "
                    f"runner has {attention.k_cache.shape[0]}"
                )
            for cache in (attention.k_cache[:blocks], attention.v_cache[:blocks]):
                if cache.dtype == torch.int8:
                    cache.random_(-128, 128)
                else:
                    cache.normal_()
            # 缩放页填 1.0：回放只要求 payload 分布真实，缩放为单位值时反量化
            # 结果与 payload 同量级，不会把随机 int8 放大成 inf。
            for scale_cache in (
                getattr(attention, "k_scale_cache", None),
                getattr(attention, "v_scale_cache", None),
            ):
                if scale_cache is not None and scale_cache.numel():
                    scale_cache[:blocks].fill_(1.0)

    def _run_projection(
        self, hidden: torch.Tensor, positions: torch.Tensor
    ) -> None:
        x = hidden
        for layer in self.layers:
            qkv_proj = layer.self_attn.qkv_proj
            if getattr(qkv_proj, "producer_fused", False):
                x_q, x_scale, *_ = layer.input_layernorm.forward_quantized(x)
                qkv = qkv_proj.forward_quantized(x_q, x_scale)
            else:
                qkv = qkv_proj(x)
            o_input = qkv[:, : layer.self_attn.q_size]
            o = layer.self_attn.o_proj(o_input)
            gate_up_proj = layer.mlp.gate_up_proj
            if getattr(gate_up_proj, "producer_fused", False):
                gate_q, gate_scale, _ = (
                    layer.post_attention_layernorm.forward_quantized(o, x)
                )
                gate_up = gate_up_proj.forward_quantized(gate_q, gate_scale)
            else:
                gate_up = gate_up_proj(o)
            if getattr(layer.mlp.down_proj, "producer_fused", False):
                down_q, down_scale = layer.mlp.act_fn.forward_quantized(gate_up)
                x = layer.mlp.down_proj.forward_quantized(down_q, down_scale)
            else:
                x = layer.mlp.down_proj(layer.mlp.act_fn(gate_up))

    def _run_qk_norm_rope(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        positions: torch.Tensor,
    ) -> None:
        for layer in self.layers:
            attention = layer.self_attn
            q = attention.q_norm(q)
            k = attention.k_norm(k)
            q, k = attention.rotary_emb(positions, q, k)

    def _run_attention(
        self,
        case: ReplayCase,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> None:
        from operators.mini_flash_attention.triton.paged_decode_quantized import paged_decode_quantized
        from operators.mini_flash_attention.triton.decode import paged_decode_triton
        from operators.mini_flash_attention.triton.prefill import varlen_prefill_triton
        from myvllm.utils.context import get_context

        if getattr(self.runner.config, "attention_backend") != "triton":
            raise RuntimeError("operator attribution only supports explicit triton backend")
        context = get_context()
        for layer in self.layers:
            attention = layer.self_attn
            if case.phase == "prefill":
                q = varlen_prefill_triton(
                    q,
                    k,
                    v,
                    context.cu_seqlens_q,
                    context.cu_seqlens_k,
                    context.max_seqlen_q,
                    scale=attention.scaling,
                )
            elif (
                get_kv_quant_mode(self.runner.config.kvcache_dtype)
                is KVQuantMode.INT8_PER_TOKEN_HEAD
            ):
                module = attention.attn
                q = paged_decode_quantized(
                    q,
                    module.k_cache,
                    module.v_cache,
                    module.k_scale_cache,
                    module.v_scale_cache,
                    context.block_tables,
                    context.context_lens,
                    scale=attention.scaling,
                )
            else:
                module = attention.attn
                q = paged_decode_triton(
                    q,
                    module.k_cache,
                    module.v_cache,
                    context.block_tables,
                    context.context_lens,
                    scale=attention.scaling,
                )
            k = q[:, : attention.num_kv_heads]
            v = k

    def _run_residual_rmsnorm(self, hidden: torch.Tensor) -> None:
        x = hidden
        residual = None
        for layer in self.layers:
            if getattr(layer, "w8a8", False):
                if residual is None:
                    x_q, x_scale = layer.input_layernorm.forward_quantized(x)
                    residual = x
                else:
                    x_q, x_scale, residual = (
                        layer.input_layernorm.forward_quantized(x, residual)
                    )
                x = (x_q.float() * x_scale[:, None]).to(hidden.dtype)
                x_q, x_scale, residual = (
                    layer.post_attention_layernorm.forward_quantized(x, residual)
                )
                x = (x_q.float() * x_scale[:, None]).to(hidden.dtype)
            else:
                if residual is None:
                    x, residual = layer.input_layernorm(x), x
                else:
                    x, residual = layer.input_layernorm(x, residual)
                x, residual = layer.post_attention_layernorm(x, residual)

    def _run_swiglu(self, gate_up: torch.Tensor) -> None:
        dtype = self.backbone.embed_tokens.weight.dtype
        for layer in self.layers:
            if getattr(layer, "w8a8", False):
                x_q, x_scale = layer.mlp.act_fn.forward_quantized(gate_up)
                activated = (x_q.float() * x_scale[:, None]).to(dtype)
            else:
                activated = layer.mlp.act_fn(gate_up)
            gate_up = torch.cat((activated, activated), dim=-1)

    def _run_kv_store(self, k: torch.Tensor, v: torch.Tensor) -> None:
        from myvllm.engine.kv_backend import KVCacheStorage
        from myvllm.utils.context import get_context

        backend = self._kv_backend()
        context = get_context()
        for layer in self.layers:
            module = layer.self_attn.attn
            storage = KVCacheStorage(
                module.k_cache,
                module.v_cache,
                module.k_scale_cache if module.k_scale_cache.numel() else None,
                module.v_scale_cache if module.v_scale_cache.numel() else None,
                module.kv_score_sum if module.kv_score_sum.numel() else None,
            )
            backend._store(k, v, storage, context)

    @staticmethod
    def _kv_backend():
        from myvllm.engine.kv_backend import get_kv_backend

        return get_kv_backend()


def run_dependency_replay(
    adapter: OperatorReplayAdapter,
    case: ReplayCase,
    *,
    warmup: int,
    repeats: int,
) -> list[AttributionRow]:
    """按固定 family 顺序计时，并保留失败与未覆盖行。"""
    invocations = tuple(adapter.describe(case))
    _validate_invocation_order(invocations)
    grouped = {
        family: tuple(item for item in invocations if item.family == family)
        for family in FAMILY_ORDER
    }

    rows: list[AttributionRow] = []
    required_by_family: dict[str, bool] = {}
    for family in FAMILY_ORDER:
        family_invocations = grouped[family]
        required_by_family[family] = any(item.required for item in family_invocations)
        if case.execution_mode == "cuda_graph":
            rows.append(
                _row(
                    case,
                    family,
                    family_invocations,
                    warmup=warmup,
                    repeats=repeats,
                    status="not_covered",
                    error="family attribution is not covered for cuda_graph",
                )
            )
            continue
        if not family_invocations:
            rows.append(
                _row(
                    case,
                    family,
                    family_invocations,
                    warmup=warmup,
                    repeats=repeats,
                    status="not_covered",
                    error="adapter did not describe this family",
                )
            )
            continue
        try:
            stats = measure_cuda_us(
                lambda family=family: adapter.run_family(family, case),
                warmup=warmup,
                repeats=repeats,
            )
        except Exception as exc:
            rows.append(
                _row(
                    case,
                    family,
                    family_invocations,
                    warmup=warmup,
                    repeats=repeats,
                    status="failed",
                    error=str(exc) or repr(exc),
                )
            )
            continue
        rows.append(
            _row(
                case,
                family,
                family_invocations,
                warmup=warmup,
                repeats=repeats,
                status="ok",
                stats=stats,
            )
        )

    attributed_total_us = sum(
        row.median_us or 0.0
        for row in rows
        if row.status == "ok" and required_by_family[row.family]
    )
    if attributed_total_us > 0.0:
        rows = [
            replace(
                row,
                share=(row.median_us or 0.0) / attributed_total_us,
                attributed_total_us=attributed_total_us,
            )
            if row.status == "ok" and required_by_family[row.family]
            else row
            for row in rows
        ]
    return rows


def _row(
    case: ReplayCase,
    family: str,
    invocations: Sequence[OperatorInvocation],
    *,
    warmup: int,
    repeats: int,
    status: Literal["ok", "failed", "not_covered"],
    error: str | None = None,
    stats: TimingStats | None = None,
) -> AttributionRow:
    identity = _summarize_identity(invocations)
    return AttributionRow(
        schema_version=1,
        case_id=case.case_id,
        phase=case.phase,
        workload_path="fresh_prefill" if case.phase == "prefill" else "paged_decode",
        execution_mode=case.execution_mode,
        baseline_label=case.baseline_label,
        family=family,
        subfamily=identity["subfamily"],
        layer_count=identity["layer_count"],
        dispatch_count=len(invocations),
        shape_signature=identity["shape_signature"],
        input_dtype=identity["input_dtype"],
        weight_dtype=identity["weight_dtype"],
        kv_dtype=identity["kv_dtype"],
        backend=identity["backend"],
        warmup=warmup,
        repeats=repeats,
        samples_us=stats.samples_us if stats else (),
        median_us=stats.median_us if stats else None,
        p90_us=stats.p90_us if stats else None,
        share=None,
        attributed_total_us=None,
        status=status,
        error=error,
    )


def _summarize_identity(
    invocations: Sequence[OperatorInvocation],
) -> dict[str, object]:
    if not invocations:
        return {
            "subfamily": None,
            "layer_count": 0,
            "shape_signature": {"coverage": "not_covered"},
            "input_dtype": "unknown",
            "weight_dtype": "unknown",
            "kv_dtype": "unknown",
            "backend": "unknown",
        }
    subfamilies = tuple(
        dict.fromkeys(
            item.subfamily for item in invocations if item.subfamily is not None
        )
    )
    layer_indices = {
        item.layer_index for item in invocations if item.layer_index is not None
    }
    shapes = tuple(dict.fromkeys(_shape_text(item) for item in invocations))
    shape_signature: dict[str, int | str]
    if len(shapes) == 1:
        shape_signature = dict(invocations[0].shape_signature)
    else:
        shape_signature = {
            "shape_variants": len(shapes),
            "dispatch_shapes": ";".join(shapes),
        }
    if subfamilies:
        shape_signature["subfamilies"] = ",".join(subfamilies)
    return {
        "subfamily": subfamilies[0] if len(subfamilies) == 1 else None,
        "layer_count": len(layer_indices) if layer_indices else 1,
        "shape_signature": shape_signature,
        "input_dtype": _collapse(item.input_dtype for item in invocations),
        "weight_dtype": _collapse(item.weight_dtype for item in invocations),
        "kv_dtype": _collapse(item.kv_dtype for item in invocations),
        "backend": _collapse(item.backend for item in invocations),
    }


def _shape_text(invocation: OperatorInvocation) -> str:
    shape = ",".join(
        f"{key}={value}" for key, value in sorted(invocation.shape_signature.items())
    )
    prefix = f"{invocation.subfamily}:" if invocation.subfamily else ""
    return prefix + shape


def _dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def _kv_payload_dtype_name(kv_mode: KVQuantMode, model_dtype: str) -> str:
    """返回 replay 身份中实际分配的 KV payload dtype。"""
    if kv_mode is KVQuantMode.NONE:
        return model_dtype
    if kv_mode is KVQuantMode.INT8_PER_TOKEN_HEAD:
        return "int8"
    if kv_mode is KVQuantMode.FP8_PER_TOKEN_HEAD:
        return "float8_e4m3fn"
    raise AssertionError(f"unknown KV quant mode: {kv_mode!r}")


def _kv_store_backend_name(kv_mode: KVQuantMode) -> str:
    """返回存储 dispatch 的身份；FP8 必须在 case 验证阶段被显式拒绝。"""
    if kv_mode is KVQuantMode.NONE:
        return "Fp16KVBackend"
    if kv_mode is KVQuantMode.INT8_PER_TOKEN_HEAD:
        return "QuantizedKVBackend"
    if kv_mode is KVQuantMode.FP8_PER_TOKEN_HEAD:
        return "QuantizedKVBackend"
    raise AssertionError(f"unknown KV quant mode: {kv_mode!r}")


def _linear_backend(module: object) -> str:
    if getattr(module, "offline_w8a8", False):
        return "compressed-tensors"
    if getattr(module, "quantized", False):
        return "nano-int8"
    if getattr(module, "w4a16", False):
        return "w4a16"
    return "torch"


def _collapse(values) -> str:
    unique = tuple(dict.fromkeys(values))
    return unique[0] if len(unique) == 1 else ",".join(unique)


def _validate_invocation_order(
    invocations: Sequence[OperatorInvocation],
) -> None:
    family_indices = [FAMILY_ORDER.index(item.family) for item in invocations]
    if family_indices != sorted(family_indices):
        raise ValueError("adapter invocations must follow FAMILY_ORDER")
    projections_by_layer: dict[int | None, list[str | None]] = {}
    for invocation in invocations:
        if invocation.family == "projection":
            projections_by_layer.setdefault(invocation.layer_index, []).append(
                invocation.subfamily
            )
    for layer_index, subfamilies in projections_by_layer.items():
        if tuple(subfamilies) != _PROJECTION_ORDER:
            raise ValueError(
                "projection invocations must follow qkv, o, gate_up, down "
                f"for layer {layer_index}, actual={subfamilies}"
            )
