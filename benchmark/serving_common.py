"""Serving 与相邻 benchmark（prefix cache、ARC 论文实验、eviction 诊断）共用的基础
设施：stage/workload 解析、引擎旋钮、prompt 与 warmup helper、调度压力探针、KV 池
一致性校验、worker 失败诊断与通用渲染 helper。

不判定 SLO、容量或吞吐结论——那些收敛在 `serving_metrics.py`；本模块只提供构建
被测系统与描述其观测状态所需的可复用零件，因此不 import `serving_metrics`。
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from random import Random
from typing import Any

from myvllm.config import Config
from myvllm.preflight import _OPERATOR_BACKEND_ALIASES

_CELL_ERRORS = (RuntimeError, AssertionError, MemoryError, ValueError)

# 枚举值由 CLI 与 --stage 解析共用：两处各写一份迟早会漂移，而消融表最怕的就是
# 某一级悄悄跑了个和标签不符的配置。
_QUANT_CHOICES = ("none", "w8a8", "w8a8_fp8")
_KV_DTYPE_CHOICES = ("fp16", "int8", "int8_per_token_head", "fp8_per_token_head")
_ATTENTION_CHOICES = ("triton", "flash_attn", "cuda")
_OPERATOR_CHOICES = ("cutlass", "cuda", "triton")
# Level 2 抢占后的恢复方式；hybrid_swap 只有 Qwen3.5 text-only + eager + TP=1 可选。
_RECOVERY_CHOICES = ("recompute", "hybrid_swap")
# 与 `myvllm/config.py` 的 `prefix_cache_eviction_policy` 校验保持同一组取值。
_PREFIX_POLICY_CHOICES = ("legacy", "lru", "arc")

# 引擎旋钮的固定默认值。**不得改成由到达率/并发阶梯推导**：`max_num_batched_tokens`
# 同时决定 `ModelRunner.warmup_model` 的探测批形状，而 `GPUWorker` 的资源分配用那次
# warmup 的 activation 峰值去除 KV 预算，于是把自变量接到构建期上会让被测系统在
# 阶梯中途变掉。
_DEFAULT_MAX_NUM_BATCHED_TOKENS = 8192
_DEFAULT_MAX_NUM_SEQS = 64

# 具名 workload：短请求让系统先撞 compute/scheduling，长请求才可能撞 KV 容量。
_WORKLOADS: dict[str, tuple[int, int]] = {
    "short": (512, 256),
    "long": (4096, 256),
}
_DEFAULT_WORKLOAD = "short"
_DEFAULT_STAGE_LABEL = "default"

# CLI 的 --slo-ttft-ms/--slo-tpot-ms 缺省值；每个具名 workload 各自的目标见
# `bench_serving.py` 的 `_WORKLOAD_SLO` — 阈值是判读参数，不属于本模块的构建期职责。
_DEFAULT_SLO_TTFT_MS = 500.0
_DEFAULT_SLO_TPOT_MS = 30.0

# 瓶颈判定阈值：达到即认为该资源已被打满。取 0.9 而不是 1.0，因为 block 粒度与
# chunked prefill 的收尾都会让峰值差一点点到不了满。
_KV_SATURATED = 0.9
_TOKEN_BUDGET_SATURATED = 0.9

# KV 池跨格的相对极差容差。实测同配置各格仍有约 0.3% 漂移（warmup 的 activation
# 峰值本身不是逐字节确定的），逐字节相等会把每次运行都标成不一致，噪声淹没真信号。
_CAPACITY_TOLERANCE = 0.02


def parse_int_list(text: str, *, name: str) -> list[int]:
    """解析逗号分隔正整数列表；重复值直接拒绝，避免同一格覆盖结果。"""
    try:
        values = [int(item) for item in text.split(",") if item]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{name} 必须是逗号分隔整数：{text!r}") from exc
    if not values or any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError(f"{name} 必须是非空正整数列表：{text!r}")
    if len(set(values)) != len(values):
        raise argparse.ArgumentTypeError(f"{name} 不能包含重复值：{values!r}")
    return values


def parse_seed_list(text: str, *, name: str = "seeds") -> list[int]:
    """解析非负整数 seed 列表；0 是默认且合法的随机数种子。"""
    try:
        values = [int(item) for item in text.split(",") if item]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{name} 必须是逗号分隔整数：{text!r}") from exc
    if not values or any(value < 0 for value in values):
        raise argparse.ArgumentTypeError(f"{name} 必须是非空非负整数列表：{text!r}")
    if len(set(values)) != len(values):
        raise argparse.ArgumentTypeError(f"{name} 不能包含重复值：{values!r}")
    return values


def parse_float_list(text: str, *, name: str) -> list[float]:
    """解析逗号分隔正浮点列表；重复值直接拒绝，避免同一格覆盖结果。"""
    import math

    try:
        values = [float(item) for item in text.split(",") if item]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{name} 必须是逗号分隔数字：{text!r}") from exc
    if not values or any(value <= 0 or not math.isfinite(value) for value in values):
        raise argparse.ArgumentTypeError(f"{name} 必须是非空正数列表：{text!r}")
    if len(set(values)) != len(values):
        raise argparse.ArgumentTypeError(f"{name} 不能包含重复值：{values!r}")
    return values


# --- stage 解析与引擎旋钮 --------------------------------------------------------


@dataclass(frozen=True)
class StageSpec:
    """消融阶梯的一级：一组固定引擎配置，跑与其它级完全相同的负载。

    字段缺省时继承顶层 CLI 的同名参数，所以阶梯里只需写出「本级新增的那个变量」。
    非目标变量（prompt/output 长度、seed、到达率/duration 阶梯）刻意不提供 per-stage
    入口：跨级相同应由结构保证，而不是靠调用者每次自觉写对。
    """

    label: str
    model: str
    quantization: str  # "none" 表示原精度权重
    kvcache_dtype: str
    attention_backend: str
    operator_backend: str
    kv_eviction_min_retained_tokens: int | None
    kv_eviction_recent_window: int
    preemption_recovery: str = "recompute"
    # 与 Config 默认一致；开/关对照只需在关的那一级写 `watermark=0`。
    preemption_watermark: bool = True
    hybrid_swap_max_checkpoints: int = 1
    # KV/GDN 共用 pinned host 页池的总字节预算；hybrid_swap 级必须显式设置。
    hybrid_swap_host_bytes: int | None = None
    # V3-A prefix checkpoint 的 host 层是独立预算；四臂对照通过这些字段只改变
    # capture/restore 机制，不改变 workload、KV pool 或模型执行后端。
    hybrid_state_host_bytes: int = 0
    hybrid_state_host_staging_slots: int = 2
    hybrid_state_host_lookup: bool = True
    hybrid_state_host_sync_restore: bool = False
    hybrid_state_cache_slots: int = 8
    hybrid_state_cache_interval: int = 512
    # prefix cache 的块回收策略。它与 host 检查点层是两条独立的复用路径（前者管
    # HBM 里可回收的 KV 前缀块，后者管 GDN 状态的换出），必须能各自单独变一档，
    # 否则表里只会有「两条一起开」的合成收益。
    prefix_cache_eviction_policy: str = "lru"
    # 融合与 GEMM 轴。Config 的默认值不是"关闭"（`w8a8_producer_fusion` 默认 True、
    # `gdn_decode_frontend_backend` 默认 "unfused"），所以声称"跑在同一条 FP8 stack
    # 上"的对照必须把它们显式写出来，否则不同表实际跑的是不同路径。
    # W8A8 专属的三个字段默认 None = 不传：原精度 stage 带上它们会被 Config 拒绝。
    gdn_decode_frontend_backend: str = "unfused"
    w8a8_producer_fusion: bool | None = None
    w8a8_fp8_producer_backend: str | None = None
    w8a8_fp8_gemm_backend: str | None = None

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def _engine_kwargs_for_stage(stage: StageSpec) -> dict[str, Any]:
    """显式传递 stage 的后端选择，不能把 CLI 默认误当作 Config 默认。"""
    kwargs: dict[str, Any] = {
        "attention_backend": stage.attention_backend,
        "operator_backend": stage.operator_backend,
    }
    if stage.kv_eviction_min_retained_tokens is not None:
        kwargs.update(
            kv_eviction_min_retained_tokens=stage.kv_eviction_min_retained_tokens,
            kv_eviction_recent_window=stage.kv_eviction_recent_window,
        )
    # 抢占恢复方式是消融轴本身，两级都必须显式传，否则「另一级用的是 Config 默认」
    # 会让对照失去意义。prefix cache 不在这里关：Qwen3.5 两档都要求它为 False，
    # 把它挂成某一档的副作用会让两级相差两个变量，正是 stage 机制要防的事。
    kwargs["preemption_recovery"] = stage.preemption_recovery
    kwargs["preemption_watermark"] = stage.preemption_watermark
    kwargs["hybrid_swap_max_checkpoints"] = stage.hybrid_swap_max_checkpoints
    if stage.hybrid_swap_host_bytes is not None:
        kwargs["hybrid_swap_host_bytes"] = stage.hybrid_swap_host_bytes
    kwargs.update(
        hybrid_state_host_bytes=stage.hybrid_state_host_bytes,
        hybrid_state_host_staging_slots=stage.hybrid_state_host_staging_slots,
        hybrid_state_host_lookup=stage.hybrid_state_host_lookup,
        hybrid_state_host_sync_restore=stage.hybrid_state_host_sync_restore,
        hybrid_state_cache_slots=stage.hybrid_state_cache_slots,
        hybrid_state_cache_interval=stage.hybrid_state_cache_interval,
        prefix_cache_eviction_policy=stage.prefix_cache_eviction_policy,
        # GDN frontend 不是 W8A8 专属，两档都必须显式传：留给 Config 默认会让
        # 「另一档用的是默认值」成为一个未声明的差异。
        gdn_decode_frontend_backend=stage.gdn_decode_frontend_backend,
    )
    # W8A8 专属字段只在被显式设置时才传。Config 对原精度路径会直接拒绝这些键，
    # 因此"没设"必须表现为"不出现"，而不是"传一个看似无害的默认值"。
    for name in ("w8a8_producer_fusion", "w8a8_fp8_producer_backend", "w8a8_fp8_gemm_backend"):
        value = getattr(stage, name)
        if value is not None:
            kwargs[name] = value
    return kwargs


def _resolved_backend_fields(
    config, *, requested_attention_backend: str, requested_operator_backend: str
) -> dict[str, Any]:
    """从真实 Config 回填执行路径，并拒绝请求值与解析值漂移。"""
    # 复用 preflight 的唯一别名表，避免 benchmark 对请求值作出与 Config 不同的
    # canonicalization。`config` 可以是轻量 fake，不能从实例类型取这份解析契约。
    requested_operator_backend = _OPERATOR_BACKEND_ALIASES.get(
        requested_operator_backend, requested_operator_backend
    )
    mismatches = {
        name: (requested, getattr(config, name))
        for name, requested in (
            ("attention_backend", requested_attention_backend),
            ("operator_backend", requested_operator_backend),
        )
        if getattr(config, name) != requested
    }
    if mismatches:
        raise RuntimeError(f"stage 请求与实际 Config 后端不一致：{mismatches}")
    fields = {
        "attention_backend": config.attention_backend,
        "operator_backend": config.operator_backend,
        "decode_qkv_preprocess_backend": config.decode_qkv_preprocess_backend,
        "resolved_quantization": config.quantization,
        # 融合轴必须回填：只记 attention/operator backend，结果表看不出这一格
        # 到底开没开 GDN frontend 与 producer 融合。
        "gdn_decode_frontend_backend": config.gdn_decode_frontend_backend,
        "gdn_decode_core_backend": config.gdn_decode_core_backend,
        "w8a8_producer_fusion": config.w8a8_producer_fusion,
        # host checkpoint 与抢占恢复轴同样从真实 Config 取，而不是回显请求值：
        # 回显请求值等于让结果自证"我按你说的跑了"，那正是这个函数要防的事。
        "preemption_recovery": config.preemption_recovery,
        "preemption_watermark": config.preemption_watermark,
        "enable_prefix_cache": config.enable_prefix_cache,
        "hybrid_state_host_bytes": config.hybrid_state_host_bytes,
        "hybrid_state_host_staging_slots": config.hybrid_state_host_staging_slots,
        "hybrid_state_host_lookup": config.hybrid_state_host_lookup,
        "hybrid_state_host_sync_restore": config.hybrid_state_host_sync_restore,
        "hybrid_state_cache_slots": config.hybrid_state_cache_slots,
        "hybrid_state_cache_interval": config.hybrid_state_cache_interval,
        "hybrid_state_checkpoint_dtype": config.hybrid_state_checkpoint_dtype,
        "hybrid_state_materialization": config.hybrid_state_materialization,
        "hybrid_state_active_dtype": config.hybrid_state_active_dtype,
        "quantized_prefill_backend": config.quantized_prefill_backend,
        "prefix_cache_eviction_policy": config.prefix_cache_eviction_policy,
    }
    # Config 必须保存所有模式的默认值，但 benchmark manifest 只记录本次运行真正可达的
    # backend；否则 W8A8 INT8 结果会看起来像使用了完全无关的 FP8-weight producer。
    if config.quantization == "w8a8_int8":
        fields.update(
            w8a8_int8_gemm_backend=config.w8a8_int8_gemm_backend,
            w8a8_int8_producer_backend=config.w8a8_int8_producer_backend,
        )
    elif config.quantization == "w8a8_fp8":
        fields.update(
            w8a8_fp8_gemm_backend=config.w8a8_fp8_gemm_backend,
            w8a8_fp8_producer_backend=config.w8a8_fp8_producer_backend,
        )
    return fields


# --stage 的短键 → StageSpec 字段。短键是给命令行手写用的，字段名同时也接受。
_STAGE_FIELDS: dict[str, str] = {
    "model": "model",
    "quant": "quantization",
    "quantization": "quantization",
    "kv": "kvcache_dtype",
    "kvcache_dtype": "kvcache_dtype",
    "attn": "attention_backend",
    "attention_backend": "attention_backend",
    "op": "operator_backend",
    "operator_backend": "operator_backend",
    "evict": "kv_eviction_min_retained_tokens",
    "evict_window": "kv_eviction_recent_window",
    "recovery": "preemption_recovery",
    "preemption_recovery": "preemption_recovery",
    "watermark": "preemption_watermark",
    "preemption_watermark": "preemption_watermark",
    "swap_checkpoints": "hybrid_swap_max_checkpoints",
    "hybrid_swap_max_checkpoints": "hybrid_swap_max_checkpoints",
    "swap_host_bytes": "hybrid_swap_host_bytes",
    "hybrid_swap_host_bytes": "hybrid_swap_host_bytes",
    "host_bytes": "hybrid_state_host_bytes",
    "hybrid_state_host_bytes": "hybrid_state_host_bytes",
    "host_staging_slots": "hybrid_state_host_staging_slots",
    "hybrid_state_host_staging_slots": "hybrid_state_host_staging_slots",
    "host_lookup": "hybrid_state_host_lookup",
    "hybrid_state_host_lookup": "hybrid_state_host_lookup",
    "host_sync_restore": "hybrid_state_host_sync_restore",
    "hybrid_state_host_sync_restore": "hybrid_state_host_sync_restore",
    "cache_slots": "hybrid_state_cache_slots",
    "hybrid_state_cache_slots": "hybrid_state_cache_slots",
    "cache_interval": "hybrid_state_cache_interval",
    "hybrid_state_cache_interval": "hybrid_state_cache_interval",
    "prefix_policy": "prefix_cache_eviction_policy",
    "prefix_cache_eviction_policy": "prefix_cache_eviction_policy",
    "gdn": "gdn_decode_frontend_backend",
    "gdn_decode_frontend_backend": "gdn_decode_frontend_backend",
    "producer_fusion": "w8a8_producer_fusion",
    "w8a8_producer_fusion": "w8a8_producer_fusion",
    "fp8_producer": "w8a8_fp8_producer_backend",
    "w8a8_fp8_producer_backend": "w8a8_fp8_producer_backend",
    "fp8_gemm": "w8a8_fp8_gemm_backend",
    "w8a8_fp8_gemm_backend": "w8a8_fp8_gemm_backend",
}

_STAGE_ENUMS: dict[str, tuple[str, ...]] = {
    "quantization": _QUANT_CHOICES,
    "kvcache_dtype": _KV_DTYPE_CHOICES,
    "attention_backend": _ATTENTION_CHOICES,
    "operator_backend": _OPERATOR_CHOICES,
    "preemption_recovery": _RECOVERY_CHOICES,
    "prefix_cache_eviction_policy": _PREFIX_POLICY_CHOICES,
    "gdn_decode_frontend_backend": ("unfused", "cuda"),
    "w8a8_fp8_producer_backend": ("triton", "cuda"),
    "w8a8_fp8_gemm_backend": ("scaled_mm", "triton_epilogue", "cutlass", "cuda"),
}

_STAGE_INT_FIELDS = (
    "kv_eviction_min_retained_tokens",
    "kv_eviction_recent_window",
    "hybrid_swap_max_checkpoints",
    "hybrid_swap_host_bytes",
    "hybrid_state_host_bytes",
    "hybrid_state_host_staging_slots",
    "hybrid_state_cache_slots",
    "hybrid_state_cache_interval",
)
_STAGE_BOOL_FIELDS = ("hybrid_state_host_lookup", "hybrid_state_host_sync_restore",
                      "w8a8_producer_fusion", "preemption_watermark")


def parse_stage_spec(text: str, defaults: StageSpec) -> StageSpec:
    """解析一条 `--stage` 规格：`标签:key=value,key=value`；未写的键继承 defaults。

    未知键与非法枚举值一律报错而不是忽略。消融表的全部价值来自「只有一个变量变了」，
    静默丢弃一个拼错的键会得到一张没人看得出错的表——那比不做消融更糟。
    """
    label, sep, body = text.partition(":")
    label = label.strip()
    if not sep or not label:
        raise argparse.ArgumentTypeError(f"--stage 必须写成 `标签:key=value,...`：{text!r}")

    values: dict[str, Any] = {}
    for item in body.split(","):
        item = item.strip()
        if not item:
            continue
        key, eq, raw = item.partition("=")
        key, raw = key.strip(), raw.strip()
        if not eq or key not in _STAGE_FIELDS:
            raise argparse.ArgumentTypeError(
                f"--stage {label!r} 无法解析 {item!r}；可用键：{', '.join(sorted(set(_STAGE_FIELDS)))}"
            )
        field = _STAGE_FIELDS[key]
        if field in _STAGE_ENUMS and raw not in _STAGE_ENUMS[field]:
            raise argparse.ArgumentTypeError(f"--stage {label!r} 的 {key}={raw!r} 不在 {_STAGE_ENUMS[field]}")
        if field in _STAGE_BOOL_FIELDS:
            if raw not in ("0", "1"):
                raise argparse.ArgumentTypeError(f"--stage {label!r} 的 {key}={raw!r} 必须是 0 或 1")
            values[field] = raw == "1"
        elif field in _STAGE_INT_FIELDS:
            # 只有 active eviction retention floor 允许显式关掉。
            if field == "kv_eviction_min_retained_tokens" and raw in ("none", ""):
                values[field] = None
                continue
            try:
                values[field] = int(raw)
            except ValueError as exc:
                raise argparse.ArgumentTypeError(f"--stage {label!r} 的 {key}={raw!r} 必须是整数") from exc
        else:
            values[field] = raw
    return replace(defaults, label=label, **values)


def resolve_workload(args: argparse.Namespace) -> tuple[str, int, int]:
    """解析 workload 标签与 prompt/output 长度。

    `--workload` 与显式的 `--prompt-tokens/--output-tokens` 互斥：两条路都能改同一
    对数字，同时给出时无法判断哪个是作者真正的意图，而 workload 标签会跟着结果一路
    进 manifest 和报告。宁可报错，也不要落盘一份标着 `long` 却跑了 512 token 的表。

    Returns:
        `(标签, prompt_tokens, output_tokens)`；不匹配任何预设时标签为 `custom`。
    """
    explicit = args.prompt_tokens is not None or args.output_tokens is not None
    if args.workload is not None:
        if explicit:
            raise SystemExit("--workload 与 --prompt-tokens/--output-tokens 互斥，只能给一种")
        prompt_tokens, output_tokens = _WORKLOADS[args.workload]
        return args.workload, prompt_tokens, output_tokens
    if not explicit:
        prompt_tokens, output_tokens = _WORKLOADS[_DEFAULT_WORKLOAD]
        return _DEFAULT_WORKLOAD, prompt_tokens, output_tokens
    default_prompt, default_output = _WORKLOADS[_DEFAULT_WORKLOAD]
    prompt_tokens = default_prompt if args.prompt_tokens is None else args.prompt_tokens
    output_tokens = default_output if args.output_tokens is None else args.output_tokens
    label = next(
        (name for name, shape in _WORKLOADS.items() if shape == (prompt_tokens, output_tokens)),
        "custom",
    )
    return label, prompt_tokens, output_tokens


def resolve_engine_knobs(args: argparse.Namespace) -> dict[str, int]:
    """解析引擎旋钮，并保证它们**不随到达率阶梯变化**。

    `max_num_batched_tokens` 与 `max_num_seqs` 曾经由并发阶梯的最大值推导（闭环协议
    遗留）。那条路径把 benchmark 的自变量接到了被测系统的构建期上：mnbt 决定
    `ModelRunner.warmup_model` 的探测批形状，`GPUWorker` 的资源分配又用那次 warmup 的
    activation 峰值去除 KV 预算，于是改一下负载阶梯就换掉了 KV 池大小，阶梯两端不再是
    同一个系统。open-loop 协议下负载自变量是到达率而非并发，固定默认值这条不变式同样
    成立且更简单：到达率的扫描范围只影响施加的压力，不影响被测对象。

    `max_model_len` 仍随 workload 长度走：它是 workload 的一部分，同一 workload 内恒定，
    这正是需要的性质。

    Raises:
        SystemExit: `resolve_workload` 尚未调用，或 `max_model_len` 装不下本 workload。
    """
    if args.prompt_tokens is None or args.output_tokens is None:
        # 顺序依赖写成显式失败：`resolve_workload` 负责把预设摊平成具体长度，漏调
        # 会让 max_model_len 静默算错，而那会连带改掉 warmup 形状与 KV 池大小。
        raise SystemExit("resolve_engine_knobs 必须在 resolve_workload 之后调用")
    max_num_seqs = args.max_num_seqs or _DEFAULT_MAX_NUM_SEQS
    max_num_batched_tokens = args.max_num_batched_tokens or _DEFAULT_MAX_NUM_BATCHED_TOKENS
    workload_tokens = args.prompt_tokens + args.output_tokens
    max_model_len = args.max_model_len or (workload_tokens + args.kvcache_block_size)
    if max_model_len < workload_tokens:
        raise SystemExit(f"--max-model-len={max_model_len} 装不下 workload 的 {workload_tokens} token")
    return {
        "max_num_seqs": max_num_seqs,
        "max_num_batched_tokens": max_num_batched_tokens,
        "max_model_len": max_model_len,
    }


# --- 瓶颈判定 --------------------------------------------------------------------


def classify_bottleneck(
    row: Mapping[str, Any],
    *,
    kv_threshold: float = _KV_SATURATED,
    budget_threshold: float = _TOKEN_BUDGET_SATURATED,
) -> str:
    """按实测遥测机械判定该格被什么资源卡住。

    只看三个观测量：KV 池峰值占用率、单步 token 预算峰值占用率、抢占次数。判据固定
    且全部写在返回值旁边的表里，避免「看到某个数字变快了就说某个模块有效」。抢占
    只可能因 KV 不足触发（`Scheduler.schedule` 里 `can_append` 失败才 preempt），
    所以它与高 KV 占用率同属 KV-bound 证据。

    Returns:
        `"kv_bound"` | `"token_budget_bound"` | `"kv_and_token_budget_bound"` |
        `"unsaturated"`（两项都没打满且无抢占）| `"unknown"`（遥测缺失）。
    """
    kv = row.get("kv_utilization_peak")
    budget = row.get("token_budget_utilization_peak")
    if not isinstance(kv, (int, float)) or isinstance(kv, bool):
        return "unknown"
    if not isinstance(budget, (int, float)) or isinstance(budget, bool):
        return "unknown"
    preemptions = row.get("preemptions")
    preempted = isinstance(preemptions, (int, float)) and not isinstance(preemptions, bool) and preemptions > 0
    kv_bound = preempted or kv >= kv_threshold
    budget_bound = budget >= budget_threshold
    if kv_bound and budget_bound:
        return "kv_and_token_budget_bound"
    if kv_bound:
        return "kv_bound"
    if budget_bound:
        return "token_budget_bound"
    return "unsaturated"


def _utilization_fields(row: Mapping[str, Any], *, kv_blocks: int, max_num_batched_tokens: int) -> dict[str, Any]:
    """把峰值占用换算成利用率；分母取本次运行真实的池大小与单步 token 预算。

    这两个比值是 `classify_bottleneck` 的全部输入。放在测量侧算而不是渲染侧算，是
    因为分母（KV 块数、token 预算）属于该次运行的引擎状态，事后从别处凑会凑错。
    """
    used = row.get("max_used_blocks")
    scheduled = row.get("max_total_scheduled_tokens")
    return {
        "kv_utilization_peak": (used / kv_blocks) if isinstance(used, (int, float)) and kv_blocks > 0 else None,
        "token_budget_utilization_peak": (
            (scheduled / max_num_batched_tokens)
            if isinstance(scheduled, (int, float)) and max_num_batched_tokens > 0
            else None
        ),
    }


def capacity_consistency(
    rows: Sequence[Mapping[str, Any]], *, tolerance: float = _CAPACITY_TOLERANCE
) -> dict[str, Any]:
    """检查同一 stage 的各格是否跑在同一个 KV 池上。

    每格是独立子进程独立建引擎，`GPUWorker` 的资源分配读的是 `mem_get_info()` 这个
    **全卡**空闲显存。桌面或别的进程占用一漂，各格 KV 池就不同大，而汇总只取第一个
    成功格的容量当成整级的容量。不校验的话，环境漂移会被读成配置收益。

    Returns:
        `consistent` 在相对极差超过 `tolerance` 时为 False；`capacities` 始终列出
        全部不同的容量值，`relative_spread` 给出实际相对极差，
        `env_occupied_spread_bytes` 是同级各格「本进程 torch 之外的显存占用」极差。
    """
    capacities = sorted(
        {
            int(row["kv_tokens_capacity"])
            for row in rows
            if row.get("status") == "ok" and isinstance(row.get("kv_tokens_capacity"), (int, float))
        }
    )
    env = [
        row["env_occupied_bytes"]
        for row in rows
        if isinstance(row.get("env_occupied_bytes"), (int, float))
        and not isinstance(row.get("env_occupied_bytes"), bool)
    ]
    relative_spread = (capacities[-1] - capacities[0]) / capacities[-1] if capacities else None
    return {
        "consistent": relative_spread is None or relative_spread <= tolerance,
        "capacities": capacities,
        "relative_spread": relative_spread,
        "env_occupied_spread_bytes": (max(env) - min(env)) if len(env) >= 2 else None,
    }


# --- prompt 生成与引擎状态清理 ----------------------------------------------------


def _workload_sequence_capacity(kv_tokens_capacity: int, block_size: int, tokens: int) -> int:
    blocks_per_seq = (tokens + block_size - 1) // block_size
    return kv_tokens_capacity // (blocks_per_seq * block_size) if blocks_per_seq else 0


def _make_prompts(seed: int, repeat_index: int, count: int, prompt_tokens: int) -> list[list[int]]:
    """生成互不相同的 synthetic prompt，避免前缀缓存污染普通负载表。"""
    prompts = []
    for index in range(count):
        rng = Random((seed * 1_000_003 + repeat_index) * 1_000_003 + index)
        prompts.append([rng.randrange(0, 10000) for _ in range(prompt_tokens)])
    return prompts


def make_revisit_documents(seed: int, *, docs: int, prefix_tokens: int) -> list[list[int]]:
    """生成可在 serving 前预热的共享前缀文档。"""
    if docs < 1 or prefix_tokens < 1:
        raise ValueError(f"docs/prefix_tokens 必须为正，实际 docs={docs}, prefix_tokens={prefix_tokens}")
    return _make_prompts(seed, repeat_index=0, count=docs, prompt_tokens=prefix_tokens)


# 随机 revisit 文档选择的算法版本；改派生规则时递增，结果里随实际选择序列一起记录。
REVISIT_RANDOM_ALGORITHM = "random-v1"


def revisit_doc_index(seed: int, request_index: int, *, docs: int, pattern: str) -> int:
    """返回第 request_index 条 revisit 请求选用的文档下标。

    `random` 流必须与到达计划（`plan_open_loop_arrivals` 的 seed 流）相互独立：
    到达时刻抖动不改变文档选择，两臂看到的序列才字节级一致。派生按 index 无状态、
    只用整数混合——str/tuple 会走 PYTHONHASHSEED 随机化的 hash()，跨进程不可复现。
    """
    if docs < 1:
        raise ValueError(f"docs 必须为正，实际 {docs}")
    if pattern == "round_robin":
        return request_index % docs
    if pattern == "random":
        return Random((seed * 1_000_003 + request_index) * 97 + 11).randrange(docs)
    raise ValueError(f"未知 revisit_pattern：{pattern!r}")


def make_revisit_prompt(
    seed: int,
    request_index: int,
    *,
    documents: Sequence[Sequence[int]],
    prompt_tokens: int,
    pattern: str = "round_robin",
) -> list[int]:
    """生成一条「共享文档前缀 + 唯一尾部」的请求；pattern 决定选哪篇文档。

    尾部必须非空，避免请求完整命中而绕过用于验证 GDN boundary backfill 的前缀边界。
    """
    if not documents:
        raise ValueError("revisit workload 至少需要一篇文档")
    prefix = documents[revisit_doc_index(seed, request_index, docs=len(documents), pattern=pattern)]
    suffix_tokens = prompt_tokens - len(prefix)
    if suffix_tokens < 1:
        raise ValueError(
            f"prompt_tokens={prompt_tokens} 必须大于共享前缀长度 {len(prefix)}，以保留唯一尾部"
        )
    return [*prefix, *_make_prompts(seed, request_index + 1, 1, suffix_tokens)[0]]


def _clear_prefix_cache_metadata(engine) -> None:
    """清掉空闲块的前缀哈希元数据，让普通负载表不被 prefix cache 污染。

    baseline / KV scaling 类 benchmark 要隔离容量与调度效应，不能被前缀命中干扰。
    清理只发生在两次独立运行之间，此时所有序列已结束，不触碰 payload，也不改变
    生产执行路径。真正的实现是 `BlockManager.reset_prefix_cache`（替换策略内部状态
    也要一起重建，benchmark 侧手动清 block 字段会留下 stale entry）。
    """
    engine.scheduler.block_manager.reset_prefix_cache()


def _clear_kv_pressure_history(engine) -> None:
    """隔离前后两次独立运行，避免上一次的 preemption 让下一次从 CRITICAL 起跑。"""
    scheduler = engine.scheduler
    scheduler.clear_kv_pressure_history()
    scheduler.stats.max_kv_utilization = 0.0


def warmup_shapes(engine, sampling_params_factory, prompt_len: int, max_batch: int = 1) -> None:
    """按本格实际会出现的 M（每步参与计算的 token 行数）逐个预热。

    W8A8 的 int8 GEMM 挂 `@triton.autotune(key=["M", "N", "K"])`：M 在预填充是本步
    的 token 数、在解码是本步的序列数。每出现一个没见过的 M，Triton 就跑一次约两秒
    的配置扫描——它整个落在某一个请求的时间窗口里，能把该格的延迟抬高一个数量级，
    测到的是调优而不是推理。序列陆续结束会让解码的 M 从 batch 一路递减到 1，故
    1..max_batch 每个都要预热。

    正式部署走 CUDA graph，各 batch 桶在捕获期就已定型，不存在这段抖动；这是 eager
    基准必须自己补上的一步，不是引擎缺陷。
    """
    # 预填充侧：用与真实 prompt 等长的一条，覆盖 M = prompt_len；
    # max_tokens=2 顺带覆盖解码 M=1。
    engine.generate([[7] * max(1, prompt_len)], [sampling_params_factory(2)], use_tqdm=False)
    # 解码侧：让 k 条序列同时在跑，覆盖 M=k。
    for k in range(2, max_batch + 1):
        engine.generate(
            [[9, 9, 9, k] for _ in range(k)],
            [sampling_params_factory(3) for _ in range(k)],
            use_tqdm=False,
        )


# --- 调度压力探针 -----------------------------------------------------------------


class _ServingProbe:
    """一次运行的调度压力观测：KV/preemption/recompute/prefix-cache 计数与 mixed shape。"""

    def __init__(self, engine, *, probe_eviction_decisions: bool = False):
        self.scheduler = engine.scheduler
        self.eviction = engine.eviction
        self.probe_eviction_decisions = probe_eviction_decisions
        self.eviction_decision_samples: list[dict[str, float | int]] = []
        self.max_forward_seqs = 0
        self.max_waiting_before = 0
        self.max_running_before = 0
        self.max_used_blocks = 0
        # 所有 step（不只 mixed step）的单步 query token 峰值：token budget 利用率的分子。
        # 纯预填充波恰恰是 TTFT 的成因，只统计 mixed step 会漏掉它。
        self.max_total_scheduled_tokens = 0
        self.mixed_prefill_steps = 0
        # 以下 mixed shape 字段始终来自同一个 total_q 最大的 mixed step，不能
        # 分别跨 step 取最大后拼成一个从未真实出现过的批次。
        self.max_mixed_prefill_seqs = 0
        self.max_mixed_decode_seqs = 0
        self.max_mixed_total_query_tokens = 0
        self.max_mixed_query_tokens_per_seq = 0
        self.max_mixed_query_lengths: list[int] = []
        self._stats_before = None
        self._block_stats_before = None
        self._schedule = None
        self._reclaim_one_page = None

    def __enter__(self):
        self._schedule = self.scheduler.schedule
        stats = self.scheduler.stats
        self._stats_before = {
            name: getattr(stats, name)
            for name in (
                "evicted_blocks",
                "freed_blocks",
                "critical_entries",
                "critical_steps",
                "lossy_reclaim_attempts",
                "lossy_reclaim_successes",
                "preemptions",
                "recomputed_prefill_tokens",
                "preemptions_avoided",
                "swap_preemptions",
                "swap_out_bytes",
                "swap_in_bytes",
                "swap_overflow_recompute",
                "swap_failures",
            )
        }
        block_stats = self.scheduler.block_manager.stats
        self._block_stats_before = {
            name: getattr(block_stats, name)
            for name in (
                "prefix_cached_blocks_reused",
                "prefix_cached_blocks_overwritten",
                "pure_free_blocks_allocated",
            )
        }
        if self.eviction is not None and self.probe_eviction_decisions:
            from time import perf_counter

            import torch

            synchronize = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
            self._reclaim_one_page = self.eviction.reclaim_one_page

            def reclaim_one_page(seqs, _original=self._reclaim_one_page):
                # 该探针只为驱逐微路径归因服务：同步让 CUDA score gather/argmin 真正落入
                # 单次决策样本，但会破坏正常的异步 serving 时间线，故必须显式开启。
                candidates = sum(len(self.eviction.candidates(seq)) for seq in seqs)
                synchronize()
                started = perf_counter()
                freed = _original(seqs)
                synchronize()
                self.eviction_decision_samples.append(
                    {"candidates": candidates, "elapsed_us": (perf_counter() - started) * 1e6}
                )
                return freed

            self.eviction.reclaim_one_page = reclaim_one_page

        def schedule(_original=self._schedule):
            self.max_waiting_before = max(self.max_waiting_before, len(self.scheduler.waiting))
            self.max_running_before = max(self.max_running_before, len(self.scheduler.running))
            seqs, is_prefill = _original()
            self.max_forward_seqs = max(self.max_forward_seqs, len(seqs))
            self.max_used_blocks = max(self.max_used_blocks, len(self.scheduler.block_manager.used_block_ids))
            prefill_seqs = sum(seq.is_prefill for seq in seqs)
            decode_seqs = len(seqs) - prefill_seqs
            query_lengths = [seq.num_scheduled_tokens for seq in seqs]
            total_query_tokens = sum(query_lengths)
            self.max_total_scheduled_tokens = max(self.max_total_scheduled_tokens, total_query_tokens)
            if prefill_seqs and decode_seqs:
                self.mixed_prefill_steps += 1
                if total_query_tokens > self.max_mixed_total_query_tokens:
                    self.max_mixed_prefill_seqs = prefill_seqs
                    self.max_mixed_decode_seqs = decode_seqs
                    self.max_mixed_total_query_tokens = total_query_tokens
                    self.max_mixed_query_tokens_per_seq = max(query_lengths)
                    self.max_mixed_query_lengths = query_lengths
            return seqs, is_prefill

        self.scheduler.schedule = schedule
        return self

    def __exit__(self, *exc) -> None:
        self.scheduler.schedule = self._schedule
        if self.eviction is not None and self._reclaim_one_page is not None:
            self.eviction.reclaim_one_page = self._reclaim_one_page

    def to_json(self) -> dict[str, Any]:
        from benchmark.steploop import percentile

        decision_elapsed = [sample["elapsed_us"] for sample in self.eviction_decision_samples]
        decision_candidates = [sample["candidates"] for sample in self.eviction_decision_samples]
        stats = self.scheduler.stats
        deltas = {name: getattr(stats, name) - before for name, before in self._stats_before.items()}
        block_stats = self.scheduler.block_manager.stats
        block_deltas = {
            name: getattr(block_stats, name) - before for name, before in self._block_stats_before.items()
        }
        return {
            "max_forward_seqs": self.max_forward_seqs,
            "max_waiting_before": self.max_waiting_before,
            "max_running_before": self.max_running_before,
            "max_used_blocks": self.max_used_blocks,
            **deltas,
            **block_deltas,
            "max_kv_utilization": stats.max_kv_utilization,
            "max_total_scheduled_tokens": self.max_total_scheduled_tokens,
            "mixed_prefill_steps": self.mixed_prefill_steps,
            "max_mixed_prefill_seqs": self.max_mixed_prefill_seqs,
            "max_mixed_decode_seqs": self.max_mixed_decode_seqs,
            "max_mixed_total_query_tokens": self.max_mixed_total_query_tokens,
            "max_mixed_query_tokens_per_seq": self.max_mixed_query_tokens_per_seq,
            "max_mixed_query_lengths": self.max_mixed_query_lengths,
            "eviction_decision_samples": self.eviction_decision_samples,
            "eviction_decision_p50_us": percentile(decision_elapsed, 50),
            "eviction_decision_p99_us": percentile(decision_elapsed, 99),
            "eviction_decision_candidate_p50": percentile(decision_candidates, 50),
            "eviction_decision_candidate_p99": percentile(decision_candidates, 99),
        }


# --- worker 失败诊断与通用渲染 ----------------------------------------------------


def _worker_failure_status(error: Exception, limit: int = 300) -> str:
    """把 worker 异常压成一行 status，保留**尾部**而不是头部。

    `run_worker` 抛出的消息是 `rc=... + 完整 STDOUT + 完整 STDERR`，真正的异常类型与
    消息在最末尾。从头截断只会留下 `rc=1` 和一段无信息的启动日志，失败格因此变成不可
    诊断——这条规则是踩过之后加的。
    """
    text = str(error).strip()
    return f"worker_failed:...{text[-limit:]}" if len(text) > limit else f"worker_failed:{text}"


def _cell(value: Any, fmt: str, scale: float = 1.0) -> str:
    if value is None:
        return "—"
    return fmt.format(value * scale)
