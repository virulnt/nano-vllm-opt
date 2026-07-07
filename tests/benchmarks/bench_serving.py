"""端到端 serving 基准，记录并发阶梯下的延迟、吞吐、KV 容量与失败边界。每个并发格单起进程，因引擎的全局 process group、固定 shm 和随环境变化的 KV 池不能在同一进程可靠复用。"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import statistics
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from random import Random
from typing import Any

from myvllm.engine.kv_quant import KVQuantMode, get_kv_quant_mode
from tests.benchmarks.kv_cache_memory import kv_cache_memory_report

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CELL_ERRORS = (RuntimeError, AssertionError, MemoryError, ValueError)

# 枚举值由 CLI 与 --stage 解析共用：两处各写一份迟早会漂移，而消融表最怕的就是
# 某一级悄悄跑了个和标签不符的配置。
_QUANT_CHOICES = ("none", "int8", "w8a8", "w8a8_fp8", "w4a16")
_KV_DTYPE_CHOICES = ("fp16", "int8", "int8_per_token_head", "fp8_per_token_head")
_ATTENTION_CHOICES = ("triton", "flash_attn", "cuda")
_OPERATOR_CHOICES = ("cutlass", "cuda", "triton")
_EVICTION_CHOICES = ("score",)

# MLPerf Inference v5.1 Llama3.1-8B 的两档延迟约束。借的是阈值口径，不是合规声明：
# MLPerf 提交还要求 LoadGen 驱动、精度门槛与 early-stopping 判定，本入口都不具备。
# 阈值是判读参数而非观测量，同一份结果可以换档重渲染，因此档位名必须由阈值反查
# （见 `slo_tier_label`）而不是写死在脚注里——用 Server 档阈值渲染却标着 Interactive，
# 会把结论的适用范围说错。
_SLO_TIERS: dict[tuple[float, float], str] = {
    (500.0, 30.0): "MLPerf Inference v5.1 Llama3.1-8B Interactive 档",
    (2000.0, 100.0): "MLPerf Inference v5.1 Llama3.1-8B Server 档",
}
_DEFAULT_SLO_TTFT_MS = 500.0
_DEFAULT_SLO_TPOT_MS = 30.0

# 未传 --stage 时那一级的标签；用它把单配置运行的输出保持成改动前的样子。
_DEFAULT_STAGE_LABEL = "default"

# 引擎旋钮的固定默认值。**不得改成由并发阶梯推导**：`max_num_batched_tokens` 同时决定
# `ModelRunner.warmup_model` 的探测批形状，而 `allocate_kv_cache` 用那次 warmup 的
# activation 峰值去除 KV 预算，于是「把 --concurrency 扫宽一点」会连带换掉 KV 池大小——
# 被测系统在阶梯中途变了，整张表就不再是同一个系统的读数。8192 与历史 serving 表口径一致。
_DEFAULT_MAX_NUM_BATCHED_TOKENS = 8192
_DEFAULT_MAX_NUM_SEQS = 64

# 具名 workload：短请求让系统先撞 compute/scheduling，长请求才可能撞 KV 容量。
# 只有同时报出两条，8-bit KV 的容量收益才有能证伪的落点。
_WORKLOADS: dict[str, tuple[int, int]] = {
    "short": (512, 256),
    "long": (4096, 256),
}
_DEFAULT_WORKLOAD = "short"

# 瓶颈判定阈值：达到即认为该资源已被打满。取 0.9 而不是 1.0，因为 block 粒度与
# chunked prefill 的收尾都会让峰值差一点点到不了满。
_KV_SATURATED = 0.9
_TOKEN_BUDGET_SATURATED = 0.9


# --- 纯函数：CLI 与汇总 --------------------------------------------------------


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


@dataclass(frozen=True)
class StageSpec:
    """消融阶梯的一级：一组固定引擎配置，跑与其它级完全相同的并发阶梯。

    字段缺省时继承顶层 CLI 的同名参数，所以阶梯里只需写出「本级新增的那个变量」。
    非目标变量（prompt/output 长度、seed、warmup、repeats、并发阶梯）刻意不提供
    per-stage 入口：跨级相同应由结构保证，而不是靠调用者每次自觉写对。
    """

    label: str
    model: str
    quantization: str  # "none" 表示原精度权重
    kvcache_dtype: str
    attention_backend: str
    operator_backend: str
    kv_eviction_min_retained_tokens: int | None
    kv_eviction_strategy: str
    kv_eviction_recent_window: int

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
            kv_eviction_strategy=stage.kv_eviction_strategy,
            kv_eviction_recent_window=stage.kv_eviction_recent_window,
        )
    return kwargs


def _resolved_backend_fields(
    config, *, requested_attention_backend: str, requested_operator_backend: str
) -> dict[str, Any]:
    """从真实 Config 回填执行路径，并拒绝请求值与解析值漂移。"""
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
    "evict_strategy": "kv_eviction_strategy",
    "evict_window": "kv_eviction_recent_window",
}

_STAGE_ENUMS: dict[str, tuple[str, ...]] = {
    "quantization": _QUANT_CHOICES,
    "kvcache_dtype": _KV_DTYPE_CHOICES,
    "attention_backend": _ATTENTION_CHOICES,
    "operator_backend": _OPERATOR_CHOICES,
    "kv_eviction_strategy": _EVICTION_CHOICES,
}

_STAGE_INT_FIELDS = ("kv_eviction_min_retained_tokens", "kv_eviction_recent_window")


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
        if field in _STAGE_INT_FIELDS:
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


def resolve_engine_knobs(args: argparse.Namespace, concurrencies: Sequence[int]) -> dict[str, int]:
    """解析引擎旋钮，并保证它们**不随并发阶梯变化**。

    `max_num_batched_tokens` 与 `max_num_seqs` 曾经由 `max(concurrencies)` 推导。那条
    路径把 benchmark 的自变量接到了被测系统的构建期上：mnbt 决定
    `ModelRunner.warmup_model` 的探测批形状，`allocate_kv_cache` 又用那次 warmup 的
    activation 峰值去除 KV 预算，于是改一下 `--concurrency` 就换掉了 KV 池大小，阶梯
    两端不再是同一个系统。改成固定默认值后，扫描范围只影响施加的压力，不影响被测对象。

    `max_model_len` 仍随 workload 长度走：它是 workload 的一部分，同一 workload 内恒定，
    这正是需要的性质。

    Raises:
        SystemExit: 并发超过 `max_num_seqs`，或 `max_model_len` 装不下本 workload。
    """
    if args.prompt_tokens is None or args.output_tokens is None:
        # 顺序依赖写成显式失败：`resolve_workload` 负责把预设摊平成具体长度，漏调
        # 会让 max_model_len 静默算错，而那会连带改掉 warmup 形状与 KV 池大小。
        raise SystemExit("resolve_engine_knobs 必须在 resolve_workload 之后调用")
    max_num_seqs = args.max_num_seqs or _DEFAULT_MAX_NUM_SEQS
    max_num_batched_tokens = args.max_num_batched_tokens or _DEFAULT_MAX_NUM_BATCHED_TOKENS
    workload_tokens = args.prompt_tokens + args.output_tokens
    max_model_len = args.max_model_len or (workload_tokens + args.kvcache_block_size)
    if max(concurrencies) > max_num_seqs:
        raise SystemExit(
            f"--max-num-seqs={max_num_seqs} 小于最大并发 {max(concurrencies)}；"
            "这会把并发阶梯变成调度上限测试，无法隔离 KV 容量瓶颈。"
            "请显式调大 --max-num-seqs 并在全部对比运行里用同一个值"
        )
    if max_model_len < workload_tokens:
        raise SystemExit(f"--max-model-len={max_model_len} 装不下 workload 的 {workload_tokens} token")
    return {
        "max_num_seqs": max_num_seqs,
        "max_num_batched_tokens": max_num_batched_tokens,
        "max_model_len": max_model_len,
    }


# --- 纯函数：跨 wave 汇合的逐请求分位数 ----------------------------------------

# 汇合后统一计算的分位数字段 → 原始记录里的字段名。
_POOLED_METRICS = {"ttft": "ttft_s", "tpot": "tpot_mean_s", "tpot_steady": "tpot_steady_mean_s"}
_POOLED_QUANTILES = (50, 95, 99)


def pooled_latency_stats(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """把各 wave 的逐请求记录汇合成一组分位数。

    取代「每个 wave 各算一次 p99，再跨 wave 取中位数」。后者算出来的是「几个最大值的
    中位数」：wave 内样本量等于并发数，个位数样本的最近秩 p99 恒等于该 wave 的最大值，
    再取中位数并不会把它变回分位数。汇合后 N = 并发 × wave 数，分位数才有解释。

    口径边界：本入口一次性提交整波请求，同波内所有请求的提交时刻相同，TTFT 的排序
    就是它们在预填充波次里的先后。因此汇合后的 TTFT 分位数刻画的是**波次形状**，
    不是持续到达负载下的排队尾延迟——后者只有开环加压才测得到（见 bench_goodput）。

    Returns:
        `{"ttft_p50_s": ..., "ttft_p95_s": ..., "ttft_p99_s": ..., ..., "ttft_n": N, ...}`；
        某指标全为 None 时对应分位数为 None、样本数为 0。
    """
    from tests.benchmarks.steploop import percentile

    stats: dict[str, Any] = {}
    for name, field_name in _POOLED_METRICS.items():
        values = [
            record[field_name]
            for record in records
            if isinstance(record.get(field_name), (int, float)) and not isinstance(record.get(field_name), bool)
        ]
        for quantile in _POOLED_QUANTILES:
            stats[f"{name}_p{quantile}_s"] = percentile(values, quantile)
        stats[f"{name}_mean_s"] = sum(values) / len(values) if values else None
        stats[f"{name}_n"] = len(values)
    return stats


def repeat_spread(samples: Sequence[Mapping[str, Any]], key: str) -> float | None:
    """同一格各 wave 聚合值的极差，用来看 run-to-run 抖动是否已经淹没配置差异。"""
    values = [
        sample[key]
        for sample in samples
        if isinstance(sample.get(key), (int, float)) and not isinstance(sample.get(key), bool)
    ]
    return max(values) - min(values) if len(values) >= 2 else None


# --- 纯函数：瓶颈判定 ----------------------------------------------------------


def classify_bottleneck(
    row: Mapping[str, Any],
    *,
    kv_threshold: float = _KV_SATURATED,
    budget_threshold: float = _TOKEN_BUDGET_SATURATED,
) -> str:
    """按实测遥测机械判定该并发格被什么资源卡住。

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


# KV 池跨格的相对极差容差。实测同配置各格仍有约 0.3% 漂移（warmup 的 activation
# 峰值本身不是逐字节确定的），逐字节相等会把每次运行都标成不一致，噪声淹没真信号。
# 取 2% 与 `kv_budget._BUDGET_TOLERANCE` 同量级：足以放过测量噪声，也远小于本项目
# 关心的容量差（W8A8 对 FP16 是 3.5 倍，8-bit KV 对 FP16 KV 是 1.94 倍）。
_CAPACITY_TOLERANCE = 0.02


def capacity_consistency(
    rows: Sequence[Mapping[str, Any]], *, tolerance: float = _CAPACITY_TOLERANCE
) -> dict[str, Any]:
    """检查同一 stage 的各并发格是否跑在同一个 KV 池上。

    每个并发格是独立子进程独立建引擎，`allocate_kv_cache` 读的是 `mem_get_info()`
    这个**全卡**空闲显存。桌面或别的进程占用一漂，各格 KV 池就不同大，而汇总只取
    第一个成功格的容量当成整级的容量。不校验的话，环境漂移会被读成配置收益。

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


# --- 纯函数：SLO 边界细化 ------------------------------------------------------


def slo_bracket(rows: Sequence[Mapping[str, Any]], *, ttft_ms: float, tpot_ms: float) -> tuple[int | None, int | None]:
    """返回 `(最高通过并发, 其上最低的失败并发)`。

    只报「最高通过并发」会把阶梯的粗细混进结论：`{8,16}` 上通过 8、失败 16，真实
    边界可能是 9 也可能是 15，而这两种情况给出的容量结论完全不同。把失败侧一并报出，
    读者至少知道这个上限的不确定区间有多宽。
    """
    passing = [int(row["concurrency"]) for row in rows if meets_slo(row, ttft_ms=ttft_ms, tpot_ms=tpot_ms)]
    if not passing:
        return None, None
    ceiling = max(passing)
    failing = [
        int(row["concurrency"])
        for row in rows
        if int(row.get("concurrency", 0)) > ceiling and not meets_slo(row, ttft_ms=ttft_ms, tpot_ms=tpot_ms)
    ]
    return ceiling, min(failing) if failing else None


def next_refinement_concurrency(rows: Sequence[Mapping[str, Any]], *, ttft_ms: float, tpot_ms: float) -> int | None:
    """二分给出下一个待测并发；边界已收紧到相邻整数时返回 None。

    只在已有的「通过/失败」区间内取中点，不外推：区间外没有实测支撑，多跑一格也
    只是把阶梯加宽，回答不了「真实边界在哪」。
    """
    ceiling, first_failing = slo_bracket(rows, ttft_ms=ttft_ms, tpot_ms=tpot_ms)
    if ceiling is None or first_failing is None or first_failing - ceiling <= 1:
        return None
    return (ceiling + first_failing) // 2


# --- 纯函数：消融汇总 ----------------------------------------------------------


def interactivity_tok_s(row: Mapping[str, Any]) -> float | None:
    """单用户出词速率 tok/s/user = 1 / 观测到的 token 间隔均值。

    口径对齐 vLLM `benchmark serve` 所报告的 ITL（此处指标名为 TPOT）与 NVIDIA AIPerf 的 interactivity：用
    **全部**间隔，不剔除被他人预填充污染的那些步——用户感知到的就是这个速率。
    `tpot_steady_mean_s` 剔除污染后是纯解码速率，那是归因用的量，两者在表里分列，
    不互相替代。

    本入口一次性提交全部请求（闭环定并发），预填充集中在开头，与持续到达的线上负载
    分布不同：跨配置横比有效，不能当作线上 TPOT 的预测值。
    """
    tpot = row.get("tpot_mean_s")
    if not isinstance(tpot, (int, float)) or isinstance(tpot, bool) or tpot <= 0:
        return None
    return 1.0 / tpot


def iso_interactivity_throughput(rows: Sequence[Mapping[str, Any]], target_tok_s_per_user: float) -> dict[str, Any]:
    """在固定单用户出词速率处读出系统输出吞吐，跨并发格线性插值。

    并发升高时吞吐升、单用户速率降，二者是一条 trade-off 曲线。只报某个并发下的裸
    吞吐无法跨配置比较，因为把 batch 调大总能把吞吐做高；固定 target 处取值才可比
    （SemiAnalysis InferenceX 与 NVIDIA 的 throughput-vs-interactivity 帕累托曲线
    是同一读法）。

    不外推：target 落在实测区间外只返回原因，因为端点外的斜率没有实测支撑。抢占会
    让吞吐随并发回落，曲线因此可能非单调；此时取所有合法插值里的最大值，即帕累托
    读数。

    Returns:
        `throughput` 为插值出的 output tok/s，读不出时为 None 且 `reason` 说明原因；
        `bracket` 是插值所用的两个并发格，便于回查原始行。
    """
    points: list[tuple[int, float, float]] = []
    for row in rows:
        if row.get("status") != "ok":
            continue
        inter = interactivity_tok_s(row)
        tput = row.get("output_tok_s")
        if inter is None or not isinstance(tput, (int, float)) or isinstance(tput, bool):
            continue
        points.append((int(row["concurrency"]), inter, tput))
    points.sort(key=lambda point: point[0])

    if len(points) < 2:
        return {"throughput": None, "reason": "need_two_ok_concurrency_points", "bracket": None}

    best: tuple[float, tuple[int, int]] | None = None
    for (c_a, i_a, t_a), (c_b, i_b, t_b) in itertools.pairwise(points):
        if not min(i_a, i_b) <= target_tok_s_per_user <= max(i_a, i_b):
            continue
        if i_a == i_b:
            value = max(t_a, t_b)
        else:
            weight = (target_tok_s_per_user - i_a) / (i_b - i_a)
            value = t_a + weight * (t_b - t_a)
        if best is None or value > best[0]:
            best = (value, (c_a, c_b))
    if best is not None:
        return {"throughput": best[0], "reason": None, "bracket": list(best[1])}

    measured = [inter for _, inter, _ in points]
    # 指明越界方向，让人去调 --concurrency，而不是把读不出误当成 0。
    reason = "target_above_measured" if target_tok_s_per_user > max(measured) else "target_below_measured"
    return {"throughput": None, "reason": reason, "bracket": None}


def slo_tier_label(ttft_ms: float, tpot_ms: float) -> str:
    """按阈值反查档位名；不匹配任何已知档时明说是自定义阈值，不冒用 MLPerf 名头。"""
    tier = _SLO_TIERS.get((float(ttft_ms), float(tpot_ms)))
    if tier is None:
        return f"自定义阈值（TTFT p99 {ttft_ms:g} ms / TPOT p99 {tpot_ms:g} ms），不对应任何 MLPerf 档"
    return f"借用 {tier}的阈值口径；本入口不满足 MLPerf 提交要求，不是合规声明"


def meets_slo(row: Mapping[str, Any], *, ttft_ms: float, tpot_ms: float) -> bool:
    """按 P99 判定单格是否满足 SLO；缺任一分位数即判不满足，不做乐观补全。"""
    if row.get("status") != "ok":
        return False
    ttft, tpot = row.get("ttft_p99_s"), row.get("tpot_p99_s")
    if not isinstance(ttft, (int, float)) or isinstance(ttft, bool):
        return False
    if not isinstance(tpot, (int, float)) or isinstance(tpot, bool):
        return False
    return ttft * 1000.0 <= ttft_ms and tpot * 1000.0 <= tpot_ms


def slo_constrained_throughput(rows: Sequence[Mapping[str, Any]], *, ttft_ms: float, tpot_ms: float) -> dict[str, Any]:
    """返回满足 SLO 的实测格中最高输出吞吐及其并发，不做插值。"""
    passing = [row for row in rows if meets_slo(row, ttft_ms=ttft_ms, tpot_ms=tpot_ms)]
    passing = [
        row
        for row in passing
        if isinstance(row.get("output_tok_s"), (int, float)) and not isinstance(row.get("output_tok_s"), bool)
    ]
    if not passing:
        return {"throughput": None, "concurrency": None}
    # 吞吐并列时取较低并发，避免把更多驻留请求误写成额外容量收益。
    best = max(passing, key=lambda row: (row["output_tok_s"], -int(row["concurrency"])))
    return {"throughput": best["output_tok_s"], "concurrency": int(best["concurrency"])}


def slo_capacity(rows: Sequence[Mapping[str, Any]], *, ttft_ms: float, tpot_ms: float) -> dict[str, Any]:
    """满足 SLO 的最大并发，以及该结论在阶梯上是否连续。

    这是闭环定并发压测下的**容量读数，不是 goodput**。goodput（DistServe OSDI'24 /
    MLPerf LoadGen server 场景）要求按到达率开环加压，测的是「SLO 达成率≥目标时能
    承受的最大请求速率」；本入口一次性提交固定并发，没有请求速率这一维，测不出
    goodput。命名保持区分，避免把容量读数当 goodput 报。

    `contiguous=False` 表示存在比上限更小却不满足 SLO 的并发格（多为抢占或 autotune
    抖动）；此时上限不能当稳定容量引用。
    """
    passing = [int(row["concurrency"]) for row in rows if meets_slo(row, ttft_ms=ttft_ms, tpot_ms=tpot_ms)]
    if not passing:
        return {"concurrency": 0, "contiguous": True, "num_passing": 0}
    ceiling = max(passing)
    considered = [row for row in rows if int(row.get("concurrency", 0)) <= ceiling]
    return {
        "concurrency": ceiling,
        "contiguous": len(passing) == len(considered),
        "num_passing": len(passing),
    }


def summarize_stage(
    label: str,
    spec: Mapping[str, Any] | None,
    rows: Sequence[Mapping[str, Any]],
    *,
    slo_ttft_ms: float,
    slo_tpot_ms: float,
    iso_target: float,
) -> dict[str, Any]:
    """把一级的并发阶梯压成消融表的一行。

    KV 容量取该级第一个成功格：容量由引擎构建期的显存环境决定，同级各并发格相同；
    延迟、抢占与显存取 SLO 约束吞吐最高的实测格，避免跨工作点拼接指标。
    """
    capacity = slo_capacity(rows, ttft_ms=slo_ttft_ms, tpot_ms=slo_tpot_ms)
    _, first_failing = slo_bracket(rows, ttft_ms=slo_ttft_ms, tpot_ms=slo_tpot_ms)
    slo_throughput = slo_constrained_throughput(rows, ttft_ms=slo_ttft_ms, tpot_ms=slo_tpot_ms)
    iso = iso_interactivity_throughput(rows, iso_target)
    consistency = capacity_consistency(rows)
    at_slo_throughput: Mapping[str, Any] = next(
        (
            row
            for row in rows
            if slo_throughput["concurrency"] is not None
            and int(row.get("concurrency", -1)) == slo_throughput["concurrency"]
        ),
        {},
    )
    first_ok: Mapping[str, Any] = next((row for row in rows if row.get("status") == "ok"), {})
    return {
        "label": label,
        "spec": dict(spec) if spec is not None else None,
        "kv_bytes_per_token": first_ok.get("kv_bytes_per_token"),
        "kv_tokens_capacity": first_ok.get("kv_tokens_capacity"),
        "workload_sequence_capacity": first_ok.get("workload_sequence_capacity"),
        "slo_max_concurrency": capacity["concurrency"],
        # 上限的不确定区间：真实边界落在 (slo_max_concurrency, slo_first_failing) 开区间里，
        # 两者相差 1 才说明边界已经测准，否则这个上限的精度由阶梯粗细决定。
        "slo_first_failing_concurrency": first_failing,
        "slo_contiguous": capacity["contiguous"],
        "kv_capacity_consistent": consistency["consistent"],
        "kv_capacity_values": consistency["capacities"],
        "kv_capacity_relative_spread": consistency["relative_spread"],
        "env_occupied_spread_bytes": consistency["env_occupied_spread_bytes"],
        "slo_output_tok_s": slo_throughput["throughput"],
        "slo_throughput_concurrency": slo_throughput["concurrency"],
        "iso_interactivity_tok_s": iso_target,
        "iso_output_tok_s": iso["throughput"],
        "iso_reason": iso["reason"],
        "iso_bracket": iso["bracket"],
        "ttft_p99_at_slo_s": at_slo_throughput.get("ttft_p99_s"),
        "tpot_p99_at_slo_s": at_slo_throughput.get("tpot_p99_s"),
        "preemptions_at_slo": at_slo_throughput.get("preemptions"),
        "evicted_blocks_at_slo": at_slo_throughput.get("evicted_blocks"),
        # 驱逐与显存必须取自同一个 SLO 吞吐工作点；没有合法点时保持缺失。
        "eviction_status": at_slo_throughput.get("eviction_status", "unknown"),
        "peak_mem_gb_at_slo": at_slo_throughput.get("peak_mem_gb"),
        "recomputed_prefill_tokens_at_slo": at_slo_throughput.get("recomputed_prefill_tokens"),
        "kv_utilization_at_slo": at_slo_throughput.get("kv_utilization_peak"),
        "token_budget_utilization_at_slo": at_slo_throughput.get("token_budget_utilization_peak"),
        "bottleneck_at_slo": classify_bottleneck(at_slo_throughput),
        # 上限那一格的瓶颈才回答「是什么挡住了继续加并发」；吞吐点可能在更低并发上。
        "bottleneck_at_ceiling": classify_bottleneck(
            next((row for row in rows if int(row.get("concurrency", -1)) == capacity["concurrency"]), {})
        ),
        "max_ok_concurrency": max_ok_concurrency(rows),
    }


_MIXED_SHAPE_FIELDS = (
    "max_mixed_prefill_seqs",
    "max_mixed_decode_seqs",
    "max_mixed_total_query_tokens",
    "max_mixed_query_tokens_per_seq",
    "max_mixed_query_lengths",
)


# 峰值语义的字段：跨 wave 必须取 max。对它们取中位数会把最坏的那一波抹掉，而判定
# 瓶颈要看的正是最坏那一波——「三次里有一次抢占了 8 次」和「从没抢占过」是两个结论。
_MAX_AGGREGATED_FIELDS = frozenset(
    {
        "preemptions",
        "recomputed_prefill_tokens",
        "max_forward_seqs",
        "max_waiting_before",
        "max_running_before",
        "max_used_blocks",
        "max_total_scheduled_tokens",
        "mixed_prefill_steps",
        "evicted_blocks",
        "freed_blocks",
        "critical_entries",
        "critical_steps",
        "lossy_reclaim_attempts",
        "lossy_reclaim_successes",
        "preemptions_avoided",
        "max_kv_utilization",
        "prefix_cached_blocks_reused",
        "prefix_cached_blocks_overwritten",
        "pure_free_blocks_allocated",
        "peak_mem_gb",
    }
)


def _merge_repeat_samples(samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """把同一并发格的多次 wave 聚合成一行。

    延迟与吞吐取中位数（中心估计），峰值与计数类取最大值（见 `_MAX_AGGREGATED_FIELDS`），
    mixed shape 作为原子观测整组保留。分位数**不在这里合并**：它们由
    `pooled_latency_stats` 从逐请求原始记录统一算出后覆盖写入，对 wave 级分位数再做
    任何二次聚合都得不到分位数。
    """
    if not samples:
        return {}
    merged: dict[str, Any] = {}
    keys = set().union(*(sample.keys() for sample in samples))
    for key in sorted(keys - set(_MIXED_SHAPE_FIELDS)):
        values = [sample.get(key) for sample in samples]
        if all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in values):
            merged[key] = max(values) if key in _MAX_AGGREGATED_FIELDS else statistics.median(values)
        elif key in samples[0]:
            merged[key] = samples[0][key]

    shape_samples = [sample for sample in samples if "max_mixed_query_lengths" in sample]
    if shape_samples:
        # 各字段分别取中位数会拼出不存在的批次；按 total_q 排序选中间那次
        # 真实 repeat，再把整组 shape 原子复制。偶数次取上中位，仍是实测样本。
        representative = sorted(
            shape_samples,
            key=lambda sample: (
                sample.get("max_mixed_total_query_tokens", 0),
                sample.get("max_mixed_prefill_seqs", 0),
                sample.get("max_mixed_decode_seqs", 0),
            ),
        )[len(shape_samples) // 2]
        for key in _MIXED_SHAPE_FIELDS:
            if key in representative:
                merged[key] = representative[key]
    return merged


def max_ok_concurrency(rows: Sequence[Mapping[str, Any]]) -> int:
    """返回成功格里的最大并发；全失败时为 0。"""
    return max(
        (int(row["concurrency"]) for row in rows if row.get("status") == "ok"),
        default=0,
    )


def _cell(value: Any, fmt: str, scale: float = 1.0) -> str:
    if value is None:
        return "—"
    return fmt.format(value * scale)


def format_kv_dashboard(rows: Sequence[Mapping[str, Any]]) -> str:
    """渲染 KV memory dashboard；所有数字来自真实引擎配置或纯 layout 公式。"""
    lines = [
        "\n## KV cache dashboard",
        ("| 并发 | 状态 | KV bytes/token | KV 容量 token | 同负载理论容量 seq | "
        "KV 块数 | KV block bytes | 预算 MiB | 权重 MiB | 环境占用 MiB |"),
        "|---:|---|--:|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for row in rows:
        status = row.get("status", "unknown")
        lines.append(
            f"| {row.get('concurrency')} | `{status}` "
            f"| {_cell(row.get('kv_bytes_per_token'), '{:.0f}')} "
            f"| {_cell(row.get('kv_tokens_capacity'), '{:.0f}')} "
            f"| {_cell(row.get('workload_sequence_capacity'), '{:.0f}')} "
            f"| {_cell(row.get('kv_blocks'), '{:.0f}')} "
            f"| {_cell(row.get('kv_block_bytes'), '{:.0f}')} "
            f"| {_cell(row.get('budget_bytes'), '{:.0f}', 1 / 2**20)} "
            f"| {_cell(row.get('weights_bytes'), '{:.0f}', 1 / 2**20)} "
            f"| {_cell(row.get('env_occupied_bytes'), '{:.0f}', 1 / 2**20)} |"
        )
    # 引擎会在 KV 不足时抢占并重新预填充，因此“完成”不等于“同时驻留”。
    # 真正的容量边界由 preemptions=0、max_forward_seqs 与理论容量共同判读。
    lines.append(f"\n最大完成并发（可能包含抢占）：{max_ok_concurrency(rows)}")
    return "\n".join(lines)


def format_serving_table(rows: Sequence[Mapping[str, Any]]) -> str:
    """渲染 serving 指标表；OOM/失败格保留 status，不留空。"""
    lines = [
        "\n## Serving concurrency ladder",
        (
            "| 并发 | 状态 | 样本数 | TTFT p50 ms | TTFT p95 ms | TTFT p99 ms | TPOT p50 ms | TPOT p99 ms | "
            "稳态 TPOT ms | 输出 tok/s | 最大 forward seq | preemptions | 墙钟 s | 峰值显存 GB |"
        ),
        "|---:|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for row in rows:
        if row.get("status") != "ok":
            lines.append(f"| {row.get('concurrency')} | `{row.get('status')}` " + "| — " * 12 + "|")
            continue
        lines.append(
            f"| {row.get('concurrency')} | `ok` "
            f"| {_cell(row.get('ttft_n'), '{:.0f}')} "
            f"| {_cell(row.get('ttft_p50_s'), '{:.1f}', 1000)} "
            f"| {_cell(row.get('ttft_p95_s'), '{:.1f}', 1000)} "
            f"| {_cell(row.get('ttft_p99_s'), '{:.1f}', 1000)} "
            f"| {_cell(row.get('tpot_p50_s'), '{:.1f}', 1000)} "
            f"| {_cell(row.get('tpot_p99_s'), '{:.1f}', 1000)} "
            f"| {_cell(row.get('tpot_steady_mean_s'), '{:.1f}', 1000)} "
            f"| {_cell(row.get('output_tok_s'), '{:.1f}')} "
            f"| {_cell(row.get('max_forward_seqs'), '{:.0f}')} "
            f"| {_cell(row.get('preemptions'), '{:.0f}')} "
            f"| {_cell(row.get('wall_s'), '{:.3f}')} "
            f"| {_cell(row.get('peak_mem_gb'), '{:.3f}')} |"
        )
    lines.append(
        "\n分位数由该格全部 wave 的逐请求样本汇合后统一计算（样本数 = 并发 × wave 数）；"
        "峰值与计数类（preemptions、峰值显存）跨 wave 取最大值，延迟与吞吐取中位数。"
    )
    lines.append(
        "本入口一次性提交整波请求，同波内提交时刻相同，故 TTFT 分位数刻画的是**预填充"
        "波次形状**，不是持续到达负载下的排队尾延迟。"
    )
    return "\n".join(lines)


def format_bottleneck_table(rows: Sequence[Mapping[str, Any]]) -> str:
    """渲染瓶颈遥测表：每格被什么资源卡住，由固定判据机械得出。"""
    lines = [
        "\n## Bottleneck telemetry",
        (
            "| 并发 | 状态 | KV 利用率 | token budget 利用率 | preemptions | 重算 prefill token | "
            "CRITICAL 进入 | reclaim 成功 | 避免 preemption | 单步 query token 峰值 | 最大驻留 seq | 判定 |"
        ),
        "|---:|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|---|",
    ]
    for row in rows:
        if row.get("status") != "ok":
            lines.append(f"| {row.get('concurrency')} | `{row.get('status')}` " + "| — " * 10 + "|")
            continue
        lines.append(
            f"| {row.get('concurrency')} | `ok` "
            f"| {_cell(row.get('kv_utilization_peak'), '{:.1%}')} "
            f"| {_cell(row.get('token_budget_utilization_peak'), '{:.1%}')} "
            f"| {_cell(row.get('preemptions'), '{:.0f}')} "
            f"| {_cell(row.get('recomputed_prefill_tokens'), '{:.0f}')} "
            f"| {_cell(row.get('critical_entries'), '{:.0f}')} "
            f"| {_cell(row.get('lossy_reclaim_successes'), '{:.0f}')} "
            f"| {_cell(row.get('preemptions_avoided'), '{:.0f}')} "
            f"| {_cell(row.get('max_total_scheduled_tokens'), '{:.0f}')} "
            f"| {_cell(row.get('max_forward_seqs'), '{:.0f}')} "
            f"| {classify_bottleneck(row)} |"
        )
    lines.append(
        f"\n判据：抢占发生或 KV 峰值占用 ≥ {_KV_SATURATED:.0%} → `kv_bound`；"
        f"单步 query token 峰值 ≥ token 预算的 {_TOKEN_BUDGET_SATURATED:.0%} → `token_budget_bound`；"
        "两者皆不满足 → `unsaturated`（该格的失败原因不在这两项资源上）。"
    )
    lines.append("「重算 prefill token」是抢占时该序列已缓存的 token 数，为重预填充代价的上界。")
    return "\n".join(lines)


def format_eviction_decision_scaling(rows: Sequence[Mapping[str, Any]]) -> str:
    """按候选页数聚合显式启用的驱逐决策探针，渲染 candidate-scaling 曲线。"""
    from tests.benchmarks.steploop import percentile

    groups: dict[int, list[float]] = {}
    for row in rows:
        for sample in row.get("eviction_decision_samples", []):
            candidates, elapsed = sample.get("candidates"), sample.get("elapsed_us")
            if isinstance(candidates, int) and isinstance(elapsed, (int, float)):
                groups.setdefault(candidates, []).append(float(elapsed))
    if not groups:
        return ""
    lines = [
        "\n## Eviction decision candidate scaling",
        "| 候选页数 | decision p50 µs | decision p99 µs | 样本数 |",
        "|---:|---:|---:|---:|",
    ]
    for candidates, elapsed in sorted(groups.items()):
        lines.append(
            f"| {candidates} | {_cell(percentile(elapsed, 50), '{:.1f}')} "
            f"| {_cell(percentile(elapsed, 99), '{:.1f}')} | {len(elapsed)} |"
        )
    lines.append("\n仅在 `--probe-eviction-decisions=1` 时产生：每个样本在选择前后同步，测的是决策端到端墙钟；"
                 "探针会扰动 serving 热路径，不能与吞吐/延迟表混读。")
    return "\n".join(lines)


def format_report(rows: Sequence[Mapping[str, Any]]) -> str:
    parts = [format_kv_dashboard(rows), format_serving_table(rows), format_bottleneck_table(rows)]
    scaling = format_eviction_decision_scaling(rows)
    if scaling:
        parts.append(scaling)
    return "\n".join(parts)


def format_ablation_table(summaries: Sequence[Mapping[str, Any]], *, slo_ttft_ms: float, slo_tpot_ms: float) -> str:
    """渲染消融表：每级一行，逐级只多开一个变量。"""
    iso_target = summaries[0]["iso_interactivity_tok_s"] if summaries else 0.0
    lines = [
        "\n## 消融阶梯",
        (
            "| 阶段 | KV bytes/token | KV 容量 token | 同负载容量 seq | "
            "SLO 并发边界区间 | 上限处瓶颈 | SLO 约束输出吞吐 (tok/s) | 吞吐点并发 | "
            "该点 TTFT p99 ms | 该点 TPOT p99 ms | 该点 preemptions | 该点重算 token | "
            "驱逐状态 | 该点 evicted blocks | 该点峰值显存 GB |"
        ),
        "|---|--:|--:|--:|---|---|--:|--:|--:|--:|--:|--:|---|--:|--:|",
    ]
    for summary in summaries:
        ceiling = summary.get("slo_max_concurrency")
        first_failing = summary.get("slo_first_failing_concurrency")
        # 边界写成区间而不是单值：真实上限落在 (ceiling, first_failing) 之间，
        # 二者相差 1 才算测准，否则这个数字的精度由阶梯粗细决定而非系统决定。
        if first_failing is None:
            boundary = f"≥{ceiling}（未测到失败格）"
        elif first_failing - (ceiling or 0) <= 1:
            boundary = f"{ceiling}"
        else:
            boundary = f"{ceiling}..{first_failing - 1}"
        # 上限不连续时打星号：中间有格掉出 SLO，这个上限不能当稳定容量引用。
        boundary += "" if summary.get("slo_contiguous", True) else " *"
        lines.append(
            f"| {summary.get('label')} "
            f"| {_cell(summary.get('kv_bytes_per_token'), '{:.0f}')} "
            f"| {_cell(summary.get('kv_tokens_capacity'), '{:.0f}')} "
            f"| {_cell(summary.get('workload_sequence_capacity'), '{:.0f}')} "
            f"| {boundary} "
            f"| {summary.get('bottleneck_at_ceiling', 'unknown')} "
            f"| {_cell(summary.get('slo_output_tok_s'), '{:.1f}')} "
            f"| {_cell(summary.get('slo_throughput_concurrency'), '{:.0f}')} "
            f"| {_cell(summary.get('ttft_p99_at_slo_s'), '{:.1f}', 1000)} "
            f"| {_cell(summary.get('tpot_p99_at_slo_s'), '{:.1f}', 1000)} "
            f"| {_cell(summary.get('preemptions_at_slo'), '{:.0f}')} "
            f"| {_cell(summary.get('recomputed_prefill_tokens_at_slo'), '{:.0f}')} "
            f"| {summary.get('eviction_status', 'unknown')} "
            f"| {_cell(summary.get('evicted_blocks_at_slo'), '{:.0f}')} "
            f"| {_cell(summary.get('peak_mem_gb_at_slo'), '{:.3f}')} |"
        )

    lines.append(
        f"\nSLO：TTFT p99 ≤ {slo_ttft_ms:g} ms 且 TPOT p99 ≤ {slo_tpot_ms:g} ms"
        f"（{slo_tier_label(slo_ttft_ms, slo_tpot_ms)}）。"
    )
    lines.append(
        "「SLO 约束输出吞吐」取满足上述约束的实测并发格中最高 output tok/s，不插值；"
        "对应吞吐点与 SLO 并发边界可能不同。两者都是闭环定并发读数，不是 goodput"
        "（goodput 需按到达率开环加压，见 `bench_goodput.py`）。"
    )
    lines.append(
        "「SLO 并发边界区间」写成 `a..b` 时表示真实上限落在该闭区间内、阶梯未测穿；"
        "写成单值表示相邻整数已把边界夹住。跨阶段比较必须比区间，不能只比左端点。"
    )
    lines.append(
        "「上限处瓶颈」由该格的 KV 峰值占用率、单步 token 预算占用率与抢占次数机械判定，"
        "判据见各阶段的 Bottleneck telemetry 表。**两级瓶颈不同时，它们的边界之差没有单一"
        "物理含义**，不能相减当成某个模块的收益。"
    )
    lines.append(
        f"辅助等交互性截面：{iso_target:g} tok/s/user 处吞吐按相邻并发格线性插值，不外推；"
        "单用户速率取 1/tpot_mean（含预填充串扰；测量口径对应 vLLM 所报告的 ITL）。"
    )
    for summary in summaries:
        if summary.get("iso_reason"):
            lines.append(f"- `{summary.get('label')}` 读不出辅助 iso 吞吐：{summary['iso_reason']}")
        elif summary.get("iso_bracket"):
            lines.append(
                f"- `{summary.get('label')}` 辅助 iso 吞吐 "
                f"{_cell(summary.get('iso_output_tok_s'), '{:.1f}')} tok/s，插值自并发 {summary['iso_bracket']}"
            )
        if summary.get("eviction_status") == "no-op:workload_within_retention_floor":
            lines.append(
                f"- `{summary.get('label')}` 的 workload 长度未超过 retention floor；"
                "该级只测到启用元数据的开销，没有发生页级驱逐"
            )
        if not summary.get("slo_contiguous", True):
            lines.append(
                f"- `{summary.get('label')}` 的 SLO 上限不连续（* 标记）："
                "存在更小并发却不满足 SLO 的格，需回查抢占或 autotune 抖动"
            )
        if summary.get("kv_capacity_consistent") is False:
            spread = summary.get("env_occupied_spread_bytes")
            spread_text = f"，环境占用极差 {spread / 2**20:.0f} MiB" if isinstance(spread, (int, float)) else ""
            lines.append(
                f"- `{summary.get('label')}` 各并发格的 KV 池大小不一致（相对极差 "
                f"{summary.get('kv_capacity_relative_spread', 0):.1%} > {_CAPACITY_TOLERANCE:.0%}）："
                f"{summary.get('kv_capacity_values')}{spread_text}。"
                "同级各格是独立进程独立建引擎，`mem_get_info()` 读的是全卡空闲显存；"
                "本级的容量数字不能当作单一配置读数"
            )
    return "\n".join(lines)


# --- 子进程 op ----------------------------------------------------------------


def _workload_sequence_capacity(kv_tokens_capacity: int, block_size: int, tokens: int) -> int:
    blocks_per_seq = (tokens + block_size - 1) // block_size
    return kv_tokens_capacity // (blocks_per_seq * block_size) if blocks_per_seq else 0


def _make_prompts(seed: int, repeat_index: int, concurrency: int, prompt_tokens: int) -> list[list[int]]:
    """生成同格内互不相同的 synthetic prompt，避免前缀缓存污染普通并发表。"""
    prompts = []
    for index in range(concurrency):
        rng = Random((seed * 1_000_003 + repeat_index) * 1_000_003 + index)
        prompts.append([rng.randrange(0, 10000) for _ in range(prompt_tokens)])
    return prompts


def _clear_prefix_cache_metadata(engine) -> None:
    """清掉空闲块的前缀哈希元数据，让普通 serving 表不被 prefix cache 污染。

    本入口的 baseline / KV scaling 要隔离容量与调度效应，不能被前缀命中干扰。
    清理只发生在两次请求之间，此时所有序列已结束，不触碰 payload，也不改变
    生产执行路径。

    真正的实现是 ``BlockManager.reset_prefix_cache``（替换策略内部状态也要一起
    重建，benchmark 侧手动清 block 字段会留下 stale entry）。这里保留薄封装是
    因为 ``bench_goodput`` 按这个名字 import。
    """
    engine.scheduler.block_manager.reset_prefix_cache()


def _clear_kv_pressure_history(engine) -> None:
    """隔离 warmup/repeat，避免上一波 preemption 让下一波从 CRITICAL 起跑。"""
    scheduler = engine.scheduler
    scheduler.clear_kv_pressure_history()
    scheduler.stats.max_kv_utilization = 0.0


class _ServingProbe:
    """一次 serving run 的调度压力观测。"""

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
        from tests.benchmarks.steploop import percentile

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


def op_serving_cell(req) -> dict:
    """子进程：构建一份 LLM，测一个并发格，返回单 cell。"""
    import torch

    from myvllm import LLM, SamplingParams
    from tests.benchmarks.kv_budget import budget_cell, probe_kv_budget
    from tests.benchmarks.steploop import run_with_latency, warmup_shapes

    cfg = req.config
    concurrency = int(cfg["concurrency"])
    prompt_tokens = int(cfg["prompt_tokens"])
    output_tokens = int(cfg["output_tokens"])
    warmup_runs = int(cfg.get("warmup_runs", 1))
    repeats = int(cfg.get("repeats", 3))
    seed = int(cfg.get("seed", 0))
    probe_eviction_decisions = bool(cfg.get("probe_eviction_decisions", False))
    max_model_len = int(cfg["max_model_len"])
    errors = (torch.cuda.OutOfMemoryError,) + _CELL_ERRORS

    engine_kwargs = dict(cfg.get("engine_kwargs", {}))
    requested_attention_backend = engine_kwargs["attention_backend"]
    requested_operator_backend = engine_kwargs["operator_backend"]
    base = {
        "concurrency": concurrency,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "quantization": req.quantization,
        "kvcache_dtype": req.kvcache_dtype,
        "requested_attention_backend": requested_attention_backend,
        "requested_operator_backend": requested_operator_backend,
    }

    budget_probe = probe_kv_budget()
    try:
        llm = LLM(
            req.model_path,
            quantization=req.quantization,
            kvcache_dtype=req.kvcache_dtype,
            enforce_eager=bool(cfg.get("enforce_eager", True)),
            tensor_parallel_size=1,
            gpu_memory_utilization=float(cfg.get("gpu_memory_utilization", 0.9)),
            max_model_len=max_model_len,
            max_num_batched_tokens=int(cfg["max_num_batched_tokens"]),
            max_num_seqs=int(cfg["max_num_seqs"]),
            kvcache_block_size=int(cfg["kvcache_block_size"]),
            **engine_kwargs,
        )
    except errors as e:
        return {"cell": {**base, "status": f"engine_failed:{e!r}"[:300]}}

    try:
        base.update(
            _resolved_backend_fields(
                llm.config,
                requested_attention_backend=requested_attention_backend,
                requested_operator_backend=requested_operator_backend,
            )
        )
    except RuntimeError as e:
        return {"cell": {**base, "status": f"engine_failed:{e!r}"[:300]}}

    block_size = llm.config.kvcache_block_size
    kv_blocks = llm.config.num_kvcache_blocks
    eviction_kwargs = cfg.get("engine_kwargs", {})
    enable_eviction_score = (
        eviction_kwargs.get("kv_eviction_min_retained_tokens") is not None
        and eviction_kwargs.get("kv_eviction_strategy", "score") == "score"
    )
    memory = kv_cache_memory_report(
        llm.config.hf_config,
        block_size,
        enable_eviction_score=enable_eviction_score,
    )
    kv_tokens_capacity = kv_blocks * block_size
    kv_mode = get_kv_quant_mode(req.kvcache_dtype)
    mode_bytes = {
        KVQuantMode.NONE: memory["fp16_bytes_per_token"],
        KVQuantMode.INT8_PER_TOKEN_HEAD: memory["int8_bytes_per_token"],
        KVQuantMode.FP8_PER_TOKEN_HEAD: memory["fp8_bytes_per_token"],
    }
    min_retained_tokens = llm.config.kv_eviction_min_retained_tokens
    workload_tokens = prompt_tokens + output_tokens
    # 最后一个采样 token 触发 finish 后不会再作为下一步 query 写入 KV。
    max_cached_tokens = prompt_tokens + output_tokens - 1
    required_blocks = concurrency * -(-max_cached_tokens // block_size)
    reclaim_eligible = min_retained_tokens is not None and max_cached_tokens > min_retained_tokens
    pressure_possible = required_blocks > kv_blocks
    if min_retained_tokens is None:
        eviction_status = "off"
    elif not reclaim_eligible:
        eviction_status = "no-op:workload_within_retention_floor"
    elif not pressure_possible:
        eviction_status = "no-op:workload_fits_kv_pool"
    else:
        eviction_status = "eligible:no_critical_reclaim_observed"
    capacity = {
        "block_size": block_size,
        "kv_blocks": kv_blocks,
        "kv_tokens_capacity": kv_tokens_capacity,
        "kv_bytes_per_token": mode_bytes[kv_mode],
        "fp16_kv_bytes_per_token": memory["fp16_bytes_per_token"],
        "int8_kv_bytes_per_token": memory["int8_bytes_per_token"],
        "fp8_kv_bytes_per_token": memory["fp8_bytes_per_token"],
        "workload_sequence_capacity": _workload_sequence_capacity(kv_tokens_capacity, block_size, workload_tokens),
        "eviction_enabled": min_retained_tokens is not None,
        "eviction_triggerable": reclaim_eligible and pressure_possible,
        "eviction_min_retained_tokens": min_retained_tokens,
        "max_cached_tokens_per_sequence": max_cached_tokens,
        "eviction_status": eviction_status,
        "allocated_after_build_gb": round(torch.cuda.memory_allocated() / 1e9, 3),
        # 从真实 Config 回填而不是抄 cfg：旋钮漂移要能在结果里被查出来，
        # 而不是只在父进程的 manifest 里写着"我传了什么"。
        "max_num_batched_tokens": llm.config.max_num_batched_tokens,
        "max_num_seqs": llm.config.max_num_seqs,
        "max_model_len": llm.config.max_model_len,
        **budget_cell(llm, budget_probe),
    }

    def params_factory(n: int):
        return SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=n)

    try:
        warmup_shapes(llm, params_factory, prompt_tokens, concurrency)
        for warmup_index in range(warmup_runs):
            prompts = _make_prompts(seed, -warmup_index - 1, concurrency, prompt_tokens)
            params = [params_factory(output_tokens) for _ in range(concurrency)]
            llm.generate(prompts, params, use_tqdm=False)
            torch.cuda.synchronize()
    except errors as e:
        return {"cell": {**base, **capacity, "status": f"warmup_failed:{e!r}"[:300]}}

    samples: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    try:
        for repeat_index in range(repeats):
            prompts = _make_prompts(seed, repeat_index, concurrency, prompt_tokens)
            params = [params_factory(output_tokens) for _ in range(concurrency)]
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            _clear_prefix_cache_metadata(llm)
            _clear_kv_pressure_history(llm)
            with _ServingProbe(llm, probe_eviction_decisions=probe_eviction_decisions) as probe:
                run = run_with_latency(llm, prompts, params)
            torch.cuda.synchronize()
            sample = run.summary()
            sample.update(probe.to_json())
            sample["total_output_tokens"] = sample.pop("output_tokens")
            sample["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)
            samples.append(sample)
            records.extend({**record, "wave": repeat_index} for record in run.request_records())
    except errors as e:
        manager = llm.scheduler.block_manager
        return {
            "cell": {
                **base,
                **capacity,
                "status": (
                    f"run_failed:{e!r} "
                    f"(free_blocks={len(manager.free_block_ids)}, "
                    f"used_blocks={len(manager.used_block_ids)})"
                )[:300],
                "samples": samples,
                "request_records": records,
            }
        }

    merged = _merge_repeat_samples(samples)
    decision_samples = [
        decision
        for sample in samples
        for decision in sample.get("eviction_decision_samples", [])
        if isinstance(decision, dict)
    ]
    if decision_samples:
        from tests.benchmarks.steploop import percentile

        decision_elapsed = [float(decision["elapsed_us"]) for decision in decision_samples]
        decision_candidates = [float(decision["candidates"]) for decision in decision_samples]
        merged["eviction_decision_samples"] = decision_samples
        merged["eviction_decision_p50_us"] = percentile(decision_elapsed, 50)
        merged["eviction_decision_p99_us"] = percentile(decision_elapsed, 99)
        merged["eviction_decision_candidate_p50"] = percentile(decision_candidates, 50)
        merged["eviction_decision_candidate_p99"] = percentile(decision_candidates, 99)
    # 分位数一律由汇合后的逐请求样本覆盖：wave 级分位数在 N=并发 时等于该波最大值，
    # 对它再做任何跨 wave 聚合都不会重新变成分位数。
    merged.update(pooled_latency_stats(records))
    merged["ttft_p99_repeat_spread_s"] = repeat_spread(samples, "ttft_p99_s")
    merged["output_tok_s_repeat_spread"] = repeat_spread(samples, "output_tok_s")
    merged.update(
        _utilization_fields(merged, kv_blocks=kv_blocks, max_num_batched_tokens=llm.config.max_num_batched_tokens)
    )
    if capacity["eviction_triggerable"] and merged.get("evicted_blocks", 0) > 0:
        capacity["eviction_status"] = "triggered"
    return {
        "cell": {
            **merged,
            **base,
            **capacity,
            "status": "ok",
            "repeats": repeats,
            "warmup_runs": warmup_runs,
            "request_records": records,
            "samples": samples,
        }
    }


# --- 父进程 CLI ----------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=None, help="checkpoint 或 compressed-tensors 产物路径")
    parser.add_argument(
        "--quantization",
        default="none",
        choices=_QUANT_CHOICES,
        help="引擎 quantization；none 表示原精度权重。w8a8（=w8a8_int8）与 w8a8_fp8 "
        "是两条不同血缘的 compressed-tensors 产物，--model 必须换成对应那一份",
    )
    parser.add_argument("--kvcache-dtype", default="fp16", choices=_KV_DTYPE_CHOICES)
    parser.add_argument(
        "--attention-backend",
        default="triton",
        choices=_ATTENTION_CHOICES,
        help="cuda 只支持 8-bit KV（QuantizedKVBackend，迁移 spec §3.7）；"
        "cuda + fp16 KV 会在 Config 构造期显式报错，不静默回落",
    )
    parser.add_argument(
        "--operator-backend",
        default="cutlass",
        choices=_OPERATOR_CHOICES,
        help="算子后端主开关，透传到 LLM(operator_backend=...)；"
        "cuda 预设的 GEMM 字段指向对拍基线而非性能路径，见 myvllm/config.py",
    )
    parser.add_argument(
        "--stage",
        action="append",
        default=None,
        metavar="标签:key=value,...",
        help="消融阶梯的一级，可重复；未写的键继承上面的同名参数。可用键："
        "model/quant/kv/attn/op/evict/evict_strategy/evict_window。例："
        "--stage 'FP16 基线:model=/ckpt/qwen3-4b,quant=none,kv=fp16' "
        "--stage '+W8A8:model=/ckpt/qwen3-4b-w8a8,quant=w8a8' "
        "--stage '+INT8 KV:model=/ckpt/qwen3-4b-w8a8,quant=w8a8,kv=int8_per_token_head'",
    )
    parser.add_argument("--concurrency", default="1,4,8,16,32")
    parser.add_argument(
        "--workload",
        default=None,
        choices=tuple(_WORKLOADS),
        help="具名 workload 预设（与 --prompt-tokens/--output-tokens 互斥）："
        + "；".join(f"{name}={p}+{o}" for name, (p, o) in _WORKLOADS.items())
        + f"。缺省为 {_DEFAULT_WORKLOAD}。short 让系统先撞 compute/scheduling，"
        "long 才可能撞 KV 容量；8-bit KV 的容量收益必须两条都报才有证伪落点",
    )
    parser.add_argument("--prompt-tokens", type=int, default=None)
    parser.add_argument("--output-tokens", type=int, default=None)
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument(
        "--max-num-seqs",
        type=int,
        default=None,
        help=f"缺省 {_DEFAULT_MAX_NUM_SEQS}，**不随并发阶梯变化**；跨对比运行必须用同一个值",
    )
    parser.add_argument(
        "--max-num-batched-tokens",
        type=int,
        default=None,
        help=f"缺省 {_DEFAULT_MAX_NUM_BATCHED_TOKENS}，**不随并发阶梯变化**："
        "它同时决定 warmup 探测批形状，进而经 activation 峰值改变 KV 池大小；"
        "让它跟着 --concurrency 走会在阶梯中途换掉被测系统",
    )
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--kvcache-block-size", type=int, default=16)
    parser.add_argument("--enforce-eager", default="1", help="1=eager；0=允许 CUDA graph decode")
    parser.add_argument(
        "--probe-eviction-decisions",
        default="0",
        choices=("0", "1"),
        help="1 时逐次同步测 score 驱逐决策 p50/p99 与候选页数；会扰动热路径，不能与 serving 延迟混读",
    )
    parser.add_argument("--kv-eviction-min-retained-tokens", type=int, default=None)
    parser.add_argument("--kv-eviction-strategy", default="score", choices=_EVICTION_CHOICES)
    parser.add_argument("--kv-eviction-recent-window", type=int, default=32)
    parser.add_argument(
        "--slo-ttft-ms",
        type=float,
        default=_DEFAULT_SLO_TTFT_MS,
        help="判定「满足 SLO 最大并发」的 TTFT p99 上限，默认取 MLPerf v5.1 Llama3.1-8B Interactive 档的 500 ms",
    )
    parser.add_argument(
        "--slo-tpot-ms",
        type=float,
        default=_DEFAULT_SLO_TPOT_MS,
        help="同上的 TPOT p99 上限，默认 30 ms",
    )
    parser.add_argument(
        "--iso-interactivity",
        type=float,
        default=30.0,
        help="辅助等交互性截面的单用户出词速率（tok/s/user）；跨并发格插值，不外推",
    )
    parser.add_argument(
        "--refine-slo",
        action="store_true",
        help="粗扫后在「最高通过并发」与「最低失败并发」之间二分补测，把 SLO 边界夹到相邻整数；每次细化多起一个子进程",
    )
    parser.add_argument("--json", default=None, help="结果 JSON 路径（同时写 manifest）")
    parser.add_argument("--from-json", default=None, help="只渲染已有 JSON，不跑实验")
    return parser


def _stage_from_args(args: argparse.Namespace) -> StageSpec:
    """把顶层 CLI 参数收成一级 StageSpec，同时充当 --stage 的继承基底。"""
    return StageSpec(
        label=_DEFAULT_STAGE_LABEL,
        model=args.model,
        quantization=args.quantization,
        kvcache_dtype=args.kvcache_dtype,
        attention_backend=args.attention_backend,
        operator_backend=args.operator_backend,
        kv_eviction_min_retained_tokens=args.kv_eviction_min_retained_tokens,
        kv_eviction_strategy=args.kv_eviction_strategy,
        kv_eviction_recent_window=args.kv_eviction_recent_window,
    )


def render_payload(payload: Any, *, slo_ttft_ms: float, slo_tpot_ms: float, iso_target: float) -> str:
    """渲染单配置或消融两种 payload。

    消融汇总在渲染期由原始 rows 重算而非读回落盘的 `ablation`：SLO 阈值与 iso 目标
    都是判读参数而非观测量，换个阈值重读不该重跑 GPU。
    """
    if isinstance(payload, dict) and isinstance(payload.get("stages"), list):
        parts, summaries = [], []
        for entry in payload["stages"]:
            label, rows = entry.get("label", "?"), entry.get("rows", [])
            parts.append(f"\n# === stage {label} ===")
            parts.append(format_report(rows))
            summaries.append(
                summarize_stage(
                    label,
                    entry.get("spec"),
                    rows,
                    slo_ttft_ms=slo_ttft_ms,
                    slo_tpot_ms=slo_tpot_ms,
                    iso_target=iso_target,
                )
            )
        parts.append(format_ablation_table(summaries, slo_ttft_ms=slo_ttft_ms, slo_tpot_ms=slo_tpot_ms))
        return "\n".join(parts)

    rows = payload if isinstance(payload, list) else payload.get("rows")
    if not isinstance(rows, list):
        raise SystemExit("payload 既不是 stages 也不是 rows/list")
    return format_report(rows)


# 二分细化的硬上限：正常收敛只需 log2(区间宽度) 格，超出即说明判定在抖动
# （同一并发忽过忽不过），此时继续加格只是在噪声上二分。
_MAX_REFINEMENT_CELLS = 8


def _worker_failure_status(error: Exception, limit: int = 300) -> str:
    """把 worker 异常压成一行 status，保留**尾部**而不是头部。

    `run_worker` 抛出的消息是 `rc=... + 完整 STDOUT + 完整 STDERR`，真正的异常类型与
    消息在最末尾。从头截断只会留下 `rc=1` 和一段无信息的启动日志，失败格因此变成不可
    诊断——这条规则是踩过之后加的。
    """
    text = str(error).strip()
    return f"worker_failed:...{text[-limit:]}" if len(text) > limit else f"worker_failed:{text}"


def _run_rows(args: argparse.Namespace, concurrencies: Sequence[int], stage: StageSpec) -> list[dict[str, Any]]:
    from tests.benchmarks.subprocess_quant import WorkerRequest, run_worker

    quantization = None if stage.quantization == "none" else stage.quantization
    knobs = resolve_engine_knobs(args, concurrencies)
    engine_kwargs = _engine_kwargs_for_stage(stage)
    prefix = "" if stage.label == _DEFAULT_STAGE_LABEL else f"[{stage.label}] "

    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as droot:

        def run_cell(concurrency: int) -> dict[str, Any]:
            cfg = {
                "concurrency": concurrency,
                "prompt_tokens": args.prompt_tokens,
                "output_tokens": args.output_tokens,
                "warmup_runs": args.warmup_runs,
                "repeats": args.repeats,
                "seed": args.seed,
                "gpu_memory_utilization": args.gpu_memory_utilization,
                "kvcache_block_size": args.kvcache_block_size,
                "enforce_eager": args.enforce_eager == "1",
                "probe_eviction_decisions": args.probe_eviction_decisions == "1",
                "engine_kwargs": engine_kwargs,
                **knobs,
            }
            req = WorkerRequest(
                "serving_cell",
                stage.model,
                quantization,
                cfg,
                kvcache_dtype=stage.kvcache_dtype,
            )
            try:
                cell = run_worker(req, os.path.join(droot, f"c{concurrency}"))["cell"]
            except RuntimeError as e:
                cell = {
                    "concurrency": concurrency,
                    "prompt_tokens": args.prompt_tokens,
                    "output_tokens": args.output_tokens,
                    "quantization": quantization,
                    "kvcache_dtype": stage.kvcache_dtype,
                    "status": _worker_failure_status(e),
                }
            # 单配置运行的进度行保持原样，避免既有调用方的日志解析被消融模式波及。
            print(
                f"# {prefix}concurrency={concurrency}: {cell.get('status')} "
                f"tok/s={cell.get('output_tok_s')} ttft_p50={cell.get('ttft_p50_s')} "
                f"ttft_p99={cell.get('ttft_p99_s')}",
                flush=True,
            )
            return cell

        for concurrency in concurrencies:
            rows.append(run_cell(concurrency))

        if args.refine_slo:
            # 细化只在已有的通过/失败区间内取中点，不外推。旋钮已与并发解耦，
            # 追加的格与粗扫各格跑在同一个引擎配置上，可以直接并入同一张表。
            for _ in range(_MAX_REFINEMENT_CELLS):
                nxt = next_refinement_concurrency(rows, ttft_ms=args.slo_ttft_ms, tpot_ms=args.slo_tpot_ms)
                if nxt is None:
                    break
                rows.append(run_cell(nxt))
                rows.sort(key=lambda row: int(row["concurrency"]))
    return rows


def _config_for_manifest(
    args: argparse.Namespace,
    concurrencies: Sequence[int],
    stages: Sequence[StageSpec],
) -> dict[str, Any]:
    """落盘本次运行的完整判读上下文。

    引擎旋钮复用 `resolve_engine_knobs`，不在这里再推导一遍：manifest 与实际下发给
    worker 的值各算各的，迟早会漂移，而 manifest 恰恰是事后唯一能核对"这两张表是不是
    同一个系统跑的"的凭据。
    """
    from tests.benchmarks.protocol import artifact_lineage

    knobs = resolve_engine_knobs(args, concurrencies)
    return {
        "benchmark": "bench_serving",
        # 消融各级的产物血缘逐级记录：各级 --model 不同（原精度 vs compressed-tensors），
        # 只记顶层 --model 的 lineage 会让整张表的权重来源无从追溯。
        "stages": [{**stage.to_json(), "lineage": artifact_lineage(stage.model)} for stage in stages],
        # 判读参数随表落盘：脱离阈值的「满足 SLO 最大并发」无法解读。
        "slo_ttft_ms": args.slo_ttft_ms,
        "slo_tpot_ms": args.slo_tpot_ms,
        "iso_interactivity": args.iso_interactivity,
        "model": args.model,
        # FP8 产物没有 artifact_manifest.json，仍须把 config.json 的 format/version
        # 写进本次 manifest，避免只靠路径或 --quantization 名称猜测权重血缘。
        "lineage": artifact_lineage(args.model),
        "quantization": None if args.quantization == "none" else args.quantization,
        "kvcache_dtype": args.kvcache_dtype,
        "attention_backend": args.attention_backend,
        "operator_backend": args.operator_backend,
        "concurrency": list(concurrencies),
        "refine_slo": bool(args.refine_slo),
        "workload": args.workload_label,
        "prompt_tokens": args.prompt_tokens,
        "output_tokens": args.output_tokens,
        "warmup_runs": args.warmup_runs,
        "repeats": args.repeats,
        "seed": args.seed,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        **knobs,
        "kvcache_block_size": args.kvcache_block_size,
        "enforce_eager": args.enforce_eager == "1",
        "probe_eviction_decisions": args.probe_eviction_decisions == "1",
        "kv_eviction_min_retained_tokens": args.kv_eviction_min_retained_tokens,
        "kv_eviction_strategy": args.kv_eviction_strategy,
        "kv_eviction_recent_window": args.kv_eviction_recent_window,
    }


def main(argv: Sequence[str] | None = None) -> int:
    from tests.benchmarks.protocol import fingerprint_dataset, write_result_document

    args = _parser().parse_args(argv)
    render_kwargs = {
        "slo_ttft_ms": args.slo_ttft_ms,
        "slo_tpot_ms": args.slo_tpot_ms,
        "iso_target": args.iso_interactivity,
    }
    if args.from_json:
        payload = json.loads(Path(args.from_json).read_text(encoding="utf-8"))
        print(render_payload(payload, **render_kwargs))
        return 0
    if not args.model:
        raise SystemExit("真实运行必须提供 --model；--from-json 渲染模式不需要")

    # workload 解析后回写进 args：下游全部按 prompt_tokens/output_tokens 走，
    # 预设只是入口糖，不引入第二条并行的取值路径。
    args.workload_label, args.prompt_tokens, args.output_tokens = resolve_workload(args)
    if args.prompt_tokens <= 0 or args.output_tokens <= 0:
        raise SystemExit("--prompt-tokens 与 --output-tokens 必须为正整数")
    if args.warmup_runs < 0 or args.repeats <= 0:
        raise SystemExit("--warmup-runs 必须 >=0，--repeats 必须 >=1")
    if args.iso_interactivity <= 0 or args.slo_ttft_ms <= 0 or args.slo_tpot_ms <= 0:
        raise SystemExit("--iso-interactivity 与 --slo-* 必须为正数")

    concurrencies = parse_int_list(args.concurrency, name="concurrency")
    # 提前解析一次，让旋钮冲突在建第一个引擎之前就报出来，而不是跑了半小时才失败。
    resolve_engine_knobs(args, concurrencies)
    default_stage = _stage_from_args(args)
    stages = [parse_stage_spec(text, default_stage) for text in args.stage] if args.stage else [default_stage]
    labels = [stage.label for stage in stages]
    if len(set(labels)) != len(labels):
        raise SystemExit(f"--stage 标签必须互不相同：{labels}")
    for stage in stages:
        if not stage.model:
            raise SystemExit(f"--stage {stage.label!r} 没有 model，且顶层 --model 也为空")

    staged = [(stage, _run_rows(args, concurrencies, stage)) for stage in stages]

    if args.stage:
        payload: Any = {
            "stages": [{"label": stage.label, "spec": stage.to_json(), "rows": rows} for stage, rows in staged]
        }
    else:
        payload = staged[0][1]
        print("SERVING_BENCH " + json.dumps(payload, ensure_ascii=False))
    print(render_payload(payload, **render_kwargs))

    if args.json:
        config = _config_for_manifest(args, concurrencies, stages)
        dataset_fingerprint = fingerprint_dataset(
            [
                {
                    "kind": "synthetic_serving",
                    "stage": stage.label,
                    "seed": args.seed,
                    "concurrency": concurrency,
                    "prompt_tokens": args.prompt_tokens,
                    "output_tokens": args.output_tokens,
                }
                for stage in stages
                for concurrency in concurrencies
            ]
        )
        # 现有 INT8 产物目录带 artifact_manifest.json（版本三元组），
        # `export_fp8_probe.py` 导出的 FP8 产物没有；传了会直接报错，
        # 故 FP8 的产物身份改由 config 里的路径承担。
        # 消融模式各级产物不同，manifest 的单个 artifact_path 无法代表整张表，
        # 改由 config["stages"][*]["lineage"] 逐级承担。
        artifact_path = args.model if not args.stage and args.quantization == "w8a8" else None
        result, manifest = write_result_document(
            args.json,
            payload,
            config=config,
            artifact_path=artifact_path,
            dataset_fingerprint=dataset_fingerprint,
            warmup=args.warmup_runs,
            repeats=args.repeats,
        )
        print(f"# 结果 {result}")
        print(f"# manifest {manifest}")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(_REPO_ROOT))
    raise SystemExit(main())
