"""Serving 指标的纯函数契约：request/timeline schema、TTFT/request TPOT/E2E/ITL 派生、
分位数、Wilson 区间、measurement-window 吞吐/goodput 与时间线分箱。

不 import myvllm、torch 或任何 benchmark CLI —— 本模块是唯一的指标事实源；
`serving_runner.py` 只产出符合 `_REQUIRED_RECORD_FIELDS` schema 的原始观测，
判读逻辑全部收敛在这里。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

# v2 增加逐请求 `executed_prefill_tokens`（实际执行的 prefill token，含抢占重算）。
# 旧 JSON 没有这一列，用它算 cohort prefill 会得到 0 而不是"缺数据"，因此必须换版本。
SCHEMA_VERSION = "serving_metrics_v2"
QUANTILE_METHOD = "nearest_rank"
DEFAULT_QUANTILES: tuple[int, ...] = (50, 95, 99)

# §5.2 样本门槛：不满足时该格只能标 exploratory，不得写入 README headline。
MIN_AGGREGATE_REQUESTS = 1000
MIN_SEED_REQUESTS = 100

_REQUIRED_RECORD_FIELDS = (
    "request_id",
    "phase",
    "planned_arrival_s",
    "admitted_at_s",
    "first_token_at_s",
    "last_token_at_s",
    "completed_at_s",
    "token_delivery_offsets_s",
    "delivery_chunk_sizes",
    "num_output_tokens",
    "executed_prefill_tokens",
    "finish_reason",
    "timed_out",
)


class SchemaError(ValueError):
    """结果 payload 或 request record 的 schema/version 不匹配。"""


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


# --- 原始记录校验 ---------------------------------------------------------------


def validate_record(record: Mapping[str, Any]) -> None:
    """校验单条 request record 具备 §4.1 全部字段；不校验取值范围。"""
    missing = [field for field in _REQUIRED_RECORD_FIELDS if field not in record]
    if missing:
        raise SchemaError(f"request record 缺少字段：{missing}")


def validate_schema(payload: Mapping[str, Any]) -> None:
    """校验结果 payload 的 `schema_version`；任何旧 schema JSON 必须被拒绝。"""
    version = payload.get("schema_version")
    if version != SCHEMA_VERSION:
        raise SchemaError(
            f"serving 结果 schema_version 不匹配：期望 {SCHEMA_VERSION!r}，实际 {version!r}；"
            "旧 schema JSON 不能被本协议重渲染，需用新 CLI 重跑"
        )


# --- 逐请求派生 ------------------------------------------------------------------


def ttft_s(record: Mapping[str, Any]) -> float | None:
    """TTFT：计划到达到首 token 可见时刻，保留等待下一个 scheduler step 的入场延迟。"""
    arrival = record.get("planned_arrival_s")
    first = record.get("first_token_at_s")
    if not _is_number(arrival) or not _is_number(first):
        return None
    return first - arrival


def request_tpot_s(record: Mapping[str, Any]) -> float | None:
    """单请求首末 token 间的平均时间；输出 <=1 token 无定义，不等于 token-level ITL。"""
    first = record.get("first_token_at_s")
    last = record.get("last_token_at_s")
    n = record.get("num_output_tokens")
    if not _is_number(first) or not _is_number(last) or not isinstance(n, int) or n <= 1:
        return None
    return (last - first) / (n - 1)


def e2e_s(record: Mapping[str, Any]) -> float | None:
    """E2E/TTLT：计划到达到请求完成。"""
    arrival = record.get("planned_arrival_s")
    completed = record.get("completed_at_s")
    if not _is_number(arrival) or not _is_number(completed):
        return None
    return completed - arrival


def itl_values_s(record: Mapping[str, Any]) -> list[float]:
    """相邻真实交付事件的间隔。

    `token_delivery_offsets_s` 每项是一次真实观测到的交付时刻（一个 step 产出多个
    token 时只记一项，`delivery_chunk_sizes` 另记该项的 token 数）。ITL 只对这些
    真实事件求差，不对 chunk 内的 token 做均匀插值——插值会把从未观测到的时刻
    当成数据点，这正是旧 `SeqRecorder.observe()` 的问题。
    """
    offsets = record.get("token_delivery_offsets_s") or []
    valid = [offset for offset in offsets if _is_number(offset)]
    return [b - a for a, b in zip(valid, valid[1:])]


def meets_joint_slo(record: Mapping[str, Any], *, ttft_ms: float, tpot_ms: float) -> bool:
    """联合 TTFT + request TPOT 判定。

    timeout、未首 token、未完成均判失败，不从判定中剔除——它们必须留在 SLO 分母里。
    输出恰好 1 token 的请求没有 request TPOT，此时只受 TTFT 约束（§4.1 明确约束，
    不是"数据缺失所以跳过"）。
    """
    if record.get("timed_out"):
        return False
    ttft = ttft_s(record)
    if ttft is None or ttft * 1000.0 > ttft_ms:
        return False
    num_output_tokens = record.get("num_output_tokens")
    if isinstance(num_output_tokens, int) and num_output_tokens <= 1:
        return True
    tpot = request_tpot_s(record)
    if tpot is None:
        return False
    return tpot * 1000.0 <= tpot_ms


# --- 分位数与区间 ----------------------------------------------------------------


def quantile(values: Sequence[float], q: float) -> float | None:
    """最近秩分位数（不插值），`q` 取值范围 [0, 100]。"""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


def quantile_stats(
    values: Sequence[float], *, prefix: str, quantiles: Sequence[int] = DEFAULT_QUANTILES
) -> dict[str, Any]:
    """把一组样本压成 `{prefix}_p{q}_s` + `{prefix}_n` + `{prefix}_quantile_method`。"""
    stats: dict[str, Any] = {f"{prefix}_p{q}_s": quantile(values, q) for q in quantiles}
    stats[f"{prefix}_n"] = len(values)
    stats[f"{prefix}_quantile_method"] = QUANTILE_METHOD
    return stats


def wilson_interval(successes: int, total: int, *, z: float = 1.959963984540054) -> tuple[float | None, float | None]:
    """95% Wilson score interval（默认 z 对应 95%），暴露达成率的样本不确定性。

    通过判定仍按预先声明的 observed target；此区间不替代通过/失败判定。
    """
    if total <= 0:
        return None, None
    if not 0 <= successes <= total:
        raise ValueError(f"successes={successes} 必须落在 [0, total={total}]")
    p = successes / total
    denom = 1 + z * z / total
    center = p + z * z / (2 * total)
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    lower = (center - margin) / denom
    upper = (center + margin) / denom
    return max(0.0, lower), min(1.0, upper)


# --- SLO 达成 --------------------------------------------------------------------


def slo_attainment(records: Sequence[Mapping[str, Any]], *, ttft_ms: float, tpot_ms: float) -> dict[str, Any]:
    """逐请求联合 SLO 达成率，含 95% Wilson 区间。失败/timeout 请求留在分母。"""
    total = len(records)
    if total == 0:
        return {
            "slo_attainment": None,
            "slo_ok": 0,
            "slo_total": 0,
            "slo_ci_low": None,
            "slo_ci_high": None,
        }
    ok = sum(1 for record in records if meets_joint_slo(record, ttft_ms=ttft_ms, tpot_ms=tpot_ms))
    low, high = wilson_interval(ok, total)
    return {"slo_attainment": ok / total, "slo_ok": ok, "slo_total": total, "slo_ci_low": low, "slo_ci_high": high}


def failure_counts(records: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """timeout 与「既未 timeout 也未完成」的记账异常分列。"""
    timed_out = sum(1 for record in records if bool(record.get("timed_out")))
    failed = sum(1 for record in records if not record.get("timed_out") and record.get("completed_at_s") is None)
    return {"num_timed_out": timed_out, "num_failed": failed}


# --- measurement-window 速率与聚合指标（§4.2） -----------------------------------


def _in_measurement_window(value: Any, *, start_s: float | None, end_s: float | None) -> bool:
    if not _is_number(value):
        return False
    return (start_s is None or value >= start_s) and (end_s is None or value < end_s)


def _measurement_cohort(
    records: Sequence[Mapping[str, Any]], *, start_s: float | None, end_s: float | None
) -> list[Mapping[str, Any]]:
    return [
        record
        for record in records
        if record.get("phase") == "measurement"
        or _in_measurement_window(record.get("planned_arrival_s"), start_s=start_s, end_s=end_s)
    ]


def measurement_rates(
    records: Sequence[Mapping[str, Any]],
    *,
    measurement_duration_s: float,
    ttft_ms: float,
    tpot_ms: float,
    measurement_start_s: float | None = None,
    measurement_end_s: float | None = None,
) -> dict[str, Any]:
    """计算 measurement window 内的五种速率，分母统一为 measurement duration。

    offered/goodput 的 cohort 是窗口内计划到达的请求；admitted/completed 与 output
    则严格按真实事件时刻裁窗。因此 drain 中完成的 measurement 请求仍参与其 E2E
    和 SLO 判定，却不被误算进 measurement 的 completed/output throughput。
    """
    if measurement_duration_s <= 0:
        raise ValueError(f"measurement_duration_s 必须为正：{measurement_duration_s}")
    cohort = _measurement_cohort(records, start_s=measurement_start_s, end_s=measurement_end_s)
    admitted = sum(
        1
        for record in records
        if _in_measurement_window(record.get("admitted_at_s"), start_s=measurement_start_s, end_s=measurement_end_s)
    )
    completed = sum(
        1
        for record in records
        if _in_measurement_window(record.get("completed_at_s"), start_s=measurement_start_s, end_s=measurement_end_s)
    )
    output_tokens = sum(
        size
        for record in records
        for offset, size in zip(record.get("token_delivery_offsets_s") or [], record.get("delivery_chunk_sizes") or [])
        if _in_measurement_window(offset, start_s=measurement_start_s, end_s=measurement_end_s)
        and isinstance(size, int)
        and size >= 0
    )
    attainment = slo_attainment(cohort, ttft_ms=ttft_ms, tpot_ms=tpot_ms)
    return {
        "offered_rate_req_s": len(cohort) / measurement_duration_s,
        "admitted_rate_req_s": admitted / measurement_duration_s,
        "completed_rate_req_s": completed / measurement_duration_s,
        "output_throughput_tok_s": output_tokens / measurement_duration_s,
        "request_goodput_req_s": attainment["slo_ok"] / measurement_duration_s,
        **attainment,
    }


def cohort_prefill(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """measurement cohort 的实际执行 prefill 账。

    分子是 cohort 内各请求**实际被执行**的 prefill token（含抢占后的重算），分母是
    cohort 的请求数。这与"引擎生命周期的前缀命中计数 ÷ measurement 请求数"是两个
    不同的量：后者的分子里混着 warmup 请求的执行，而分母只数 measurement 请求，
    两端口径不一致，比值没有意义。
    """
    total = 0
    missing = 0
    for record in records:
        value = record.get("executed_prefill_tokens")
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            missing += 1
            continue
        total += value
    if missing:
        raise SchemaError(
            f"{missing} 条请求缺少可用的 executed_prefill_tokens；"
            "这一列必须来自 schedule 探针的实测，不能按 prompt 长度推导"
        )
    num_requests = len(records)
    return {
        "cohort_requests": num_requests,
        "executed_prefill_tokens": total,
        "prefill_tokens_per_request": (total / num_requests) if num_requests else None,
    }


def cell_metrics(
    records: Sequence[Mapping[str, Any]],
    *,
    measurement_duration_s: float,
    ttft_ms: float,
    tpot_ms: float,
    measurement_start_s: float | None = None,
    measurement_end_s: float | None = None,
) -> dict[str, Any]:
    """单个 `(stage, workload, offered_rate, seed)` 格的完整聚合指标（§4.2）。"""
    cohort = _measurement_cohort(records, start_s=measurement_start_s, end_s=measurement_end_s)
    ttfts = [value for record in cohort if (value := ttft_s(record)) is not None]
    tpots = [value for record in cohort if (value := request_tpot_s(record)) is not None]
    e2es = [value for record in cohort if (value := e2e_s(record)) is not None]
    itls = [value for record in cohort for value in itl_values_s(record)]
    return {
        **quantile_stats(ttfts, prefix="ttft"),
        **quantile_stats(tpots, prefix="request_tpot"),
        **quantile_stats(e2es, prefix="e2e"),
        **quantile_stats(itls, prefix="itl"),
        **measurement_rates(
            records,
            measurement_duration_s=measurement_duration_s,
            ttft_ms=ttft_ms,
            tpot_ms=tpot_ms,
            measurement_start_s=measurement_start_s,
            measurement_end_s=measurement_end_s,
        ),
        **failure_counts(cohort),
        **cohort_prefill(cohort),
    }


def sample_profile(*, per_seed_counts: Sequence[int], declared_profile: str = "confirmation") -> str:
    """按声明 profile 与 §5.2 样本门槛判定 `confirmation`/`exploratory`。

    足够多的 scan 样本仍是 scan，不能因为请求数恰好超过门槛就升级为正式结论；
    confirmation 则至少需要三个独立 seed、每 seed 100 条和聚合 1,000 条。
    """
    if declared_profile not in {"scan", "confirmation"}:
        raise ValueError(f"未知 profile：{declared_profile!r}")
    if declared_profile != "confirmation" or len(per_seed_counts) < 3:
        return "exploratory"
    total = sum(per_seed_counts)
    if total >= MIN_AGGREGATE_REQUESTS and all(count >= MIN_SEED_REQUESTS for count in per_seed_counts):
        return "confirmation"
    return "exploratory"


def aggregate_seed_cells(
    seed_cells: Sequence[Mapping[str, Any]], *, ttft_ms: float, tpot_ms: float, declared_profile: str = "confirmation"
) -> dict[str, Any]:
    """跨 seed 汇合成一个聚合 rate 的指标。

    分位数与 SLO 用汇合后的逐请求样本重算，不对每个 seed 已算好的分位数再聚合
    （个位数 seed 数下对分位数取平均/中位数不是任何标准意义上的分位数）。速率类
    对每个 seed 的（分子, 分母）求和后统一相除：多个 seed 是同一系统的独立重复
    实验，各自的 measurement duration 顺序相加，与单 seed 的 `measurement_rates`
    使用同一定义。

    Args:
        seed_cells: 每项需含 `records`（该 seed 的逐请求原始记录）与
            `measurement_duration_s`。
    """
    if not seed_cells:
        raise ValueError("至少需要一个 seed 的 cell")
    pooled_records: list[Mapping[str, Any]] = []
    per_seed_counts: list[int] = []
    total_duration = 0.0
    measurement_start_s: float | None = None
    measurement_end_s: float | None = None
    for cell in seed_cells:
        records = cell["records"]
        pooled_records.extend(records)
        start_s = cell.get("measurement_start_s")
        end_s = cell.get("measurement_end_s")
        if measurement_start_s is None and measurement_end_s is None:
            measurement_start_s, measurement_end_s = start_s, end_s
        elif (start_s, end_s) != (measurement_start_s, measurement_end_s):
            raise ValueError("跨 seed 聚合要求 measurement window 相同")
        cohort = _measurement_cohort(records, start_s=start_s, end_s=end_s)
        per_seed_counts.append(len(cohort))
        duration = cell["measurement_duration_s"]
        if duration <= 0:
            raise ValueError(f"measurement_duration_s 必须为正：{duration}")
        total_duration += duration
    # 每个 seed 的相对时钟都从零开始，但 session 配置要求其 window 边界相同；因而
    # 可用同一对相对边界统计所有 seed 的 admission/completion/delivery 事件。
    return {
        "num_seeds": len(seed_cells),
        "sample_profile": sample_profile(per_seed_counts=per_seed_counts, declared_profile=declared_profile),
        **cell_metrics(
            pooled_records,
            measurement_duration_s=total_duration,
            ttft_ms=ttft_ms,
            tpot_ms=tpot_ms,
            measurement_start_s=measurement_start_s,
            measurement_end_s=measurement_end_s,
        ),
    }


# --- 时间序列分箱（§4.4） ---------------------------------------------------------


def _mean_optional(values: Sequence[float | None]) -> float | None:
    present = [value for value in values if _is_number(value)]
    return sum(present) / len(present) if present else None


def _max_optional(values: Sequence[float | None]) -> float | None:
    present = [value for value in values if _is_number(value)]
    return max(present) if present else None


_PRESSURE_PREFIXES = ("repeat_preemptions", "proactive_swap_preemptions", "headroom_deferrals",
                      "swap_out_bytes", "swap_in_bytes")


def bin_timeline(samples: Sequence[Mapping[str, Any]], *, bin_s: float = 1.0) -> list[dict[str, Any]]:
    """按固定 bin 宽度聚合逐 step timeline 样本。

    `phase` 是分组键，绝不跨 phase 合并——`bin["phase"]` 让下游按阶段过滤（例如
    只统计 measurement 窗口的完成速率），drain 阶段的样本因此不会被悄悄并入
    measurement 吞吐。速率字段（`completed_rate_req_s`、
    `output_throughput_tok_s`）由相邻 bin 的累计值作差再除以 `bin_s` 得到；首个
    bin 没有前驱，速率为 `None`。
    """
    if bin_s <= 0:
        raise ValueError(f"bin_s 必须为正：{bin_s}")
    if not samples:
        return []
    ordered = sorted(samples, key=lambda sample: sample["timestamp_s"])
    # phase 是分组键的一部分：一个 bin 恰好跨越 warmup/measurement 或 measurement/drain
    # 边界时，按 bin index 单独分组会把两个阶段的累计事件混成一行。
    grouped: dict[tuple[int, str], list[Mapping[str, Any]]] = {}
    for sample in ordered:
        index = int(sample["timestamp_s"] // bin_s)
        grouped.setdefault((index, sample["phase"]), []).append(sample)

    rows: list[dict[str, Any]] = []
    prev: dict[str, Any] | None = None
    for (index, _phase), group in sorted(grouped.items(), key=lambda item: item[1][0]["timestamp_s"]):
        last = group[-1]
        row: dict[str, Any] = {
            "bin_index": index,
            "bin_start_s": index * bin_s,
            "phase": last["phase"],
            "waiting_requests_mean": sum(sample["waiting_requests"] for sample in group) / len(group),
            "waiting_requests_max": max(sample["waiting_requests"] for sample in group),
            "running_requests_mean": sum(sample["running_requests"] for sample in group) / len(group),
            "running_requests_max": max(sample["running_requests"] for sample in group),
            "kv_utilization_mean": _mean_optional([sample.get("kv_utilization") for sample in group]),
            "kv_utilization_max": _max_optional([sample.get("kv_utilization") for sample in group]),
            "completed_requests_cumulative": last["completed_requests_cumulative"],
            "output_tokens_cumulative": last["output_tokens_cumulative"],
            "preemptions_cumulative": last["preemptions_cumulative"],
            "recomputed_prefill_tokens_cumulative": last["recomputed_prefill_tokens_cumulative"],
            # transient swap 队列取 bin 内峰值：它们的意义是「同时有多少请求不可调度」，
            # 取均值会把短促但致命的尖峰抹平。老 timeline 没有这些键时保持缺省 0。
            "swapping_out_requests_max": max(sample.get("swapping_out_requests", 0) for sample in group),
            "swapped_requests_max": max(sample.get("swapped_requests", 0) for sample in group),
            "restoring_requests_max": max(sample.get("restoring_requests", 0) for sample in group),
            "swap_preemptions_cumulative": last.get("swap_preemptions_cumulative", 0),
            "swap_overflow_recompute_cumulative": last.get("swap_overflow_recompute_cumulative", 0),
            # 抢占诊断累计量（serving_runner.PRESSURE_COUNTERS）；老 timeline 缺键时不出现，
            # 不能按 0 补——补 0 会把「没记」读成「没发生」。
            **{key: last[key] for key in last
               if key.endswith("_cumulative") and key.startswith(_PRESSURE_PREFIXES)},
            "max_step_s": _max_optional([sample.get("max_step_s") for sample in group]),
        }
        elapsed = row["bin_start_s"] - prev["bin_start_s"] if prev is not None else 0.0
        if elapsed > 0:
            row["completed_rate_req_s"] = (
                row["completed_requests_cumulative"] - prev["completed_requests_cumulative"]
            ) / elapsed
            row["output_throughput_tok_s"] = (
                row["output_tokens_cumulative"] - prev["output_tokens_cumulative"]
            ) / elapsed
        else:
            # 两个 phase 落在同一 bin 时没有完整 bin 宽度可作为速率分母；保留两行
            # 及其累计计数，但不凭空选择一个时间跨度。
            row["completed_rate_req_s"] = None
            row["output_throughput_tok_s"] = None
        rows.append(row)
        prev = row
    return rows


def filter_phase(rows: Sequence[Mapping[str, Any]], phase: str) -> list[dict[str, Any]]:
    """只保留指定 phase 的分箱行；用于把 drain 从 measurement 窗口的读数中挡出去。"""
    return [dict(row) for row in rows if row.get("phase") == phase]


# --- hybrid 检查点计数器的窗口拆分 -------------------------------------------------


def hybrid_window_deltas(
    timeline: Sequence[Mapping[str, Any]],
    seed_counters: Mapping[str, Mapping[str, int]],
) -> dict[str, dict[str, dict[str, int]]]:
    """把 hybrid 目录计数器的整段 traffic 增量拆成 warmup/measurement/drain 三个窗口。

    归属口径与 timeline 一致：按 step **完成时刻**归窗，跨边界的 step 计入其完成所在
    窗口。计数器只随 step 内的调度/poll 路径变化，没有样本的窗口因此增量为零；
    最后一个 step 之后才被识别的变化（如果存在）只体现在调用方持有的整段 delta 里。

    Args:
        timeline: 未分箱的逐 step 样本，每项可带 `hybrid_counters`（runner 在有
            hybrid 索引时写入，桩引擎没有该键）。
        seed_counters: seed 相结束时的计数器快照，`{"gpu": {...}, "host": {...}}`，
            键不存在的目录不出现在返回值里。

    Returns:
        `{目录: {窗口: {计数器: 净增量}}}`；窗口固定为 warmup/measurement/drain 三键。
    """
    last_by_phase: dict[str, Mapping[str, Any]] = {}
    for sample in timeline:
        counters = sample.get("hybrid_counters") or None
        phase = sample.get("phase")
        if counters and isinstance(phase, str):
            last_by_phase[phase] = counters
    result: dict[str, dict[str, dict[str, int]]] = {}
    for name, base in seed_counters.items():
        previous = dict(base)
        windows: dict[str, dict[str, int]] = {}
        for phase in ("warmup", "measurement", "drain"):
            current = dict(last_by_phase.get(phase, {}).get(name, previous))
            windows[phase] = {key: int(current.get(key, 0)) - int(previous.get(key, 0))
                              for key in set(current) | set(previous)}
            previous = current
        result[name] = windows
    return result
