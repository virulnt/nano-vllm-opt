"""开环 serving 基准：按泊松到达率加压，测 SLO 达成率与 goodput。每个到达率单起进程，与 `bench_serving` 同因（引擎的全局 process group、固定 shm 与随环境变化的 KV 池）。"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from random import Random
from typing import Any

# 引擎旋钮与 workload 预设与闭环入口共用同一份定义：两个入口必须跑在同一个被测系统上，
# 各写一份常量迟早会漂成两个系统，那时候两张表就没法互相解释了。
from tests.benchmarks.bench_serving import (
    _CELL_ERRORS,
    _DEFAULT_MAX_NUM_BATCHED_TOKENS,
    _DEFAULT_MAX_NUM_SEQS,
    _DEFAULT_SLO_TPOT_MS,
    _DEFAULT_SLO_TTFT_MS,
    _WORKLOADS,
    StageSpec,
    _cell,
    _clear_prefix_cache_metadata,
    _engine_kwargs_for_stage,
    _make_prompts,
    _resolved_backend_fields,
    _ServingProbe,
    _utilization_fields,
    _worker_failure_status,
    classify_bottleneck,
    parse_stage_spec,
    resolve_workload,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent

# 驱动自身跟不上时的判废阈值：最大入场延迟相对**单步最长墙钟**的倍数。
# 不拿「到达间隔」做分母：迭代级调度下请求本来就只能在 scheduler 迭代边界入场
# （vLLM 的 async engine 同理），单步 372 ms 的系统在 8 req/s 下必然出现约 372 ms 的
# 入场延迟——那是被测系统的性质，不是驱动的缺陷，按到达间隔判会把正常格全部误废。
# 真正的驱动缺陷表现为延迟显著超过单步时长，取 2 倍作阈值。
_MAX_ADMISSION_DELAY_STEPS = 2.0
# 稳态窗口内「后半段 TTFT 中位数 / 前半段 TTFT 中位数」超过该比例时判为队列无界增长。
# 不用「实际完成速率 / 设定到达率」做这个判据：完成速率的分母是整段墙钟、含最后一批
# 请求的收尾解码，请求数越少这段占比越大——64 个请求、2 req/s 的健康运行实测只有
# 1.73 req/s（86%），会被误判成过载。排队系统稳定的特征是延迟分布平稳而不是某个比值
# 达标，所以直接测延迟随到达顺序有没有系统性抬升。
_MAX_TTFT_TREND_RATIO = 2.0


# --- 纯函数 --------------------------------------------------------------------


def poisson_arrivals(rate_req_s: float, num_requests: int, seed: int) -> list[float]:
    """泊松过程的到达时刻（秒），首个请求在 t=0。

    用指数分布的到达间隔而不是等间隔：等间隔到达不会产生排队，测出来的是流水线延迟
    而不是排队系统的行为，goodput 曲线会整体右移。这是 vLLM `benchmark_serving` 与
    MLPerf LoadGen server 场景的同一口径。
    """
    if rate_req_s <= 0:
        raise ValueError(f"到达率必须为正：{rate_req_s}")
    rng = Random(seed)
    offsets, now = [], 0.0
    for _ in range(num_requests):
        offsets.append(now)
        now += rng.expovariate(rate_req_s)
    return offsets


def steady_records(records: Sequence[Mapping[str, Any]], *, warmup_requests: int) -> list[Mapping[str, Any]]:
    """按到达顺序裁掉爬坡窗口，只留稳态样本。

    开环起步时池子是空的，最早的若干请求既没有排队也没有邻居争抢，它们的延迟系统性
    偏低。按**到达顺序**裁而不是按完成顺序：完成顺序已经被延迟本身污染，用它裁会优先
    裁掉快的那些，把结论往坏的方向偏。
    """
    ordered = sorted(records, key=lambda record: record.get("arrival_offset_s", 0.0))
    return ordered[warmup_requests:]


def steady_window(records: Sequence[Mapping[str, Any]]) -> dict[str, float | None]:
    """返回稳态请求窗口的起止、时长与输出 token 数。

    窗口从裁掉爬坡后首条请求的**计划到达**开始，到该集合最后一条请求完成为止；
    这样请求 goodput 与稳态输出吞吐共享同一分母，也不会把开环收尾阶段悄悄从分母抹掉。
    缺完成时刻时不猜测时长，调用方保留缺失而非回退到整段墙钟。
    """
    if not records:
        return {"steady_start_s": None, "steady_end_s": None, "steady_duration_s": None, "steady_output_tokens": 0.0}
    start = records[0].get("arrival_offset_s")
    if not isinstance(start, (int, float)) or isinstance(start, bool):
        return {"steady_start_s": None, "steady_end_s": None, "steady_duration_s": None, "steady_output_tokens": 0.0}
    ends = [
        record["end_offset_s"]
        for record in records
        if isinstance(record.get("end_offset_s"), (int, float)) and not isinstance(record.get("end_offset_s"), bool)
    ]
    end = max(ends) if ends else None
    duration = end - start if end is not None and end > start else None
    output_tokens = sum(
        record.get("num_output_tokens", 0)
        for record in records
        if isinstance(record.get("num_output_tokens"), (int, float))
        and not isinstance(record.get("num_output_tokens"), bool)
    )
    return {
        "steady_start_s": float(start),
        "steady_end_s": float(end) if end is not None else None,
        "steady_duration_s": duration,
        "steady_output_tokens": float(output_tokens),
    }


def ttft_trend_ratio(records: Sequence[Mapping[str, Any]]) -> float | None:
    """稳态窗口内后半段与前半段的 TTFT 中位数之比，用来判断队列是否在增长。

    输入必须已按到达顺序排好（`steady_records` 的输出）。稳定的排队系统里延迟分布是
    平稳的，该比值约为 1；系统吃不下到达率时队列持续变长，后到的请求等得越来越久，
    比值随运行时长发散。用中位数而不是均值：过载时尾部本来就重，均值会被少数极端值
    主导，反而看不出趋势本身是否平稳。

    Returns:
        有效 TTFT 少于 4 条（分不出两段）或前半段中位数为 0 时返回 None，表示无判据。
    """
    ttfts = [
        record["ttft_s"]
        for record in records
        if isinstance(record.get("ttft_s"), (int, float)) and not isinstance(record.get("ttft_s"), bool)
    ]
    if len(ttfts) < 4:
        return None
    half = len(ttfts) // 2
    early, late = statistics.median(ttfts[:half]), statistics.median(ttfts[half:])
    return late / early if early > 0 else None


def slo_attainment(records: Sequence[Mapping[str, Any]], *, ttft_ms: float, tpot_ms: float) -> dict[str, Any]:
    """逐请求判定 SLO 达成，返回达成率与样本数。

    与闭环入口按分位数判定不同：goodput 的定义就是"达成 SLO 的请求速率"，判定必须
    落到单条请求上。没产出 token 的请求（被截断、失败）计为未达成，不能从分母里剔除。
    """
    total = len(records)
    if not total:
        return {"attainment": None, "num_ok": 0, "num_requests": 0}
    num_ok = 0
    for record in records:
        ttft = record.get("ttft_s")
        tpot = record.get("tpot_mean_s")
        if not isinstance(ttft, (int, float)) or isinstance(ttft, bool):
            continue
        if ttft * 1000.0 > ttft_ms:
            continue
        # 单 token 输出没有 TPOT，此时只受 TTFT 约束——补一个虚构的 TPOT 会凭空
        # 制造达成或未达成。
        if isinstance(tpot, (int, float)) and not isinstance(tpot, bool) and tpot * 1000.0 > tpot_ms:
            continue
        num_ok += 1
    return {"attainment": num_ok / total, "num_ok": num_ok, "num_requests": total}


def load_is_valid(row: Mapping[str, Any]) -> tuple[bool, str | None]:
    """判断该到达率格是否真的施加了设定的负载。

    两种失效各自对应一个明确原因，都必须挡在结论之前：驱动线程跟不上（入场延迟远超
    单步时长），或系统已过载到队列无界增长（TTFT 随到达顺序系统性抬升）。

    等一个 step 边界不算失效：迭代级调度下请求本来就只能在迭代边界入场，这段延迟属于
    被测系统并已计入 TTFT。缺 `max_step_s` 时不做驱动判定——宁可不判，也不用到达间隔
    这个错误的分母把正常格判死。

    `achieved_rate_req_s` 只作诊断展示，不参与判废——理由见 `_MAX_TTFT_TREND_RATIO`。
    """
    rate = row.get("offered_rate_req_s")
    if not isinstance(rate, (int, float)) or rate <= 0:
        return False, "missing_offered_rate"
    max_delay = row.get("max_admission_delay_s")
    max_step = row.get("max_step_s")
    if (
        isinstance(max_delay, (int, float))
        and isinstance(max_step, (int, float))
        and max_step > 0
        and max_delay > _MAX_ADMISSION_DELAY_STEPS * max_step
    ):
        return False, "driver_cannot_keep_up"
    trend = row.get("ttft_trend_ratio")
    if isinstance(trend, (int, float)) and trend > _MAX_TTFT_TREND_RATIO:
        return False, "queue_unbounded"
    return True, None


def sustainable_rate_interval(rows: Sequence[Mapping[str, Any]], *, attainment_target: float) -> dict[str, Any]:
    """返回达成率仍不低于目标的最高有效到达率，及其上最低的失败到达率。

    只报最高通过速率会把扫描粒度混进结论，理由与闭环入口的 SLO 边界区间相同：
    通过 4 req/s、失败 8 req/s 时，真实容量在 4 与 8 之间的任何位置都可能。
    """
    passing, failing = [], []
    for row in rows:
        valid, _ = load_is_valid(row)
        attainment = row.get("attainment")
        if row.get("status") != "ok" or not valid or not isinstance(attainment, (int, float)):
            continue
        (passing if attainment >= attainment_target else failing).append(float(row["offered_rate_req_s"]))
    if not passing:
        return {"sustainable_rate_req_s": None, "first_failing_rate_req_s": min(failing) if failing else None}
    ceiling = max(passing)
    above = [rate for rate in failing if rate > ceiling]
    return {"sustainable_rate_req_s": ceiling, "first_failing_rate_req_s": min(above) if above else None}


def format_goodput_table(rows: Sequence[Mapping[str, Any]], *, ttft_ms: float, tpot_ms: float) -> str:
    """渲染开环表；失效格保留原因，不留空也不静默剔除。"""
    lines = [
        "\n## Open-loop per-rate SLO measurements",
        (
            "| 到达率 req/s | 状态 | 有效 | 完成 req/s(诊断) | TTFT 趋势 | 稳态样本 | SLO 达成率 | "
            "请求 goodput req/s | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | TPOT p99 ms | "
            "稳态输出 tok/s | 整段输出 tok/s | "
            "最大入场延迟 ms | 单步最长 ms | preemptions | 瓶颈 |"
        ),
        "|---:|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|---|",
    ]
    for row in rows:
        if row.get("status") != "ok":
            lines.append(f"| {row.get('offered_rate_req_s')} | `{row.get('status')}` " + "| — " * 17 + "|")
            continue
        valid, reason = load_is_valid(row)
        lines.append(
            f"| {row.get('offered_rate_req_s')} | `ok` "
            f"| {'是' if valid else '否:' + str(reason)} "
            f"| {_cell(row.get('achieved_rate_req_s'), '{:.2f}')} "
            f"| {_cell(row.get('ttft_trend_ratio'), '{:.2f}')} "
            f"| {_cell(row.get('num_requests'), '{:.0f}')} "
            f"| {_cell(row.get('attainment'), '{:.1%}')} "
            f"| {_cell(row.get('request_goodput_req_s'), '{:.2f}')} "
            f"| {_cell(row.get('ttft_p50_s'), '{:.1f}', 1000)} "
            f"| {_cell(row.get('ttft_p99_s'), '{:.1f}', 1000)} "
            f"| {_cell(row.get('tpot_p50_s'), '{:.1f}', 1000)} "
            f"| {_cell(row.get('tpot_p99_s'), '{:.1f}', 1000)} "
            f"| {_cell(row.get('steady_output_tok_s'), '{:.1f}')} "
            f"| {_cell(row.get('output_tok_s'), '{:.1f}')} "
            f"| {_cell(row.get('max_admission_delay_s'), '{:.1f}', 1000)} "
            f"| {_cell(row.get('max_step_s'), '{:.1f}', 1000)} "
            f"| {_cell(row.get('preemptions'), '{:.0f}')} "
            f"| {classify_bottleneck(row)} |"
        )
    lines.append(
        f"\nSLO：逐请求 TTFT ≤ {ttft_ms:g} ms 且平均 TPOT ≤ {tpot_ms:g} ms。分位数来自裁掉爬坡窗口后的稳态逐请求样本。"
    )
    lines.append(
        f"「有效」为否的格不参与 sustainable offered-rate 判定：`driver_cannot_keep_up` 表示最大入场延迟"
        f"超过单步最长墙钟的 {_MAX_ADMISSION_DELAY_STEPS:g} 倍（等一个 step 边界是迭代级"
        f"调度的固有行为、已计入 TTFT，不算失效）；`queue_unbounded` 表示稳态窗口后半段的 TTFT 中位数"
        f"超过前半段的 {_MAX_TTFT_TREND_RATIO:g} 倍（队列在增长，系统吃不下该到达率）。"
    )
    return "\n".join(lines)


def format_goodput_summary(rows: Sequence[Mapping[str, Any]], *, attainment_target: float) -> str:
    interval = sustainable_rate_interval(rows, attainment_target=attainment_target)
    ceiling, failing = interval["sustainable_rate_req_s"], interval["first_failing_rate_req_s"]
    if ceiling is None:
        boundary = f"无（最低失败到达率 {failing}）" if failing is not None else "无有效格"
    elif failing is None:
        boundary = f"≥{ceiling:g}（未测到失败格）"
    else:
        boundary = f"{ceiling:g}..<{failing:g}"
    lines = [
        f"\n**SLO sustainable offered-rate（达成率 ≥ {attainment_target:.0%}）：{boundary} req/s**",
        "边界写成区间时表示真实可持续到达率落在该区间内、扫描未测穿；跨配置比较必须比区间。",
    ]
    # 被判废的格必须在结论旁点名。否则「未测到失败格」会读成「扫到顶都没压垮」，
    # 而真实情况可能是更高的那几格根本没施加成设定负载。
    discarded = [
        (row.get("offered_rate_req_s"), load_is_valid(row)[1])
        for row in rows
        if row.get("status") == "ok" and not load_is_valid(row)[0]
    ]
    if discarded:
        lines.append(
            "判废未计入的到达率："
            + "；".join(f"{rate:g} req/s（{reason}）" for rate, reason in discarded)
            + "。这些格的负载未按设定施加，上限的右端仍是未知，不能读成「压不垮」。"
        )
    return "\n".join(lines)


# --- 子进程 op ----------------------------------------------------------------


def op_goodput_cell(req) -> dict:
    """子进程：建一份 LLM，按一个到达率跑一轮开环，返回单 cell。"""
    import torch

    from myvllm import LLM, SamplingParams
    from tests.benchmarks.kv_budget import budget_cell, probe_kv_budget
    from tests.benchmarks.steploop import percentile, run_open_loop, warmup_shapes

    cfg = req.config
    rate = float(cfg["offered_rate_req_s"])
    num_requests = int(cfg["num_requests"])
    warmup_requests = int(cfg["warmup_requests"])
    prompt_tokens = int(cfg["prompt_tokens"])
    output_tokens = int(cfg["output_tokens"])
    seed = int(cfg.get("seed", 0))
    errors = (torch.cuda.OutOfMemoryError,) + _CELL_ERRORS

    engine_kwargs = dict(cfg.get("engine_kwargs", {}))
    base = {
        "offered_rate_req_s": rate,
        "num_requests_submitted": num_requests,
        "warmup_requests": warmup_requests,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "quantization": req.quantization,
        "kvcache_dtype": req.kvcache_dtype,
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
            max_model_len=int(cfg["max_model_len"]),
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
                requested_attention_backend=engine_kwargs["attention_backend"],
                requested_operator_backend=engine_kwargs["operator_backend"],
            )
        )
    except RuntimeError as e:
        return {"cell": {**base, "status": f"engine_failed:{e!r}"[:300]}}

    kv_blocks = llm.config.num_kvcache_blocks
    capacity = {
        "kv_blocks": kv_blocks,
        "kv_tokens_capacity": kv_blocks * llm.config.kvcache_block_size,
        "max_num_batched_tokens": llm.config.max_num_batched_tokens,
        "max_num_seqs": llm.config.max_num_seqs,
        "max_model_len": llm.config.max_model_len,
        **budget_cell(llm, budget_probe),
    }

    def params_factory(n: int):
        return SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=n)

    try:
        # 与闭环入口同因：Triton autotune 的首次配置扫描约两秒，落在任何一个 token
        # 间隔里都会把该格的延迟抬高一个数量级，必须在计时之前把各 M 走完。
        warmup_shapes(llm, params_factory, prompt_tokens, min(llm.config.max_num_seqs, 16))
    except errors as e:
        return {"cell": {**base, **capacity, "status": f"warmup_failed:{e!r}"[:300]}}

    prompts = _make_prompts(seed, 0, num_requests, prompt_tokens)
    params = [params_factory(output_tokens) for _ in range(num_requests)]
    arrivals = poisson_arrivals(rate, num_requests, seed)
    try:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        _clear_prefix_cache_metadata(llm)
        with _ServingProbe(llm) as probe:
            run = run_open_loop(llm, prompts, params, arrivals)
        torch.cuda.synchronize()
    except errors as e:
        manager = llm.scheduler.block_manager
        return {
            "cell": {
                **base,
                **capacity,
                "status": (
                    f"run_failed:{e!r} (free_blocks={len(manager.free_block_ids)}, "
                    f"used_blocks={len(manager.used_block_ids)})"
                )[:300],
            }
        }

    records = run.request_records()
    steady = steady_records(records, warmup_requests=warmup_requests)
    window = steady_window(steady)
    ttfts = [r["ttft_s"] for r in steady if isinstance(r.get("ttft_s"), (int, float))]
    tpots = [r["tpot_mean_s"] for r in steady if isinstance(r.get("tpot_mean_s"), (int, float))]
    output_tokens_total = sum(r.get("num_output_tokens", 0) for r in records)
    cell = {
        **base,
        **capacity,
        **probe.to_json(),
        "status": "ok",
        "wall_s": run.wall_s,
        "num_steps": run.num_steps,
        "achieved_rate_req_s": num_requests / run.wall_s if run.wall_s > 0 else None,
        "output_tok_s": output_tokens_total / run.wall_s if run.wall_s > 0 else None,
        "max_admission_delay_s": max(run.admission_delays_s) if run.admission_delays_s else None,
        "max_step_s": run.max_step_s,
        "ttft_p50_s": percentile(ttfts, 50),
        "ttft_p95_s": percentile(ttfts, 95),
        "ttft_p99_s": percentile(ttfts, 99),
        "tpot_p50_s": percentile(tpots, 50),
        "tpot_p99_s": percentile(tpots, 99),
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
        "request_records": records,
    }
    cell["ttft_trend_ratio"] = ttft_trend_ratio(steady)
    cell.update(window)
    cell.update(slo_attainment(steady, ttft_ms=float(cfg["slo_ttft_ms"]), tpot_ms=float(cfg["slo_tpot_ms"])))
    steady_duration = cell["steady_duration_s"]
    if isinstance(steady_duration, (int, float)) and steady_duration > 0:
        cell["request_goodput_req_s"] = cell["num_ok"] / steady_duration
        cell["steady_output_tok_s"] = cell["steady_output_tokens"] / steady_duration
    else:
        cell["request_goodput_req_s"] = None
        cell["steady_output_tok_s"] = None
    cell.update(
        _utilization_fields(cell, kv_blocks=kv_blocks, max_num_batched_tokens=llm.config.max_num_batched_tokens)
    )
    return {"cell": cell}


# --- 父进程 CLI ----------------------------------------------------------------


def parse_float_list(text: str, *, name: str) -> list[float]:
    """解析逗号分隔正浮点列表；重复值直接拒绝，避免同一格覆盖结果。"""
    try:
        values = [float(item) for item in text.split(",") if item]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{name} 必须是逗号分隔数字：{text!r}") from exc
    if not values or any(value <= 0 or not math.isfinite(value) for value in values):
        raise argparse.ArgumentTypeError(f"{name} 必须是非空正数列表：{text!r}")
    if len(set(values)) != len(values):
        raise argparse.ArgumentTypeError(f"{name} 不能包含重复值：{values!r}")
    return values


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=None, help="checkpoint 或 compressed-tensors 产物路径")
    parser.add_argument("--quantization", default="none")
    parser.add_argument("--kvcache-dtype", default="fp16")
    parser.add_argument("--attention-backend", default="triton")
    parser.add_argument("--operator-backend", default="cutlass")
    parser.add_argument(
        "--stage",
        action="append",
        default=None,
        metavar="标签:key=value,...",
        help="消融阶梯的一级，可重复；键与 bench_serving 的 --stage 完全相同",
    )
    parser.add_argument("--rates", default="1,2,4,8", help="到达率阶梯（req/s），逗号分隔")
    parser.add_argument("--num-requests", type=int, default=256, help="每个到达率提交的请求总数")
    parser.add_argument(
        "--warmup-requests",
        type=int,
        default=32,
        help="按到达顺序裁掉的爬坡请求数，不参与分位数与达成率统计",
    )
    parser.add_argument("--workload", default=None, choices=tuple(_WORKLOADS))
    parser.add_argument("--prompt-tokens", type=int, default=None)
    parser.add_argument("--output-tokens", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--max-num-seqs", type=int, default=_DEFAULT_MAX_NUM_SEQS)
    parser.add_argument("--max-num-batched-tokens", type=int, default=_DEFAULT_MAX_NUM_BATCHED_TOKENS)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--kvcache-block-size", type=int, default=16)
    parser.add_argument("--enforce-eager", default="1")
    parser.add_argument("--kv-eviction-min-retained-tokens", type=int, default=None)
    parser.add_argument("--kv-eviction-strategy", default="score")
    parser.add_argument("--kv-eviction-recent-window", type=int, default=32)
    parser.add_argument("--slo-ttft-ms", type=float, default=_DEFAULT_SLO_TTFT_MS)
    parser.add_argument("--slo-tpot-ms", type=float, default=_DEFAULT_SLO_TPOT_MS)
    parser.add_argument(
        "--attainment-target",
        type=float,
        default=0.99,
        help="判定该到达率通过所需的逐请求 SLO 达成率，默认 0.99（MLPerf server 场景口径）",
    )
    parser.add_argument("--json", default=None, help="结果 JSON 路径（同时写 manifest）")
    parser.add_argument("--from-json", default=None, help="只渲染已有 JSON，不跑实验")
    return parser


def _stage_from_args(args: argparse.Namespace) -> StageSpec:
    return StageSpec(
        label="default",
        model=args.model,
        quantization=args.quantization,
        kvcache_dtype=args.kvcache_dtype,
        attention_backend=args.attention_backend,
        operator_backend=args.operator_backend,
        kv_eviction_min_retained_tokens=args.kv_eviction_min_retained_tokens,
        kv_eviction_strategy=args.kv_eviction_strategy,
        kv_eviction_recent_window=args.kv_eviction_recent_window,
    )


def _run_rows(args: argparse.Namespace, rates: Sequence[float], stage: StageSpec) -> list[dict[str, Any]]:
    from tests.benchmarks.subprocess_quant import WorkerRequest, run_worker

    quantization = None if stage.quantization == "none" else stage.quantization
    engine_kwargs = _engine_kwargs_for_stage(stage)
    max_model_len = args.max_model_len or (args.prompt_tokens + args.output_tokens + args.kvcache_block_size)
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as droot:
        for index, rate in enumerate(rates):
            cfg = {
                "offered_rate_req_s": rate,
                "num_requests": args.num_requests,
                "warmup_requests": args.warmup_requests,
                "prompt_tokens": args.prompt_tokens,
                "output_tokens": args.output_tokens,
                "seed": args.seed,
                "gpu_memory_utilization": args.gpu_memory_utilization,
                "max_num_seqs": args.max_num_seqs,
                "max_num_batched_tokens": args.max_num_batched_tokens,
                "max_model_len": max_model_len,
                "kvcache_block_size": args.kvcache_block_size,
                "enforce_eager": args.enforce_eager == "1",
                "slo_ttft_ms": args.slo_ttft_ms,
                "slo_tpot_ms": args.slo_tpot_ms,
                "engine_kwargs": engine_kwargs,
            }
            req = WorkerRequest("goodput_cell", stage.model, quantization, cfg, kvcache_dtype=stage.kvcache_dtype)
            try:
                cell = run_worker(req, os.path.join(droot, f"r{index}"))["cell"]
            except RuntimeError as e:
                cell = {"offered_rate_req_s": rate, "status": _worker_failure_status(e)}
            rows.append(cell)
            print(
                f"# [{stage.label}] rate={rate}: {cell.get('status')} "
                f"attainment={cell.get('attainment')} achieved={cell.get('achieved_rate_req_s')}",
                flush=True,
            )
    return rows


def render_payload(payload: Any, *, ttft_ms: float, tpot_ms: float, attainment_target: float) -> str:
    stages = payload["stages"] if isinstance(payload, dict) and "stages" in payload else None
    if stages is None:
        rows = payload if isinstance(payload, list) else payload.get("rows", [])
        return format_goodput_table(rows, ttft_ms=ttft_ms, tpot_ms=tpot_ms) + format_goodput_summary(
            rows, attainment_target=attainment_target
        )
    parts = []
    for entry in stages:
        rows = entry.get("rows", [])
        parts.append(f"\n# === stage {entry.get('label', '?')} ===")
        parts.append(format_goodput_table(rows, ttft_ms=ttft_ms, tpot_ms=tpot_ms))
        parts.append(format_goodput_summary(rows, attainment_target=attainment_target))
    return "\n".join(parts)


def main(argv: Sequence[str] | None = None) -> int:
    from tests.benchmarks.protocol import fingerprint_dataset, write_result_document

    args = _parser().parse_args(argv)
    render_kwargs = {
        "ttft_ms": args.slo_ttft_ms,
        "tpot_ms": args.slo_tpot_ms,
        "attainment_target": args.attainment_target,
    }
    if args.from_json:
        print(render_payload(json.loads(Path(args.from_json).read_text(encoding="utf-8")), **render_kwargs))
        return 0
    if not args.model:
        raise SystemExit("真实运行必须提供 --model；--from-json 渲染模式不需要")
    if not 0 < args.attainment_target <= 1:
        raise SystemExit("--attainment-target 必须落在 (0, 1]")
    if args.warmup_requests < 0 or args.warmup_requests >= args.num_requests:
        raise SystemExit("--warmup-requests 必须 >=0 且小于 --num-requests")

    args.workload_label, args.prompt_tokens, args.output_tokens = resolve_workload(args)
    rates = parse_float_list(args.rates, name="rates")
    default_stage = _stage_from_args(args)
    stages = [parse_stage_spec(text, default_stage) for text in args.stage] if args.stage else [default_stage]
    labels = [stage.label for stage in stages]
    if len(set(labels)) != len(labels):
        raise SystemExit(f"--stage 标签必须互不相同：{labels}")

    staged = [(stage, _run_rows(args, rates, stage)) for stage in stages]
    payload: Any = {"stages": [{"label": s.label, "spec": s.to_json(), "rows": rows} for s, rows in staged]}
    print(render_payload(payload, **render_kwargs))

    if args.json:
        from tests.benchmarks.protocol import artifact_lineage

        config = {
            "benchmark": "bench_goodput",
            "stages": [{**stage.to_json(), "lineage": artifact_lineage(stage.model)} for stage in stages],
            "rates_req_s": rates,
            "num_requests": args.num_requests,
            "warmup_requests": args.warmup_requests,
            "workload": args.workload_label,
            "prompt_tokens": args.prompt_tokens,
            "output_tokens": args.output_tokens,
            "seed": args.seed,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "max_num_seqs": args.max_num_seqs,
            "max_num_batched_tokens": args.max_num_batched_tokens,
            "max_model_len": args.max_model_len or (args.prompt_tokens + args.output_tokens + args.kvcache_block_size),
            "kvcache_block_size": args.kvcache_block_size,
            "enforce_eager": args.enforce_eager == "1",
            "slo_ttft_ms": args.slo_ttft_ms,
            "slo_tpot_ms": args.slo_tpot_ms,
            "attainment_target": args.attainment_target,
        }
        dataset_fingerprint = fingerprint_dataset(
            [
                {
                    "kind": "synthetic_openloop",
                    "stage": stage.label,
                    "seed": args.seed,
                    "rate": rate,
                    "num_requests": args.num_requests,
                    "prompt_tokens": args.prompt_tokens,
                    "output_tokens": args.output_tokens,
                }
                for stage in stages
                for rate in rates
            ]
        )
        result, manifest = write_result_document(
            args.json,
            payload,
            config=config,
            artifact_path=None,
            dataset_fingerprint=dataset_fingerprint,
            warmup=args.warmup_requests,
            repeats=1,
        )
        print(f"# 结果 {result}")
        print(f"# manifest {manifest}")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(_REPO_ROOT))
    raise SystemExit(main())
