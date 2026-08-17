"""Prefix Cache 替换策略的端到端评测：命中捕获率、重复 prefill 量与 TTFT。

自变量是 **cache pressure**（前缀工作集块数 / 可用 KV 块数），不是并发。靠拉高并发
制造压力会同时触发 `Scheduler.preempt`，测到的就成了 active memory pressure 而不是
prefix replacement——`preemptions` 显著非零的格一律判废，不得照报。

`num_kvcache_blocks` 由 ModelRunner 按实测显存无条件覆盖 config 值，所以块池不能从
配置直接缩小：必须先建引擎读回真实块数，再据此生成目标 pressure 的 trace。父进程为此
先跑一次 capacity 探针。

因果链最短的指标是 `lost_reuse_tokens`：

    EvictionPolicy → LostReuseTokens → 额外 prefill token → TTFT

只报命中率无法区分「天生第一次出现、永远不可能命中」和「本可命中却被淘汰」，所以每格
都带 `tests.benchmarks.prefix_trace.oracle_reuse_tokens` 的离线对照。

第一版性能表固定 `kv_eviction_budget_tokens=None` 且 `speculative=False`：active
eviction 有损且改变有效 context，会让 prefix miss 与 KV 删除无法归因；而前缀命中会
禁用该序列的 EAGLE-3 投机（`scheduler.py`），命中率一变就会连带改变投机吞吐。

每个 (policy, workload, pressure) 单起一个进程，与 `bench_serving` / `bench_goodput`
同因：引擎的全局 process group、固定 shm 与随环境变化的 KV 池。
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

# 直接以脚本方式运行时（python tests/benchmarks/bench_prefix_cache.py）仓库根不在
# sys.path 上，必须在 import 之前补进去；pytest 导入时这一步是幂等的空操作。
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests.benchmarks.bench_goodput import (
    _MAX_ADMISSION_DELAY_STEPS,
    slo_attainment,
    steady_records,
    ttft_trend_ratio,
)
from tests.benchmarks.bench_serving import (
    _CELL_ERRORS,
    _DEFAULT_MAX_NUM_BATCHED_TOKENS,
    _DEFAULT_MAX_NUM_SEQS,
    _DEFAULT_SLO_TPOT_MS,
    _DEFAULT_SLO_TTFT_MS,
    _cell,
    _ServingProbe,
    _worker_failure_status,
)
from tests.benchmarks.prefix_trace import TRACE_KINDS, TraceSpec, build_trace, oracle_reuse_tokens

POLICIES = ("legacy", "lru", "arc")
# 逐格对比的 (baseline, candidate) 对；Gate 2 只判 _GATE2_CANDIDATE 那一对。
# legacy → lru 量的是「纯空块优先」这条规则，lru → arc 才是策略本身的价值。
_COMPARISONS = (("legacy", "lru"), ("lru", "arc"))
_GATE2_CANDIDATE = "arc"
DEFAULT_PRESSURES = (0.5, 1.0, 2.0, 4.0)
# preemption 判废阈值：开环里偶发一两次抢占不致命，但成规模就说明这一格测的是
# active memory pressure 而不是 prefix replacement。
_MAX_PREEMPTION_RATIO = 0.02


# --- 纯函数 --------------------------------------------------------------------


def hit_capture(actual_hits: Sequence[int], oracle_hits: Sequence[int]) -> dict[str, Any]:
    """把逐请求的实际命中与 oracle 可复用量汇总成捕获率与损失量。

    `lost_reuse_tokens` 是「因淘汰导致的重复 prefill token 数」：oracle 说本可复用、
    实际却没命中的那部分。它比 hit ratio 更接近因果链的起点。
    """
    if len(actual_hits) != len(oracle_hits):
        raise ValueError(f"命中样本数 {len(actual_hits)} 与 oracle {len(oracle_hits)} 不一致")
    total_actual = sum(actual_hits)
    total_oracle = sum(oracle_hits)
    # 实际命中不可能超过 oracle（无限大 cache 是上界）；超了说明 oracle 与引擎语义脱节
    lost = sum(max(0, o - a) for a, o in zip(actual_hits, oracle_hits))
    return {
        "prefix_hit_tokens": total_actual,
        "oracle_reuse_tokens": total_oracle,
        "hit_capture_ratio": (total_actual / total_oracle) if total_oracle else None,
        "lost_reuse_tokens": lost,
        "hits_above_oracle_tokens": sum(max(0, a - o) for a, o in zip(actual_hits, oracle_hits)),
    }


def cell_is_valid(row: Mapping[str, Any]) -> tuple[bool, str]:
    """该格是否可参与策略比较。

    三种失效：抢占把实验变成 active KV 压力测量；oracle 与引擎语义脱节；驱动线程
    跟不上设定的到达密度——最后一种在高 pressure 档尤其要命，因为到达被拖慢等于
    **实际压力低于标称值**，会把捕获率读高。判据沿用 `bench_goodput.load_is_valid`
    的口径：等一个 step 边界是迭代级调度的固有行为，超过单步最长墙钟数倍才算失效。
    """
    if row.get("status") != "ok":
        return False, str(row.get("status"))
    submitted = row.get("num_requests_submitted") or 0
    preemptions = row.get("preemptions") or 0
    if submitted and preemptions > _MAX_PREEMPTION_RATIO * submitted:
        return False, "active_memory_pressure"
    if row.get("hits_above_oracle_tokens"):
        return False, "oracle_mismatch"
    max_delay, max_step = row.get("max_admission_delay_s"), row.get("max_step_s")
    if (
        isinstance(max_delay, (int, float))
        and isinstance(max_step, (int, float))
        and max_step > 0
        and max_delay > _MAX_ADMISSION_DELAY_STEPS * max_step
    ):
        return False, "driver_cannot_keep_up"
    return True, ""


def compare_policies(rows: Sequence[Mapping[str, Any]], *, baseline: str, candidate: str) -> list[dict[str, Any]]:
    """按 (workload, pressure) 对齐两档策略，给出 Gate 2 需要的逐格对比。"""

    def key(row):
        return (row.get("workload"), row.get("pressure"))

    base_rows = {key(r): r for r in rows if r.get("policy") == baseline}
    cand_rows = {key(r): r for r in rows if r.get("policy") == candidate}
    out = []
    for k in sorted(set(base_rows) & set(cand_rows), key=lambda x: (str(x[0]), x[1])):
        b, c = base_rows[k], cand_rows[k]
        b_ok, b_why = cell_is_valid(b)
        c_ok, c_why = cell_is_valid(c)
        entry = {
            "workload": k[0],
            "pressure": k[1],
            "valid": b_ok and c_ok,
            "invalid_reason": b_why or c_why,
            "baseline_capture": b.get("hit_capture_ratio"),
            "candidate_capture": c.get("hit_capture_ratio"),
            "baseline_lost_tokens": b.get("lost_reuse_tokens"),
            "candidate_lost_tokens": c.get("lost_reuse_tokens"),
            "baseline_ttft_p50_s": b.get("ttft_p50_s"),
            "candidate_ttft_p50_s": c.get("ttft_p50_s"),
        }
        lost_b, lost_c = entry["baseline_lost_tokens"], entry["candidate_lost_tokens"]
        entry["lost_token_reduction"] = ((lost_b - lost_c) / lost_b) if lost_b else None
        ttft_b, ttft_c = entry["baseline_ttft_p50_s"], entry["candidate_ttft_p50_s"]
        entry["ttft_p50_reduction"] = (
            (ttft_b - ttft_c) / ttft_b if isinstance(ttft_b, (int, float)) and ttft_b else None
        )
        out.append(entry)
    return out


def gate2_verdict(comparison: Sequence[Mapping[str, Any]], *, min_pressure: float = 2.0) -> dict[str, Any]:
    """Gate 2 判定：scan + 高 pressure 下候选策略是否稳定优于 LRU。

    「稳定」定义为：所有参与判定的格都不劣化（重复 prefill 量不增加），且至少有一格
    有实质改善。负结果是合法工程结果——判不过就写清楚边界并停在 Stage 4。
    """
    cells = [
        c
        for c in comparison
        if c.get("valid") and c.get("workload") == "scan" and (c.get("pressure") or 0) >= min_pressure
    ]
    if not cells:
        return {"passed": False, "reason": "no_valid_scan_high_pressure_cell", "cells": 0}
    reductions = [c["lost_token_reduction"] for c in cells if c.get("lost_token_reduction") is not None]
    if not reductions:
        return {"passed": False, "reason": "baseline_had_no_lost_reuse", "cells": len(cells)}
    return {
        "passed": min(reductions) >= 0.0 and max(reductions) > 0.0,
        "reason": "",
        "cells": len(cells),
        "min_lost_token_reduction": min(reductions),
        "max_lost_token_reduction": max(reductions),
        "median_lost_token_reduction": statistics.median(reductions),
    }


# --- 渲染 ----------------------------------------------------------------------


def format_table(rows: Sequence[Mapping[str, Any]]) -> str:
    lines = [
        "",
        (
            "| workload | pressure | policy | 有效 | 请求数 | KV块 | 工作集块 | 命中tok | oracle tok "
            "| 捕获率 | 丢失tok | TTFT p50(ms) | TTFT p99(ms) | out tok/s | 抢占 | 重算prefill |"
        ),
        "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in sorted(rows, key=lambda r: (str(r.get("workload")), r.get("pressure") or 0, str(r.get("policy")))):
        valid, why = cell_is_valid(row)
        lines.append(
            f"| {row.get('workload')} | {row.get('pressure')} | `{row.get('policy')}` "
            f"| {'是' if valid else '否:' + why} "
            f"| {_cell(row.get('num_requests_submitted'), '{:.0f}')} "
            f"| {_cell(row.get('kv_blocks'), '{:.0f}')} "
            f"| {_cell(row.get('working_set_blocks'), '{:.0f}')} "
            f"| {_cell(row.get('prefix_hit_tokens'), '{:.0f}')} "
            f"| {_cell(row.get('oracle_reuse_tokens'), '{:.0f}')} "
            f"| {_cell(row.get('hit_capture_ratio'), '{:.1%}')} "
            f"| {_cell(row.get('lost_reuse_tokens'), '{:.0f}')} "
            f"| {_cell(row.get('ttft_p50_s'), '{:.1f}', 1000)} "
            f"| {_cell(row.get('ttft_p99_s'), '{:.1f}', 1000)} "
            f"| {_cell(row.get('output_tok_s'), '{:.1f}')} "
            f"| {_cell(row.get('preemptions'), '{:.0f}')} "
            f"| {_cell(row.get('recomputed_prefill_tokens'), '{:.0f}')} |"
        )
    lines.append(
        f"\n判废规则：`active_memory_pressure` 表示抢占数超过提交请求数的 "
        f"{_MAX_PREEMPTION_RATIO:.0%}，该格测到的是 active KV 压力而不是 prefix 淘汰；"
        "`oracle_mismatch` 表示实际命中超过了无限大 cache 的上界，说明 oracle 与引擎语义脱节，"
        "必须先修 oracle 再看数；`driver_cannot_keep_up` 表示最大入场延迟超过单步最长墙钟的 "
        f"{_MAX_ADMISSION_DELAY_STEPS:g} 倍，实际压力低于标称值，捕获率会被读高。"
    )
    return "\n".join(lines)


def format_comparison(
    comparison: Sequence[Mapping[str, Any]],
    *,
    title: str,
    baseline: str,
    candidate: str,
    verdict: Mapping[str, Any] | None = None,
) -> str:
    """渲染一张两档策略的逐格对比表。

    列名随 baseline/candidate 变；Gate 2 的判词只在传了 verdict 时出现，避免复用
    这张表做别的对比时渲染出一句无关的 Gate 2 结论。
    """
    lines = ["", f"## {title}", ""]
    lines.append(
        f"| workload | pressure | 有效 | {baseline} 捕获率 | {candidate} 捕获率 "
        f"| {baseline} 丢失tok | {candidate} 丢失tok | 丢失量降幅 | TTFT p50 降幅 |"
    )
    lines.append("| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for entry in comparison:
        lines.append(
            f"| {entry['workload']} | {entry['pressure']} "
            f"| {'是' if entry['valid'] else '否:' + str(entry['invalid_reason'])} "
            f"| {_cell(entry['baseline_capture'], '{:.1%}')} "
            f"| {_cell(entry['candidate_capture'], '{:.1%}')} "
            f"| {_cell(entry['baseline_lost_tokens'], '{:.0f}')} "
            f"| {_cell(entry['candidate_lost_tokens'], '{:.0f}')} "
            f"| {_cell(entry['lost_token_reduction'], '{:+.1%}')} "
            f"| {_cell(entry['ttft_p50_reduction'], '{:+.1%}')} |"
        )
    if verdict is None:
        return "\n".join(lines)
    if verdict.get("passed"):
        lines.append(
            f"\n**Gate 2 通过**：scan + pressure≥2 的 {verdict['cells']} 格里，重复 prefill 量"
            f"降幅中位数 {verdict['median_lost_token_reduction']:+.1%}，无一格劣化。可以进入 Stage 5。"
        )
    else:
        lines.append(
            f"\n**Gate 2 未通过**（{verdict.get('reason') or '存在劣化或无实质改善'}）。"
            "按计划先查三件事：trace 是否真造出了 cache contention、策略机制指标"
            "（ghost 命中、分区占用）是否在动、oracle 是否算对。查完仍无改善即记为负结果。"
        )
    return "\n".join(lines)


# --- 子进程 op ----------------------------------------------------------------


class _PolicyDecisionProbe:
    """包裹 `pop_victim` 测淘汰决策自身的耗时；默认关闭。

    热路径上加 `perf_counter` 会污染被测对象本身，所以只在显式开启时挂钩，
    且策略自身的常驻计数器与它无关（那些是无条件累加的廉价计数）。
    """

    def __init__(self, engine, enabled: bool):
        self.samples_us: list[float] = []
        self._queue = engine.scheduler.block_manager.free_block_ids if enabled else None
        self._original = None

    def __enter__(self):
        if self._queue is None:
            return self
        from time import perf_counter

        self._original = self._queue.pop_victim

        def pop_victim(_original=self._original):
            start = perf_counter()
            block_id = _original()
            self.samples_us.append((perf_counter() - start) * 1e6)
            return block_id

        self._queue.pop_victim = pop_victim
        return self

    def __exit__(self, *exc):
        if self._original is not None:
            self._queue.pop_victim = self._original


def op_prefix_cache_capacity(req) -> dict:
    """子进程：只建一次引擎，回报真实 KV 块数，供父进程换算 pressure。"""
    from myvllm import LLM

    cfg = req.config
    llm = LLM(req.model_path, quantization=req.quantization, kvcache_dtype=req.kvcache_dtype, **cfg["engine_kwargs"])
    return {
        "capacity": {
            "kv_blocks": llm.config.num_kvcache_blocks,
            "kvcache_block_size": llm.config.kvcache_block_size,
            "max_model_len": llm.config.max_model_len,
        }
    }


def op_prefix_cache_cell(req) -> dict:
    """子进程：一个 (policy, workload, pressure) 格。"""
    import torch

    from myvllm import LLM, SamplingParams
    from tests.benchmarks.steploop import percentile, run_open_loop, warmup_shapes

    cfg = req.config
    policy = cfg["policy"]
    workload = cfg["workload"]
    pressure = float(cfg["pressure"])
    seed = int(cfg["seed"])
    output_tokens = int(cfg["output_tokens"])
    block_size = int(cfg["kvcache_block_size"])
    errors = (torch.cuda.OutOfMemoryError,) + _CELL_ERRORS

    base = {
        "policy": policy,
        "workload": workload,
        "pressure": pressure,
        "output_tokens": output_tokens,
        "seed": seed,
        "quantization": req.quantization,
        "kvcache_dtype": req.kvcache_dtype,
    }
    engine_kwargs = dict(cfg["engine_kwargs"])
    engine_kwargs["prefix_cache_eviction_policy"] = policy

    try:
        llm = LLM(req.model_path, quantization=req.quantization, kvcache_dtype=req.kvcache_dtype, **engine_kwargs)
    except errors as e:
        return {"cell": {**base, "status": f"engine_failed:{e!r}"[:300]}}

    kv_blocks = llm.config.num_kvcache_blocks
    spec = TraceSpec(kind=workload, block_size=block_size, **cfg["trace_spec"])
    requests = build_trace(spec, target_working_set_blocks=max(1, round(pressure * kv_blocks)), seed=seed)
    prompts = [list(r.prompt) for r in requests]
    arrivals = [r.arrival_s for r in requests]
    oracle = oracle_reuse_tokens(requests, block_size)

    from tests.benchmarks.prefix_trace import working_set_blocks

    capacity = {
        "kv_blocks": kv_blocks,
        "kv_tokens_capacity": kv_blocks * block_size,
        "working_set_blocks": working_set_blocks(requests, block_size),
        "num_requests_submitted": len(requests),
        "max_prompt_tokens": max(len(p) for p in prompts),
    }

    def params_factory(n: int):
        return SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=n)

    try:
        warmup_shapes(llm, params_factory, capacity["max_prompt_tokens"], min(llm.config.max_num_seqs, 8))
        # warmup 自己会写 prefix cache，必须清干净再计时，否则第一批请求会命中 warmup 的块
        llm.scheduler.block_manager.reset_prefix_cache()
    except errors as e:
        return {"cell": {**base, **capacity, "status": f"warmup_failed:{e!r}"[:300]}}

    params = [params_factory(output_tokens) for _ in prompts]
    probes: list = []
    try:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        with _ServingProbe(llm) as serving_probe, _PolicyDecisionProbe(llm, bool(cfg.get("probe_decisions"))) as dp:
            run = run_open_loop(llm, prompts, params, arrivals, probe_out=probes)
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

    hit_probe = probes[0]
    records = run.request_records()
    policy_stats = llm.scheduler.block_manager.free_block_ids.stats()
    # 按到达顺序对齐 oracle：run_open_loop 的 seqs 顺序即到达升序，与 requests 一致
    actual = [hit_probe.hits.get(r["seq_id"], 0) for r in records]
    # 逐家族 / 逐阶段命中：records 与 requests 同为到达升序，可按下标对齐。
    # family 是 trace 侧的构造标签，引擎看不到，只用于解释结果。
    hits_by_family: dict[str, int] = {}
    hits_by_phase: dict[str, dict[str, int]] = {"phase1": {}, "phase2": {}}
    for request, record in zip(requests, records):
        hit = hit_probe.hits.get(record["seq_id"], 0)
        hits_by_family[request.family] = hits_by_family.get(request.family, 0) + hit
        bucket = hits_by_phase["phase2" if request.phase == 1 else "phase1"]
        bucket[request.family] = bucket.get(request.family, 0) + hit

    steady = steady_records(records, warmup_requests=int(cfg["warmup_requests"]))
    ttfts = [r["ttft_s"] for r in steady if isinstance(r.get("ttft_s"), (int, float))]
    tpots = [r["tpot_mean_s"] for r in steady if isinstance(r.get("tpot_mean_s"), (int, float))]
    output_total = sum(r.get("num_output_tokens", 0) for r in records)
    cell = {
        **base,
        **capacity,
        **serving_probe.to_json(),
        **hit_capture(actual, oracle),
        "status": "ok",
        "wall_s": run.wall_s,
        "num_steps": run.num_steps,
        "output_tok_s": output_total / run.wall_s if run.wall_s > 0 else None,
        "ttft_p50_s": percentile(ttfts, 50),
        "ttft_p95_s": percentile(ttfts, 95),
        "ttft_p99_s": percentile(ttfts, 99),
        "tpot_p50_s": percentile(tpots, 50),
        "tpot_p99_s": percentile(tpots, 99),
        "max_admission_delay_s": max(run.admission_delays_s) if run.admission_delays_s else None,
        "max_step_s": run.max_step_s,
        "ttft_trend_ratio": ttft_trend_ratio(steady),
        "hit_tokens_by_family": hits_by_family,
        "hit_tokens_by_family_by_phase": hits_by_phase,
        "policy_stats": policy_stats,
        "policy_decision_p50_us": percentile(dp.samples_us, 50),
        "policy_decision_p99_us": percentile(dp.samples_us, 99),
        "num_policy_decisions": len(dp.samples_us),
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
        "request_records": records,
    }
    cell.update(slo_attainment(steady, ttft_ms=float(cfg["slo_ttft_ms"]), tpot_ms=float(cfg["slo_tpot_ms"])))
    return {"cell": cell}


# --- 父进程 CLI ----------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prefix Cache 替换策略端到端评测")
    parser.add_argument("--model", default=None)
    parser.add_argument("--quantization", default="none")
    parser.add_argument("--kvcache-dtype", default="fp16")
    parser.add_argument("--attention-backend", default=None)
    parser.add_argument("--operator-backend", default="cutlass")
    parser.add_argument("--policies", default="lru,arc", help=f"逗号分隔，取值 {POLICIES}")
    parser.add_argument("--workloads", default="scan", help=f"逗号分隔，取值 {TRACE_KINDS}")
    parser.add_argument("--pressures", default="0.5,1,2,4", help="前缀工作集 / KV 块数")
    parser.add_argument("--output-tokens", type=int, default=16)
    parser.add_argument("--warmup-requests", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0, help="评测 trace 的种子")
    parser.add_argument("--session-turns", type=int, default=4)
    parser.add_argument("--session-base-blocks", type=int, default=8)
    parser.add_argument("--session-turn-blocks", type=int, default=4)
    parser.add_argument("--session-gap-s", type=float, default=8.0, help="同一会话相邻轮的到达间隔")
    parser.add_argument("--structural-shared-blocks", type=int, default=16)
    parser.add_argument("--structural-gap-s", type=float, default=0.5, help="同一文档组内相邻请求的到达间隔")
    parser.add_argument("--singleton-blocks", type=int, default=12)
    parser.add_argument(
        "--trace-duration-s",
        type=float,
        default=60.0,
        help="trace 的目标总时长；组间隔由它与目标工作集反推，使 pressure 提高的是到达密度而不是时长",
    )
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--max-num-seqs", type=int, default=_DEFAULT_MAX_NUM_SEQS)
    parser.add_argument("--max-num-batched-tokens", type=int, default=_DEFAULT_MAX_NUM_BATCHED_TOKENS)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--kvcache-block-size", type=int, default=16)
    parser.add_argument("--enforce-eager", default="1")
    parser.add_argument("--probe-decisions", default="0", help="1 时测淘汰决策耗时（会轻微污染热路径）")
    parser.add_argument("--slo-ttft-ms", type=float, default=_DEFAULT_SLO_TTFT_MS)
    parser.add_argument("--slo-tpot-ms", type=float, default=_DEFAULT_SLO_TPOT_MS)
    parser.add_argument("--json", default=None)
    parser.add_argument("--from-json", default=None)
    return parser


def _engine_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "enforce_eager": args.enforce_eager == "1",
        "tensor_parallel_size": 1,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_model_len": args.max_model_len,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "max_num_seqs": args.max_num_seqs,
        "kvcache_block_size": args.kvcache_block_size,
        "operator_backend": args.operator_backend,
        # 第一版性能表刻意隔离这两条路径，理由见模块 docstring
        "kv_eviction_budget_tokens": None,
        "speculative": False,
    }
    if args.attention_backend:
        kwargs["attention_backend"] = args.attention_backend
    return kwargs


def _parse_list(text: str, allowed: Sequence[str], *, name: str) -> list[str]:
    values = [item.strip() for item in text.split(",") if item.strip()]
    unknown = [v for v in values if v not in allowed]
    if not values or unknown:
        raise SystemExit(f"--{name} 取值必须来自 {tuple(allowed)}，非法项 {unknown}")
    if len(set(values)) != len(values):
        raise SystemExit(f"--{name} 不能重复：{values}")
    return values


def _parse_pressures(text: str) -> list[float]:
    try:
        values = [float(item) for item in text.split(",") if item]
    except ValueError as exc:
        raise SystemExit(f"--pressures 必须是逗号分隔数字：{text!r}") from exc
    if not values or any(v <= 0 for v in values) or len(set(values)) != len(values):
        raise SystemExit(f"--pressures 必须是互不相同的正数：{text!r}")
    return values


def _trace_spec_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    """trace 形状参数；与 block_size / kind 分开传，整体进 config 指纹。

    形状必须在同一次扫描的所有格之间完全一致，否则不同策略比的不是同一条 trace。
    """
    return {
        "session_turns": args.session_turns,
        "session_base_blocks": args.session_base_blocks,
        "session_turn_blocks": args.session_turn_blocks,
        "session_gap_s": args.session_gap_s,
        "structural_shared_blocks": args.structural_shared_blocks,
        "structural_gap_s": args.structural_gap_s,
        "singleton_blocks": args.singleton_blocks,
        "trace_duration_s": args.trace_duration_s,
    }


# 上一个 cell 的 TCPStore 监听端口（LLMEngine 默认 tcp://localhost:2333）在进程退出后
# 可能仍处于 TIME_WAIT。cell 越短、重建越密集越容易撞上，而这是环境噪声不是被测行为，
# 所以退避重试；重试用尽仍失败才把状态如实记进结果表。
_PORT_BUSY_MARKERS = ("EADDRINUSE", "address already in use")
_PORT_RETRY_BACKOFF_S = 10.0


def _run_cell(req, workdir: str, *, attempts: int = 3) -> dict:
    """跑一个 cell，端口占用时退避重试；其他失败原样抛出。"""
    from time import sleep

    from tests.benchmarks.subprocess_quant import run_worker

    for attempt in range(attempts):
        result = run_worker(req, f"{workdir}_a{attempt}")
        payload = result.get("cell") or result.get("capacity") or {}
        status = str(payload.get("status", ""))
        if not any(marker in status for marker in _PORT_BUSY_MARKERS):
            return result
        if attempt + 1 < attempts:
            print(f"# 端口仍被占用，{_PORT_RETRY_BACKOFF_S:g}s 后重试（第 {attempt + 2} 次）", flush=True)
            sleep(_PORT_RETRY_BACKOFF_S)
    return result


def _run_rows(args, policies, workloads, pressures) -> list[dict[str, Any]]:
    from tests.benchmarks.subprocess_quant import WorkerRequest

    quantization = None if args.quantization == "none" else args.quantization
    engine_kwargs = _engine_kwargs(args)
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as droot:
        probe_req = WorkerRequest(
            "prefix_cache_capacity",
            args.model,
            quantization,
            {"engine_kwargs": engine_kwargs},
            kvcache_dtype=args.kvcache_dtype,
        )
        capacity = _run_cell(probe_req, os.path.join(droot, "capacity"))["capacity"]
        print(f"# 实测 KV 块数 {capacity['kv_blocks']}（block_size={capacity['kvcache_block_size']}）", flush=True)

        index = 0
        for workload in workloads:
            for pressure in pressures:
                for policy in policies:
                    cfg = {
                        "policy": policy,
                        "workload": workload,
                        "pressure": pressure,
                        "seed": args.seed,
                        "output_tokens": args.output_tokens,
                        "warmup_requests": args.warmup_requests,
                        "kvcache_block_size": capacity["kvcache_block_size"],
                        "trace_spec": _trace_spec_kwargs(args),
                        "engine_kwargs": engine_kwargs,
                        "probe_decisions": args.probe_decisions == "1",
                        "slo_ttft_ms": args.slo_ttft_ms,
                        "slo_tpot_ms": args.slo_tpot_ms,
                    }
                    req = WorkerRequest(
                        "prefix_cache_cell", args.model, quantization, cfg, kvcache_dtype=args.kvcache_dtype
                    )
                    try:
                        cell = _run_cell(req, os.path.join(droot, f"c{index}"))["cell"]
                    except RuntimeError as e:
                        cell = {
                            "policy": policy,
                            "workload": workload,
                            "pressure": pressure,
                            "status": _worker_failure_status(e),
                        }
                    index += 1
                    rows.append(cell)
                    print(
                        f"# [{workload} p={pressure} {policy}] {cell.get('status')} "
                        f"capture={cell.get('hit_capture_ratio')} lost={cell.get('lost_reuse_tokens')} "
                        f"ttft_p50={cell.get('ttft_p50_s')} preempt={cell.get('preemptions')}",
                        flush=True,
                    )
    return rows


def render_payload(payload: Any) -> str:
    rows = payload["rows"] if isinstance(payload, dict) else payload
    text = format_table(rows)
    for baseline, candidate in _COMPARISONS:
        comparison = compare_policies(rows, baseline=baseline, candidate=candidate)
        if not comparison:
            continue
        # Gate 2 的判据是 scan trace；本次扫描里没有 scan 格时只出对比表不下判词，
        # 否则一条 shift-only 的运行会打印出误导性的「Gate 2 未通过」。
        has_scan = any(entry.get("workload") == "scan" for entry in comparison)
        gated = candidate == _GATE2_CANDIDATE and has_scan
        suffix = "" if has_scan else "（本次无 scan 格，不下 Gate 2 判词）"
        text += "\n" + format_comparison(
            comparison,
            title=f"{'Gate 2：' if gated else ''}{baseline} → {candidate}{suffix}",
            baseline=baseline.upper(),
            candidate=candidate.upper(),
            verdict=gate2_verdict(comparison) if gated else None,
        )
    return text


def main(argv: Sequence[str] | None = None) -> int:
    from tests.benchmarks.protocol import fingerprint_dataset, write_result_document

    args = _parser().parse_args(argv)
    if args.from_json:
        print(render_payload(json.loads(Path(args.from_json).read_text(encoding="utf-8"))))
        return 0
    if not args.model:
        raise SystemExit("真实运行必须提供 --model；--from-json 渲染模式不需要")
    policies = _parse_list(args.policies, POLICIES, name="policies")
    workloads = _parse_list(args.workloads, TRACE_KINDS, name="workloads")
    pressures = _parse_pressures(args.pressures)

    rows = _run_rows(args, policies, workloads, pressures)
    comparison = compare_policies(rows, baseline="lru", candidate=_GATE2_CANDIDATE)
    payload = {"rows": rows, "comparison": comparison, "gate2": gate2_verdict(comparison)}
    print(render_payload(payload))

    if args.json:
        from tests.benchmarks.protocol import artifact_lineage

        config = {
            "benchmark": "bench_prefix_cache",
            "model": args.model,
            "lineage": artifact_lineage(args.model),
            "quantization": args.quantization,
            "kvcache_dtype": args.kvcache_dtype,
            "policies": policies,
            "workloads": workloads,
            "pressures": pressures,
            "output_tokens": args.output_tokens,
            "warmup_requests": args.warmup_requests,
            "seed": args.seed,
            "trace_spec": _trace_spec_kwargs(args),
            "engine_kwargs": _engine_kwargs(args),
        }
        dataset_fingerprint = fingerprint_dataset(
            [
                {"kind": "synthetic_prefix_trace", "workload": w, "pressure": p, "seed": args.seed}
                for w in workloads
                for p in pressures
            ]
        )
        result, manifest = write_result_document(
            args.json, payload, config=config, dataset_fingerprint=dataset_fingerprint, repeats=1
        )
        print(f"# 结果 {result}")
        print(f"# manifest {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
