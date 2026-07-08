"""Prefix Cache 替换策略的端到端评测：命中捕获率、重复 prefill 量与 TTFT。

自变量是 **cache pressure**（前缀工作集块数 / 可用 KV 块数），不是并发。靠拉高并发
制造压力会同时触发 `Scheduler.preempt`，测到的就成了 active memory pressure 而不是
prefix replacement——`preemptions` 显著非零的格一律判废，不得照报。

`num_kvcache_blocks` 由 ModelRunner 按实测显存无条件覆盖 config 值，所以块池不能从
配置直接缩小：必须先建引擎读回真实块数，再据此生成目标 pressure 的 trace。父进程为此
先跑一次 capacity 探针。

主结果沿着一条最短的指标链报告：

    EvictionPolicy → ReuseCapture → 实测 prefill tok/req → TTFT

只报命中率无法区分「天生第一次出现、永远不可能命中」和「本可命中却被淘汰」，所以每格
都带 `tests.benchmarks.prefix_trace.oracle_reuse_tokens` 的离线对照。

性能表固定 `kv_eviction_min_retained_tokens=None` 且 `speculative=False`：active
eviction 有损且改变有效 context，会让 prefix miss 与 KV 删除无法归因；而前缀命中会
禁用该序列的 EAGLE-3 投机（`scheduler.py`），命中率一变就会连带改变投机吞吐。

每个 (workload, pressure) 单起一个进程，进程内轮转全部 policy。分进程的理由与
唯一 serving benchmark 相同（全局 process group、固定 shm）；**同一格的各
policy 必须同进程**则是另一回事：`num_kvcache_blocks` 随实测显存漂移，分进程会让同一
标称 pressure 的两档策略跑到不同的 trace 与不同的 oracle。详见 `op_prefix_cache_group`。

`measured_prefill_tokens` 直接累计 `engine.step()` 返回的 prefill token，是实测量。
无抢占时它必须等于 prompt 总量减实际命中量；对不上说明命中口径、chunked prefill
或抢占里有一处没被算进去。
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# 直接以脚本方式运行时（python tests/benchmarks/bench_prefix_cache.py）仓库根不在
# sys.path 上，必须在 import 之前补进去；pytest 导入时这一步是幂等的空操作。
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests.benchmarks.serving_common import (
    _CELL_ERRORS,
    _DEFAULT_MAX_NUM_BATCHED_TOKENS,
    _DEFAULT_MAX_NUM_SEQS,
    _cell,
    _ServingProbe,
    _worker_failure_status,
)
from tests.benchmarks.prefix_trace import (
    TRACE_KINDS,
    TraceSpec,
    build_trace,
    oracle_reuse_tokens,
    trace_fingerprint,
    working_set_blocks,
)

POLICIES = ("legacy", "lru", "arc")
# 逐格对比的 (baseline, candidate) 对。legacy → lru 量的是「纯空块优先」这条规则，
# lru → arc 才是策略本身的价值，后者是结果文档里的主对比。
_COMPARISONS = (("legacy", "lru"), ("lru", "arc"))
_HEADLINE_CANDIDATE = "arc"
DEFAULT_PRESSURES = (0.5, 1.0, 2.0, 4.0)
# preemption 判废阈值：开环里偶发一两次抢占不致命，但成规模就说明这一格测的是
# active memory pressure 而不是 prefix replacement。
_MAX_PREEMPTION_RATIO = 0.02
# 驱动自身跟不上时的判废阈值：最大入场延迟相对**单步最长墙钟**的倍数。不拿「到达
# 间隔」做分母：迭代级调度下请求本来就只能在 scheduler 迭代边界入场，单步耗时较长
# 的系统在高 pressure 档必然出现同量级的入场延迟——那是被测系统的性质，不是驱动
# 的缺陷。真正的驱动缺陷表现为延迟显著超过单步时长，取 2 倍作阈值。
_MAX_ADMISSION_DELAY_STEPS = 2.0


# --- 纯函数 --------------------------------------------------------------------


def steady_records(records: Sequence[Mapping[str, Any]], *, warmup_requests: int) -> list[Mapping[str, Any]]:
    """按到达顺序裁掉爬坡窗口，只留稳态样本，供 TTFT/TPOT 报告使用。

    按**到达顺序**裁而不是按完成顺序：完成顺序已经被延迟本身污染，用它裁会优先
    裁掉快的那些，把结论往坏的方向偏。
    """
    ordered = sorted(records, key=lambda record: record.get("arrival_offset_s", 0.0))
    return ordered[warmup_requests:]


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
        "reuse_capture_ratio": (total_actual / total_oracle) if total_oracle else None,
        "lost_reuse_tokens": lost,
        "hits_above_oracle_tokens": sum(max(0, a - o) for a, o in zip(actual_hits, oracle_hits)),
    }


def prefill_accounting(
    *,
    total_prompt_tokens: int,
    measured_prefill_tokens: int,
    prefix_hit_tokens: int,
    num_requests: int,
) -> dict[str, Any]:
    """汇总实测 prefill 主指标，并保留可证伪的记账恒等式。

    无抢占时必须满足 ``measured == total_prompt - prefix_hit``；残差记进
    ``prefill_residual_tokens``。oracle 只用于计算 reuse capture，不再重复派生
    ideal/excess prefill 指标。

    抢占会让等式变成不等式（重跑的 prompt 被再算一遍），故残差只有在
    ``preemptions == 0`` 时才是缺陷信号；判断留给调用方，本函数只如实给数。
    """
    expected = total_prompt_tokens - prefix_hit_tokens
    return {
        "total_prompt_tokens": total_prompt_tokens,
        "measured_prefill_tokens": measured_prefill_tokens,
        "prefill_tokens_per_request": (measured_prefill_tokens / num_requests) if num_requests else None,
        "prefill_residual_tokens": measured_prefill_tokens - expected,
    }


def cell_is_valid(row: Mapping[str, Any]) -> tuple[bool, str]:
    """该格是否可参与策略比较。

    三种失效：抢占把实验变成 active KV 压力测量；oracle 与引擎语义脱节；驱动线程
    跟不上设定的到达密度——最后一种在高 pressure 档尤其要命，因为到达被拖慢等于
    **实际压力低于标称值**，会把捕获率读高。判据与 serving 的 step-boundary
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
    # 无抢占时实测 prefill 必须等于「prompt 总量减命中量」。残差非零说明命中口径、
    # chunked prefill 或 step 计数里有一处没对上，此时任何 lost_reuse 结论都不可信
    residual = row.get("prefill_residual_tokens")
    if not preemptions and isinstance(residual, (int, float)) and residual:
        return False, "prefill_accounting_mismatch"
    max_delay, max_step = row.get("max_admission_delay_s"), row.get("max_step_s")
    if (
        isinstance(max_delay, (int, float))
        and isinstance(max_step, (int, float))
        and max_step > 0
        and max_delay > _MAX_ADMISSION_DELAY_STEPS * max_step
    ):
        return False, "driver_cannot_keep_up"
    return True, ""


# 两格 KV 容量允许的相对差。同进程轮转下应恒为 0；留一条窄缝是为了让跨进程或
# 跨轮次拼起来的旧结果仍能被检查，而不是被静默接受。
_MAX_CAPACITY_DRIFT = 0.01


def pairing_mismatch(baseline_row: Mapping[str, Any], candidate_row: Mapping[str, Any]) -> str:
    """两格是否真的在比同一件事；可比返回空串。

    ``(workload, pressure)`` 相同**不蕴含**可比：pressure 是标称值，trace 由
    ``(spec, target_working_set_blocks, seed)`` 决定，而 target 曾按各进程自己读到的
    ``num_kvcache_blocks`` 换算——那个数随实测显存漂移。历史数据里 scan/2× 的三档
    策略因此分别跑了 591、590、777 条请求，oracle 相差 30,720 token，捕获率却被并排
    放在同一行比较。这里把「可比」从推断改成校验。

    指纹缺失的旧结果按 ``legacy_row_without_fingerprint`` 判废，不做「没有证据即
    通过」的默认放行。
    """
    fp_b, fp_c = baseline_row.get("trace_fingerprint"), candidate_row.get("trace_fingerprint")
    if not fp_b or not fp_c:
        return "legacy_row_without_fingerprint"
    if fp_b != fp_c:
        return "trace_fingerprint_mismatch"
    for field, reason in (
        ("num_requests_submitted", "request_count_mismatch"),
        ("oracle_reuse_tokens", "oracle_tokens_mismatch"),
        ("working_set_blocks", "working_set_mismatch"),
    ):
        if baseline_row.get(field) != candidate_row.get(field):
            return reason
    kv_b, kv_c = baseline_row.get("kv_blocks"), candidate_row.get("kv_blocks")
    if (
        isinstance(kv_b, (int, float))
        and isinstance(kv_c, (int, float))
        and max(kv_b, kv_c) > 0
        and abs(kv_b - kv_c) / max(kv_b, kv_c) > _MAX_CAPACITY_DRIFT
    ):
        return "capacity_mismatch"
    return ""


def compare_policies(rows: Sequence[Mapping[str, Any]], *, baseline: str, candidate: str) -> list[dict[str, Any]]:
    """按 (workload, pressure) 对齐两档策略，给出逐格对比。

    对齐只是找出候选配对，**是否可比由 ``pairing_mismatch`` 决定**；不可比的格
    照常列出但 ``valid=False``，理由写进 ``invalid_reason``，不静默丢弃。
    """

    def key(row):
        return (row.get("workload"), row.get("pressure"))

    base_rows = {key(r): r for r in rows if r.get("policy") == baseline}
    cand_rows = {key(r): r for r in rows if r.get("policy") == candidate}
    out = []
    for k in sorted(set(base_rows) & set(cand_rows), key=lambda x: (str(x[0]), x[1])):
        b, c = base_rows[k], cand_rows[k]
        b_ok, b_why = cell_is_valid(b)
        c_ok, c_why = cell_is_valid(c)
        pairing = pairing_mismatch(b, c)
        entry = {
            "workload": k[0],
            "pressure": k[1],
            "valid": b_ok and c_ok and not pairing,
            # 配对失效排在单格失效之前：两格根本不是同一条 trace 时，单格的
            # 抢占或驱动判词只会误导读者去查一个不相干的方向
            "invalid_reason": pairing or b_why or c_why,
            "trace_fingerprint": b.get("trace_fingerprint"),
            "baseline_kv_blocks": b.get("kv_blocks"),
            "candidate_kv_blocks": c.get("kv_blocks"),
            "baseline_capture": b.get("reuse_capture_ratio"),
            "candidate_capture": c.get("reuse_capture_ratio"),
            "baseline_prefill_per_request": b.get("prefill_tokens_per_request"),
            "candidate_prefill_per_request": c.get("prefill_tokens_per_request"),
            "baseline_mean_ttft_s": b.get("mean_ttft_s"),
            "candidate_mean_ttft_s": c.get("mean_ttft_s"),
            "baseline_ttft_p50_s": b.get("ttft_p50_s"),
            "candidate_ttft_p50_s": c.get("ttft_p50_s"),
        }
        # 判定量是捕获率差（候选 − 基线，单位是可复用上界的百分点）。它在 LRU
        # 满分、候选让出一截时仍有定义，不需要再派生 lost-token 相对降幅。
        cap_b, cap_c = entry["baseline_capture"], entry["candidate_capture"]
        entry["capture_delta"] = (
            cap_c - cap_b if isinstance(cap_b, (int, float)) and isinstance(cap_c, (int, float)) else None
        )
        pf_b, pf_c = entry["baseline_prefill_per_request"], entry["candidate_prefill_per_request"]
        entry["prefill_reduction"] = (
            (pf_b - pf_c) / pf_b if isinstance(pf_b, (int, float)) and isinstance(pf_c, (int, float)) and pf_b else None
        )
        mean_b, mean_c = entry["baseline_mean_ttft_s"], entry["candidate_mean_ttft_s"]
        entry["mean_ttft_reduction"] = (
            (mean_b - mean_c) / mean_b
            if isinstance(mean_b, (int, float)) and isinstance(mean_c, (int, float)) and mean_b
            else None
        )
        ttft_b, ttft_c = entry["baseline_ttft_p50_s"], entry["candidate_ttft_p50_s"]
        entry["ttft_p50_reduction"] = (
            (ttft_b - ttft_c) / ttft_b if isinstance(ttft_b, (int, float)) and ttft_b else None
        )
        out.append(entry)
    return out


# 「实质变化」的下限。低于它的差异不足以支撑任何一侧的结论：确定性重放没有运行
# 噪声，但跨 topology 的区间会比这宽得多，单格里 1% 的差值读不出方向。
_MATERIAL_DELTA = 0.02


def classify_comparison(
    comparison: Sequence[Mapping[str, Any]], *, min_delta: float = _MATERIAL_DELTA
) -> dict[str, Any]:
    """把逐格对比归成四类，取代旧的 Gate 2 通过/不通过判定。

    单一布尔值判不了「部分 workload 获益、部分退化」这种形状，而那正是 ARC 实测出来
    的形状。压成 pass/fail 只有两个出口：宣布失败并丢掉真实收益，或者挑格凑通过。
    四分类把区间原样报出来：

    - ``robust_win``：多个有效格有实质改善且无实质退化；
    - ``observed_win`` / ``observed_regression``：只有一个有效格，只报告该点方向；
    - ``tradeoff``：两者都有——这不是失败，是「需要 workload 验证后再开」的结论；
    - ``regression``：多个有效格只有退化；
    - ``no_effect``：全部落在 ``min_delta`` 以内。

    只统计 ``valid`` 的格；配对失效或单格判废的不参与，也不被悄悄当成中性。

    判定量是 ``capture_delta``（捕获率差）；它在基线零损失时仍有定义，不会把
    「LRU 满分、候选让出一截」的退化吞掉。与 ``prefix_matrix.summarize`` 对齐。
    """
    cells = [c for c in comparison if c.get("valid") and c.get("capture_delta") is not None]
    if not cells:
        return {"verdict": "no_valid_cell", "cells": 0}
    deltas = [c["capture_delta"] for c in cells]
    wins = [c for c in cells if c["capture_delta"] >= min_delta]
    losses = [c for c in cells if c["capture_delta"] <= -min_delta]
    if wins and losses:
        verdict = "tradeoff"
    elif wins:
        # 单格只能说明该格观察到改善，不能把一个 workload/压力点叫作 robust。
        verdict = "robust_win" if len(cells) > 1 else "observed_win"
    elif losses:
        verdict = "regression" if len(cells) > 1 else "observed_regression"
    else:
        verdict = "no_effect"
    return {
        "verdict": verdict,
        "cells": len(cells),
        "min_delta": min_delta,
        "median_capture_delta": statistics.median(deltas),
        "min_capture_delta": min(deltas),
        "max_capture_delta": max(deltas),
        "wins": [(c["workload"], c["pressure"]) for c in wins],
        "losses": [(c["workload"], c["pressure"]) for c in losses],
    }


# --- 渲染 ----------------------------------------------------------------------


def format_table(rows: Sequence[Mapping[str, Any]]) -> str:
    lines = [
        "",
        "| workload | pressure | policy | 有效 | 复用捕获率 | 实测 prefill tok/req | TTFT mean(ms) | TTFT p50(ms) |",
        "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in sorted(rows, key=lambda r: (str(r.get("workload")), r.get("pressure") or 0, str(r.get("policy")))):
        valid, why = cell_is_valid(row)
        lines.append(
            f"| {row.get('workload')} | {row.get('pressure')} "
            f"| `{row.get('policy')}` "
            f"| {'是' if valid else '否:' + why} "
            f"| {_cell(row.get('reuse_capture_ratio'), '{:.1%}')} "
            f"| {_cell(row.get('prefill_tokens_per_request'), '{:.1f}')} "
            f"| {_cell(row.get('mean_ttft_s'), '{:.1f}', 1000)} "
            f"| {_cell(row.get('ttft_p50_s'), '{:.1f}', 1000)} "
            "|"
        )
    lines.append(
        f"\n判废规则：`active_memory_pressure` 表示抢占数超过提交请求数的 "
        f"{_MAX_PREEMPTION_RATIO:.0%}，该格测到的是 active KV 压力而不是 prefix 淘汰；"
        "`oracle_mismatch` 表示实际命中超过了无限大 cache 的上界，说明 oracle 与引擎语义脱节，"
        "必须先修 oracle 再看数；`driver_cannot_keep_up` 表示最大入场延迟超过单步最长墙钟的 "
        f"{_MAX_ADMISSION_DELAY_STEPS:g} 倍，实际压力低于标称值，捕获率会被读高；"
        "`prefill_accounting_mismatch` 表示无抢占却出现实测 prefill 与「prompt 总量减命中量」不符，"
        "命中口径或 step 计数有一处没对上，须先修再看数。逐格对比另有配对判词，"
        "`trace_fingerprint_mismatch` / `request_count_mismatch` / `oracle_tokens_mismatch` / "
        "`working_set_mismatch` / `capacity_mismatch` 表示两格根本不是同一条 trace 或同一个块池，"
        "`legacy_row_without_fingerprint` 表示旧结果没有指纹、无从证明可比。"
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

    列名随 baseline/candidate 变；判词只在传了 verdict 时出现，避免复用这张表做别的
    对比时渲染出一句无关的结论。
    """
    lines = ["", f"## {title}", ""]
    lines.append(
        f"| workload | pressure | 有效 | {baseline} 捕获率 | {candidate} 捕获率 | 捕获率差 "
        "| 实测 prefill tok/req 降幅 | TTFT mean 降幅 | TTFT p50 降幅 |"
    )
    lines.append("| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for entry in comparison:
        lines.append(
            f"| {entry['workload']} | {entry['pressure']} "
            f"| {'是' if entry['valid'] else '否:' + str(entry['invalid_reason'])} "
            f"| {_cell(entry['baseline_capture'], '{:.1%}')} "
            f"| {_cell(entry['candidate_capture'], '{:.1%}')} "
            f"| {_cell(entry.get('capture_delta'), '{:+.1%}')} "
            f"| {_cell(entry.get('prefill_reduction'), '{:+.1%}')} "
            f"| {_cell(entry.get('mean_ttft_reduction'), '{:+.1%}')} "
            f"| {_cell(entry['ttft_p50_reduction'], '{:+.1%}')} |"
        )
    if verdict is None:
        return "\n".join(lines)
    if verdict.get("verdict") == "no_valid_cell":
        lines.append("\n**无有效格**：全部配对失效或单格判废，本次对比不构成任何结论。")
        return "\n".join(lines)
    labels = {
        "robust_win": "稳定获益：多个有效格有实质改善且无实质退化",
        "observed_win": "单格观察到获益：尚不能判断稳健性",
        "tradeoff": "有取舍：部分 workload 获益、部分退化——结论是「需 workload 验证后再开」，不是失败",
        "regression": "退化：多个有效格只出现劣化",
        "observed_regression": "单格观察到退化：尚不能判断稳健性",
        "no_effect": "无实质差异：全部落在阈值以内",
    }
    lines.append(
        f"\n**{labels[verdict['verdict']]}**（{verdict['cells']} 格有效，实质阈值 "
        f"{verdict['min_delta']:.0%}）。捕获率差：中位数 "
        f"{verdict['median_capture_delta']:+.1%}，区间 "
        f"[{verdict['min_capture_delta']:+.1%}, {verdict['max_capture_delta']:+.1%}]。"
    )
    if verdict["wins"]:
        lines.append(f"- 获益格：{'、'.join(f'{w}/{p:g}x' for w, p in verdict['wins'])}")
    if verdict["losses"]:
        lines.append(f"- 退化格：{'、'.join(f'{w}/{p:g}x' for w, p in verdict['losses'])}")
    return "\n".join(lines)


# --- 子进程 op ----------------------------------------------------------------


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


@dataclass(slots=True)
class _OpenLoopTrace:
    """一轮按到达时刻表加压的 step 循环观测，只服务本文件的 trace 重放。

    prefix cache 评测按手工构造的 trace（`prefix_trace.build_trace`）驱动，不是
    `serving_runner` 的 duration 驱动泊松到达；两者的到达生成语义不同，因此不复用
    `serving_runner.run_open_loop_session`（其 warmup/measurement/drain 阶段划分与
    request-record schema 是为新 serving SLO 协议设计的，这里不需要也不应该引入）。
    它保留在此处是因为 prefix trace 的 arrival 与新 serving 的泊松 duration 协议
    不同；两条驱动不得为了复用而混淆统计语义。
    """

    seqs: list = None
    arrival_offsets_s: list = None
    admission_delays_s: list = None
    wall_s: float = 0.0
    num_steps: int = 0
    prefill_tokens: int = 0
    decode_tokens: int = 0
    max_step_s: float = 0.0

    def __post_init__(self):
        if self.seqs is None:
            self.seqs = []
        if self.arrival_offsets_s is None:
            self.arrival_offsets_s = []
        if self.admission_delays_s is None:
            self.admission_delays_s = []

    def request_records(self) -> list[dict]:
        return [
            {
                "seq_id": s.seq_id,
                "arrival_offset_s": arrival,
                "admission_delay_s": delay,
                "ttft_s": s.ttft_s,
                "diagnostic_interval_mean_s": s.diagnostic_interval_mean_s,
                "num_output_tokens": s.num_output_tokens,
                "num_cached_tokens": s.num_cached_tokens,
                "finish_reason": s.finish_reason,
                "end_offset_s": s.end_offset_s,
            }
            for s, arrival, delay in zip(self.seqs, self.arrival_offsets_s, self.admission_delays_s)
        ]


def _run_open_loop_trace(engine, prompts, sampling_params, arrival_offsets_s, *, clock=None, sleep=None, probe_out=None):
    """按给定到达时刻表提交请求并驱动 step 循环，返回逐请求观测。

    TTFT 的起点是**计划到达时刻**而不是实际 `add_request` 时刻，理由与
    `serving_runner.run_open_loop_session` 相同：驱动线程与 `engine.step()` 在同一
    线程里，落在某一步执行期间的到达只能等该步结束才被接纳，这段入场排队属于
    被测系统，必须留在 TTFT 里。
    """
    from time import perf_counter

    from tests.benchmarks.steploop import SeqRecorder, _PrefixHitProbe, _submit_one

    if clock is None:
        clock = perf_counter
    if not isinstance(sampling_params, list):
        sampling_params = [sampling_params] * len(prompts)
    if len(sampling_params) != len(prompts) or len(arrival_offsets_s) != len(prompts):
        raise ValueError("prompts、sampling_params 与 arrival_offsets_s 长度必须一致")
    if sleep is None:
        from time import sleep as _sleep

        sleep = _sleep

    schedule = sorted(zip(arrival_offsets_s, range(len(prompts))))
    start = clock()
    recorders: list[SeqRecorder] = []
    by_id: dict[int, SeqRecorder] = {}
    arrivals: list[float] = []
    delays: list[float] = []
    pending = 0
    num_steps = 0
    max_step_s = 0.0
    total_prefill_tokens = 0
    total_decode_tokens = 0

    with _PrefixHitProbe(engine) as probe:
        if probe_out is not None:
            probe_out.append(probe)
        while pending < len(schedule) or not engine.is_finished():
            now = clock() - start
            while pending < len(schedule) and schedule[pending][0] <= now:
                offset, index = schedule[pending]
                recorder = _submit_one(engine, prompts[index], sampling_params[index], clock)
                recorder.submit_t = start + offset
                recorder.mark_t = recorder.submit_t
                recorders.append(recorder)
                by_id[recorder.seq_id] = recorder
                arrivals.append(offset)
                delays.append(now - offset)
                pending += 1
            if engine.is_finished():
                sleep(max(0.0, schedule[pending][0] - (clock() - start)))
                continue
            step_started = clock()
            outputs, prefill_tokens, step_decode_tokens = engine.step()
            now = clock()
            num_steps += 1
            max_step_s = max(max_step_s, now - step_started)
            total_prefill_tokens += prefill_tokens
            total_decode_tokens += step_decode_tokens
            step_had_prefill = prefill_tokens > 0
            for seq_id, delta, finish in outputs:
                recorder = by_id.get(seq_id)
                if recorder is None:
                    continue
                recorder.observe(now, len(delta), contaminated=step_had_prefill)
                if finish is not None:
                    recorder.finish_reason = finish
                    recorder.end_t = now

    for seq_id, hit in probe.hits.items():
        recorder = by_id.get(seq_id)
        if recorder is not None:
            recorder.num_cached_tokens = hit

    return _OpenLoopTrace(
        seqs=[r.finalize(start, origin_t=start) for r in recorders],
        arrival_offsets_s=arrivals,
        admission_delays_s=delays,
        wall_s=clock() - start,
        num_steps=num_steps,
        prefill_tokens=total_prefill_tokens,
        decode_tokens=total_decode_tokens,
        max_step_s=max_step_s,
    )


def _policy_cell(llm, policy: str, *, requests, prompts, arrivals, oracle, base, capacity, cfg, errors) -> dict:
    """在已建好的引擎上换一档替换策略，重放同一条 trace，返回一格结果。

    换策略只需替换 ``free_block_ids``：策略对象是新建的，堆、ghost 与计数器一并
    归零。**必须先 ``reset_prefix_cache`` 再换队列**——新队列在构造时按块的 ``hash``
    区分「纯空块」与「空闲缓存块」，上一档留下的 hash 会让它把陈旧内容当成可复用的
    缓存块建进分区。
    """
    import torch

    from myvllm import SamplingParams
    from myvllm.engine.prefix_cache import make_free_block_queue
    from tests.benchmarks.steploop import percentile

    manager = llm.scheduler.block_manager
    manager.reset_prefix_cache()
    manager.free_block_ids = make_free_block_queue(policy, manager.blocks)

    params = [
        SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=int(cfg["output_tokens"])) for _ in prompts
    ]
    probes: list = []
    try:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        with _ServingProbe(llm) as serving_probe:
            run = _run_open_loop_trace(llm, prompts, params, arrivals, probe_out=probes)
        torch.cuda.synchronize()
    except errors as e:
        return {
            **base,
            **capacity,
            "status": (
                f"run_failed:{e!r} (free_blocks={len(manager.free_block_ids)}, "
                f"used_blocks={len(manager.used_block_ids)})"
            )[:300],
        }

    hit_probe = probes[0]
    records = run.request_records()
    policy_stats = manager.free_block_ids.stats()
    # 按到达顺序对齐 oracle：_run_open_loop_trace 的 seqs 顺序即到达升序，与 requests 一致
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
    diagnostic_intervals = [
        r["diagnostic_interval_mean_s"]
        for r in steady
        if isinstance(r.get("diagnostic_interval_mean_s"), (int, float))
    ]
    output_total = sum(r.get("num_output_tokens", 0) for r in records)
    capture = hit_capture(actual, oracle)
    cell = {
        **base,
        **capacity,
        **serving_probe.to_json(),
        **capture,
        **prefill_accounting(
            total_prompt_tokens=int(capacity["total_prompt_tokens"]),
            measured_prefill_tokens=run.prefill_tokens,
            prefix_hit_tokens=int(capture["prefix_hit_tokens"]),
            num_requests=len(records),
        ),
        "status": "ok",
        "wall_s": run.wall_s,
        "num_steps": run.num_steps,
        "measured_decode_tokens": run.decode_tokens,
        "output_tok_s": output_total / run.wall_s if run.wall_s > 0 else None,
        "mean_ttft_s": statistics.fmean(ttfts) if ttfts else None,
        "ttft_p50_s": percentile(ttfts, 50),
        "ttft_p95_s": percentile(ttfts, 95),
        "ttft_p99_s": percentile(ttfts, 99),
        "diagnostic_interval_p50_s": percentile(diagnostic_intervals, 50),
        "diagnostic_interval_p99_s": percentile(diagnostic_intervals, 99),
        "max_admission_delay_s": max(run.admission_delays_s) if run.admission_delays_s else None,
        "max_step_s": run.max_step_s,
        "hit_tokens_by_family": hits_by_family,
        "hit_tokens_by_family_by_phase": hits_by_phase,
        "policy_stats": policy_stats,
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
        "request_records": records,
    }
    return cell


def op_prefix_cache_group(req) -> dict:
    """子进程：一个 (workload, pressure) 下的**全部** policy，共用一个引擎与一条 trace。

    刻意不是「一格一进程」。``num_kvcache_blocks`` 由 ModelRunner 按实测显存无条件
    覆盖 config 值，进程之间会漂（一次实测扫描里出现过 1584--2120），而 trace 的目标
    工作集按块数换算，于是同一个 (workload, pressure) 的不同 policy 会跑到不同的请求
    流与不同的 oracle，逐格对比失去意义。同进程轮转让容量在物理上就是同一块 KV
    payload，不一致成为不可能；``target_working_set_blocks`` 又由父进程一次算定下发，
    整轮扫描的同一格因此拿到逐字节相同的 trace（``trace_fingerprint`` 负责证明）。

    附带效果：Triton autotune 的 warmup 收敛成全组一次且发生在任何计时之前，消除了
    「组内第一格偏慢」这个纯测量偏差。

    代价是 policy 之间存在执行顺序（分配器状态、GPU 时钟）。机制量——命中、丢失、
    实测 prefill token——是确定性的，不受顺序影响；延迟量受影响，因此 TTFT 的定量
    结论必须走独立的 AB/BA paired run，不能只读本函数一次输出的排序。
    """
    import torch

    from myvllm import LLM, SamplingParams
    from tests.benchmarks.serving_common import warmup_shapes

    cfg = req.config
    policies = list(cfg["policies"])
    workload = cfg["workload"]
    pressure = float(cfg["pressure"])
    seed = int(cfg["seed"])
    block_size = int(cfg["kvcache_block_size"])
    errors = (torch.cuda.OutOfMemoryError,) + _CELL_ERRORS

    def base_of(policy: str) -> dict:
        return {
            "policy": policy,
            "workload": workload,
            "pressure": pressure,
            "output_tokens": int(cfg["output_tokens"]),
            "seed": seed,
            "topology_seed": cfg.get("topology_seed"),
            "quantization": req.quantization,
            "kvcache_dtype": req.kvcache_dtype,
        }

    def failed(status: str, extra: dict | None = None) -> dict:
        return {"cells": [{**base_of(p), **(extra or {}), "status": status} for p in policies]}

    engine_kwargs = dict(cfg["engine_kwargs"])
    try:
        llm = LLM(req.model_path, quantization=req.quantization, kvcache_dtype=req.kvcache_dtype, **engine_kwargs)
    except errors as e:
        return failed(f"engine_failed:{e!r}"[:300])

    kv_blocks = llm.config.num_kvcache_blocks
    spec = TraceSpec(kind=workload, block_size=block_size, **cfg["trace_spec"])
    # 目标工作集由父进程按探针容量算定并下发，不用本进程的 kv_blocks——后者会漂，
    # 用它换算等于让每个进程生成自己的一条 trace
    requests = build_trace(
        spec,
        target_working_set_blocks=int(cfg["target_working_set_blocks"]),
        seed=seed,
        topology_seed=cfg.get("topology_seed"),
    )
    prompts = [list(r.prompt) for r in requests]
    arrivals = [r.arrival_s for r in requests]
    oracle = oracle_reuse_tokens(requests, block_size)
    reference_kv_blocks = int(cfg["reference_kv_blocks"])

    capacity = {
        "kv_blocks": kv_blocks,
        "reference_kv_blocks": reference_kv_blocks,
        "kv_tokens_capacity": kv_blocks * block_size,
        "working_set_blocks": working_set_blocks(requests, block_size),
        "target_working_set_blocks": int(cfg["target_working_set_blocks"]),
        "num_requests_submitted": len(requests),
        "total_prompt_tokens": sum(len(p) for p in prompts),
        "max_prompt_tokens": max(len(p) for p in prompts),
        "trace_fingerprint": trace_fingerprint(requests),
    }
    # 标称压力来自探针容量，实际压力来自本进程真实拿到的块数；两者背离多少必须
    # 可见，否则「pressure=4」这个标签会掩盖一次容量漂移
    capacity["nominal_pressure"] = pressure
    capacity["actual_pressure"] = capacity["working_set_blocks"] / kv_blocks if kv_blocks else None

    def params_factory(n: int):
        return SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=n)

    try:
        # 全组一次 warmup：autotune 的成本落在任何计时之前，各 policy 见到同一份缓存
        warmup_shapes(llm, params_factory, capacity["max_prompt_tokens"], min(llm.config.max_num_seqs, 8))
    except errors as e:
        return failed(f"warmup_failed:{e!r}"[:300], capacity)

    cells = []
    for policy in policies:
        cells.append(
            _policy_cell(
                llm,
                policy,
                requests=requests,
                prompts=prompts,
                arrivals=arrivals,
                oracle=oracle,
                base=base_of(policy),
                capacity=capacity,
                cfg=cfg,
                errors=errors,
            )
        )
    return {"cells": cells}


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
    parser.add_argument("--seed", type=int, default=0, help="token 取值的种子；不改变复用结构")
    parser.add_argument(
        "--topology-seed",
        type=int,
        default=None,
        help="组排列的种子；不给则用固定周期序列。跨多个取值才能量出结论对 workload 形状的敏感度",
    )
    parser.add_argument("--session-turns", type=int, default=4)
    parser.add_argument("--session-base-blocks", type=int, default=8)
    parser.add_argument("--session-turn-blocks", type=int, default=4)
    parser.add_argument("--session-gap-s", type=float, default=8.0, help="同一会话相邻轮的到达间隔")
    parser.add_argument("--structural-shared-blocks", type=int, default=16)
    parser.add_argument("--structural-gap-s", type=float, default=0.5, help="同一文档组内相邻请求的到达间隔")
    parser.add_argument("--singleton-blocks", type=int, default=12)
    parser.add_argument("--explicit-hot-doc-blocks", type=int, default=8)
    parser.add_argument("--explicit-hot-rounds", type=int, default=2)
    parser.add_argument(
        "--explicit-scan-multiple",
        type=float,
        default=1.0,
        help="explicit_scan 的扫描段唯一块数 / 热集合块数",
    )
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
        "kv_eviction_min_retained_tokens": None,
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
        "explicit_hot_doc_blocks": args.explicit_hot_doc_blocks,
        "explicit_hot_rounds": args.explicit_hot_rounds,
        "explicit_scan_multiple": args.explicit_scan_multiple,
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
        # 组模式下端口占用会让全部 policy 一起失败，取第一格的状态判断即可
        cells = result.get("cells") or []
        payload = cells[0] if cells else (result.get("capacity") or {})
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
                # 目标工作集在**父进程**按探针容量算定，全组共用。放在 worker 里按各自
                # 读到的 num_kvcache_blocks 换算的旧写法，会让同一格的不同策略生成不
                # 同的 trace（详见 op_prefix_cache_group）
                target_blocks = max(1, round(pressure * capacity["kv_blocks"]))
                cfg = {
                    "policies": policies,
                    "workload": workload,
                    "pressure": pressure,
                    "target_working_set_blocks": target_blocks,
                    "reference_kv_blocks": capacity["kv_blocks"],
                    "seed": args.seed,
                    "topology_seed": args.topology_seed,
                    "output_tokens": args.output_tokens,
                    "warmup_requests": args.warmup_requests,
                    "kvcache_block_size": capacity["kvcache_block_size"],
                    "trace_spec": _trace_spec_kwargs(args),
                    "engine_kwargs": engine_kwargs,
                }
                req = WorkerRequest(
                    "prefix_cache_group", args.model, quantization, cfg, kvcache_dtype=args.kvcache_dtype
                )
                try:
                    cells = _run_cell(req, os.path.join(droot, f"g{index}"))["cells"]
                except RuntimeError as e:
                    status = _worker_failure_status(e)
                    cells = [
                        {"policy": p, "workload": workload, "pressure": pressure, "status": status} for p in policies
                    ]
                index += 1
                rows.extend(cells)
                for cell in cells:
                    print(
                        f"# [{workload} p={pressure} {cell.get('policy')}] {cell.get('status')} "
                        f"trace={cell.get('trace_fingerprint')} kv={cell.get('kv_blocks')} "
                        f"reuse_capture={cell.get('reuse_capture_ratio')} "
                        f"prefill_per_request={cell.get('prefill_tokens_per_request')} "
                        f"ttft_mean={cell.get('mean_ttft_s')} ttft_p50={cell.get('ttft_p50_s')} "
                        f"preempt={cell.get('preemptions')} residual={cell.get('prefill_residual_tokens')}",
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
        # 四分类对任何 workload 组合都成立，不再像 Gate 2 那样只认 scan 格；
        # 「本次跑了哪些 workload」由表格本身说明，不需要靠标题打补丁
        text += "\n" + format_comparison(
            comparison,
            title=f"{baseline} → {candidate}",
            baseline=baseline.upper(),
            candidate=candidate.upper(),
            verdict=classify_comparison(comparison),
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
    comparison = compare_policies(rows, baseline="lru", candidate=_HEADLINE_CANDIDATE)
    payload = {"rows": rows, "comparison": comparison, "classification": classify_comparison(comparison)}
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
            "topology_seed": args.topology_seed,
            "trace_spec": _trace_spec_kwargs(args),
            "engine_kwargs": _engine_kwargs(args),
        }
        # 指纹取自真实生成的 trace 而不是配置：配置相同但容量漂移时 trace 并不相同，
        # 用配置当指纹会把两次不可比的运行标成同一份数据
        traces = sorted(
            {
                (str(r.get("workload")), float(r.get("pressure") or 0), str(r.get("trace_fingerprint")))
                for r in rows
                if r.get("trace_fingerprint")
            }
        )
        dataset_fingerprint = fingerprint_dataset(
            [
                {
                    "kind": "synthetic_prefix_trace",
                    "workload": w,
                    "pressure": p,
                    "seed": args.seed,
                    "topology_seed": args.topology_seed,
                    "trace": fp,
                }
                for w, p, fp in traces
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
