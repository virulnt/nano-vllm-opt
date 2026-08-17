"""Prefix Cache 替换策略的纯 CPU 全矩阵：策略 × workload × 压力 × 拓扑。

驱动 `prefix_sim.replay`（跑的是真的 `BlockManager`），把 Gate 1 从零散的手写调用
收敛成一次可落盘、可复现的扫描。

## 三条自变量的选法，每条都排除了一种伪信号

**压力来自块池，不来自 trace。** 同一个 (workload, topology) 只生成一条请求流，四档
压力靠 `pool_size_for_pressure` 缩块池得到。旧写法靠加大目标工作集提压，那会同时抬高
请求数、到达密度与总输入 token——四档之间比的就不只是「缓存更紧张」，负载也换了一套。
GPU 侧被迫用旧写法（`num_kvcache_blocks` 不可设），所以跨压力的定量结论只能出自这里。

**重复来自拓扑，不来自 seed。** CPU 重放是确定性的，没有运行噪声；而 `seed` 只换
token 取值、不改变复用结构，换它重跑会得到逐字节相同的数字。真正的方差来源是
`topology_seed`（组的排列，即一次性流量的落点与复用距离）。因此这里的区间读作
**「结论对 workload 形状有多敏感」**，不是置信区间，不要按误差棒解释。

**判定是四分类，不是通过/不通过。** 单一布尔值判不了「部分 workload 获益、部分退化」，
而那是实测出来的真实形状。压成 pass/fail 只有两个出口：宣布失败并丢掉真实收益，
或者挑格凑通过。

## 能判与不能判

- **能判**：给定 trace 与块池，哪种策略少丢多少可复用 token，以及这个结论跨拓扑稳不稳。
- **不能判**：TTFT、吞吐、调度交织、抢占。这里的 prefill 量是**推导**的
  （`prompt 总量 − 命中量`），不是实测——CPU 侧没有引擎，数不出真实 prefill。实测量
  只能由 `bench_prefix_cache` 在真 serving 下给。字段名用 `required_` 而不是
  `measured_` 就是为了不让这两者在报告里混起来。

`retirements` 非零的格一律判废：块池撑不住在飞请求时，测到的是容量压力而不是替换
策略。这与 `bench_prefix_cache` 对 `preemptions` 判废同理。
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# 直接以脚本方式运行时仓库根不在 sys.path 上；pytest 导入时这一步是幂等的空操作。
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests.benchmarks.prefix_sim import pool_size_for_pressure, replay
from tests.benchmarks.prefix_trace import (
    TRACE_KINDS,
    TraceSpec,
    build_trace,
    trace_fingerprint,
    working_set_blocks,
)

POLICIES = ("legacy", "lru", "arc")
DEFAULT_PRESSURES = (1.0, 2.0, 4.0, 8.0)
DEFAULT_TOPOLOGY_SEEDS = tuple(range(10))
# 逐格对比对；legacy → lru 量的是「纯空块优先」这条规则，lru → arc 才是策略本身的价值
COMPARISONS = (("legacy", "lru"), ("lru", "arc"))
# 「实质变化」的下限。低于它的差异读不出方向，不足以支撑任何一侧的结论。
MATERIAL_DELTA = 0.02
# robust_win 要求获益拓扑占到这个比例，且一个退化拓扑都没有。尾部单独看是必要的：
# 「中位数改善但个别拓扑大幅退化」在生产里是事故，不是胜利。
MAJORITY = 0.6


@dataclass(frozen=True)
class MatrixSpec:
    """一次矩阵扫描的形状。

    Attributes:
        policies: 被测策略。
        workloads: trace kind。
        pressures: 工作集块数 / 块池块数。
        topology_seeds: 组排列种子，每个是一份独立的 workload 形状。
        target_working_set_blocks: 每条 trace 的目标工作集；**与压力无关**，压力靠
            缩块池得到。
        seed: token 取值种子。它不改变复用结构，故整个矩阵共用一个。
        block_size: 与 GPU 侧 `kvcache_block_size` 同口径。
        hold_s: 一条请求占住其 KV 块的 trace 时长基准；必须为正，否则退化成串行重放，
            测不出替换策略（见 `prefix_sim` 模块 docstring）。
        hold_jitter: 逐请求持有时长的相对抖动。**必须为正才能分开 legacy 与 LRU**：
            持有时长恒定时块的释放顺序恒等于到达顺序，两档策略按构造完全一致。
        trace_spec: 透传给 `TraceSpec` 的形状参数。
    """

    policies: tuple[str, ...] = POLICIES
    workloads: tuple[str, ...] = TRACE_KINDS
    pressures: tuple[float, ...] = DEFAULT_PRESSURES
    topology_seeds: tuple[int, ...] = DEFAULT_TOPOLOGY_SEEDS
    target_working_set_blocks: int = 1600
    seed: int = 0
    block_size: int = 16
    hold_s: float = 1.0
    hold_jitter: float = 0.5
    trace_spec: dict[str, Any] = field(default_factory=dict)


# --- 扫描 ----------------------------------------------------------------------


def run_matrix(spec: MatrixSpec) -> list[dict[str, Any]]:
    """跑完整个矩阵，返回逐格结果。

    循环顺序是 (workload, topology) → pressure → policy，因为 trace 的生成只依赖前
    两者：同一条 trace 被所有压力和所有策略共用，压力与策略之间因此不可能混进 trace
    差异。`trace_fingerprint` 一并写进每一格，让这件事可被下游校验而不是靠相信。
    """
    rows: list[dict[str, Any]] = []
    for workload in spec.workloads:
        for topology_seed in spec.topology_seeds:
            trace_spec = TraceSpec(kind=workload, block_size=spec.block_size, **spec.trace_spec)
            requests = build_trace(
                trace_spec,
                target_working_set_blocks=spec.target_working_set_blocks,
                seed=spec.seed,
                topology_seed=topology_seed,
            )
            shared = {
                "workload": workload,
                "topology_seed": topology_seed,
                "trace_fingerprint": trace_fingerprint(requests),
                "num_requests": len(requests),
                "working_set_blocks": working_set_blocks(requests, spec.block_size),
                "total_prompt_tokens": sum(len(r.prompt) for r in requests),
            }
            for pressure in spec.pressures:
                try:
                    num_blocks = pool_size_for_pressure(requests, spec.block_size, pressure)
                except ValueError as exc:
                    # 该压力超出这条 trace 能表达的范围。如实记一行，不静默跳过——
                    # 少一行和「跑了但没差别」在汇总表里长得一样
                    rows.extend(
                        {**shared, "pressure": pressure, "policy": p, "status": f"pressure_unreachable:{exc}"[:200]}
                        for p in spec.policies
                    )
                    continue
                for policy in spec.policies:
                    result = replay(
                        requests,
                        policy=policy,
                        num_blocks=num_blocks,
                        block_size=spec.block_size,
                        hold_s=spec.hold_s,
                        hold_jitter=spec.hold_jitter,
                        # 持有时长按 trace 固定：同一格的各档策略必须看到同一组
                        hold_seed=topology_seed,
                    )
                    stats = result.stats
                    rows.append(
                        {
                            **shared,
                            "pressure": pressure,
                            "policy": policy,
                            "status": "ok",
                            "num_blocks": num_blocks,
                            "actual_pressure": shared["working_set_blocks"] / num_blocks,
                            "hit_tokens": result.hit_tokens,
                            "oracle_tokens": result.oracle_tokens,
                            "lost_reuse_tokens": result.lost_reuse_tokens,
                            "capture_ratio": result.capture_ratio,
                            # 推导量，不是实测量：CPU 侧没有引擎（见模块 docstring）
                            "required_prefill_tokens": shared["total_prompt_tokens"] - result.hit_tokens,
                            "ideal_prefill_tokens": shared["total_prompt_tokens"] - result.oracle_tokens,
                            "prefill_tokens_per_request": (
                                (shared["total_prompt_tokens"] - result.hit_tokens) / len(requests)
                            ),
                            "retirements": result.retirements,
                            "max_in_flight": result.max_in_flight,
                            "policy_stats": stats,
                            # ARC 把 capacity 取作物理块总数，其前提是淘汰时刻绝大多数块
                            # 都在缓存里。这两个数就是该前提的现场检查，不允许默认成立
                            "used_blocks_at_eviction_mean": stats.get("used_blocks_at_eviction_mean"),
                            "used_blocks_at_eviction_max": stats.get("used_blocks_at_eviction_max"),
                        }
                    )
    return rows


# --- 判废与配对 ----------------------------------------------------------------


def cell_is_valid(row: Mapping[str, Any]) -> tuple[bool, str]:
    """该格是否可参与策略比较。

    `retirements` 非零说明块池撑不住在飞请求，这一格测的是容量压力而不是替换策略。
    引擎侧对应的是抢占，两者代价模型不同但污染方式相同。
    """
    if row.get("status") != "ok":
        return False, str(row.get("status"))
    if row.get("retirements"):
        return False, "capacity_retirement"
    return True, ""


def pairing_mismatch(baseline_row: Mapping[str, Any], candidate_row: Mapping[str, Any]) -> str:
    """两格是否重放了同一条 trace、同一个块池；可比返回空串。

    在本模块里这是**冗余检查**——trace 由 (workload, topology_seed) 唯一决定，块池由
    pressure 唯一决定，构造上就不可能不同。留着是因为它零成本，且一旦将来有人改了
    循环顺序或引入缓存，静默的不可比会比崩溃难查得多。
    """
    if baseline_row.get("trace_fingerprint") != candidate_row.get("trace_fingerprint"):
        return "trace_fingerprint_mismatch"
    if baseline_row.get("num_blocks") != candidate_row.get("num_blocks"):
        return "pool_size_mismatch"
    if baseline_row.get("oracle_tokens") != candidate_row.get("oracle_tokens"):
        return "oracle_tokens_mismatch"
    return ""


def compare_across_topologies(
    rows: Sequence[Mapping[str, Any]], *, baseline: str, candidate: str
) -> list[dict[str, Any]]:
    """按 (workload, pressure) 汇总，每格给出跨拓扑的逐条配对结果。

    配对发生在**同一个 topology_seed 内**：跨拓扑取差值等于比较两份不同的 workload，
    那不是策略差异。先逐拓扑配对、再对差值取分位数，顺序不能反。
    """
    keyed: dict[tuple[Any, Any, Any], dict[str, Mapping[str, Any]]] = {}
    for row in rows:
        key = (row.get("workload"), row.get("pressure"), row.get("topology_seed"))
        keyed.setdefault(key, {})[str(row.get("policy"))] = row

    grouped: dict[tuple[Any, Any], list[dict[str, Any]]] = {}
    for (workload, pressure, topology_seed), by_policy in keyed.items():
        b, c = by_policy.get(baseline), by_policy.get(candidate)
        if b is None or c is None:
            continue
        b_ok, b_why = cell_is_valid(b)
        c_ok, c_why = cell_is_valid(c)
        pairing = pairing_mismatch(b, c) if b_ok and c_ok else ""
        lost_b, lost_c = b.get("lost_reuse_tokens"), c.get("lost_reuse_tokens")
        entry = {
            "topology_seed": topology_seed,
            "trace_fingerprint": b.get("trace_fingerprint"),
            "valid": b_ok and c_ok and not pairing,
            "invalid_reason": pairing or b_why or c_why,
            "baseline_capture": b.get("capture_ratio"),
            "candidate_capture": c.get("capture_ratio"),
            "baseline_lost_tokens": lost_b,
            "candidate_lost_tokens": lost_c,
            "baseline_prefill_tokens": b.get("required_prefill_tokens"),
            "candidate_prefill_tokens": c.get("required_prefill_tokens"),
        }
        entry["lost_token_reduction"] = ((lost_b - lost_c) / lost_b) if lost_b else None
        # 判定用捕获率差（等价于 (lost_b - lost_c) / oracle），因为它**恒有定义**。
        # 相对降幅在 baseline 零损失时是 0/0——而那恰恰是最需要看清的一档：LRU 满分、
        # 候选策略却让出一截。用相对降幅驱动判定会把这种退化整个吞掉。
        cap_b, cap_c = entry["baseline_capture"], entry["candidate_capture"]
        entry["capture_delta"] = (
            cap_c - cap_b if isinstance(cap_b, (int, float)) and isinstance(cap_c, (int, float)) else None
        )
        grouped.setdefault((workload, pressure), []).append(entry)

    out = []
    for (workload, pressure), entries in sorted(grouped.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
        entries.sort(key=lambda e: e["topology_seed"])
        out.append({"workload": workload, "pressure": pressure, "topologies": entries, **summarize(entries)})
    return out


def summarize(entries: Sequence[Mapping[str, Any]], *, min_delta: float = MATERIAL_DELTA) -> dict[str, Any]:
    """把一格里跨拓扑的逐条配对压成四分类与区间。

    判定量是**捕获率差**（候选 − 基线，单位是可复用上界的百分点），不是相对降幅：
    后者在基线零损失时是 0/0，而「LRU 满分、候选让出一截」正是最需要看清的一档，
    用相对降幅会把它整个吞掉。两者等价于同一个分子除以不同分母
    （``capture_delta == (lost_baseline - lost_candidate) / oracle``）。

    统计前先按 trace 指纹去重：单家族 workload 下所有 topology_seed 生成同一条 trace，
    不去重会把一个样本数成 N 个「独立确认」。``valid_topologies`` 保留原始格数，
    ``distinct_traces`` 才是实际的样本量。

    四类的边界：

    - ``tradeoff``：既有实质获益的拓扑，也有实质退化的——这不是失败，是「需 workload
      验证后再开」的结论；
    - ``robust_win``：一个退化拓扑都没有，且获益拓扑占多数。尾部单独看是必要的，
      「中位数改善但个别拓扑大幅退化」在生产里是事故；
    - ``regression``：一个获益拓扑都没有，且退化占多数；
    - ``no_effect``：其余。它包含「有少数拓扑获益但不成多数」这种情况，所以
      ``wins`` / ``losses`` / ``distinct_traces`` 三个计数必须随判词一起读，
      不能只看判词。
    """
    usable = [e for e in entries if e.get("valid") and e.get("capture_delta") is not None]
    if not usable:
        invalid = [e for e in entries if not e.get("valid")]
        return {
            "verdict": "no_valid_topology",
            "valid_topologies": 0,
            "invalid_topologies": len(entries),
            "invalid_reasons": sorted({str(e.get("invalid_reason")) for e in invalid}),
        }
    # 按 trace 指纹去重再统计：单家族 workload 下 N 个 topology_seed 生成同一条 trace，
    # 重放又是确定性的，于是同一个样本会被数 N 次——「0/5 退化」读起来像五次独立确认，
    # 实际只有一次。指纹相同则结果逐字节相同，取首条不丢信息。
    unique: dict[Any, Mapping[str, Any]] = {}
    for entry in usable:
        unique.setdefault(entry.get("trace_fingerprint"), entry)
    shapes = list(unique.values())
    deltas = [e["capture_delta"] for e in shapes]
    wins = [e["topology_seed"] for e in shapes if e["capture_delta"] >= min_delta]
    losses = [e["topology_seed"] for e in shapes if e["capture_delta"] <= -min_delta]
    majority = math.ceil(MAJORITY * len(shapes))
    if wins and losses:
        verdict = "tradeoff"
    elif len(wins) >= majority:
        verdict = "robust_win"
    elif len(losses) >= majority:
        verdict = "regression"
    else:
        verdict = "no_effect"
    # 相对降幅只在 baseline 真有损失时有意义；它是给人读的补充量，不参与判定
    reductions = [e["lost_token_reduction"] for e in shapes if e.get("lost_token_reduction") is not None]
    return {
        "verdict": verdict,
        "valid_topologies": len(usable),
        "invalid_topologies": len(entries) - len(usable),
        # 实际有几份**不同**的 trace。单家族 workload（session / structural /
        # explicit_scan）没有组排列可打乱，N 个 topology_seed 会生成同一条 trace，
        # 于是区间宽度恒为 0——那是构造使然，不是稳健性证据，必须与真正跨形状的
        # 区间区分开
        "distinct_traces": len(shapes),
        "min_delta": min_delta,
        "median_capture_delta": statistics.median(deltas),
        "min_capture_delta": min(deltas),
        "max_capture_delta": max(deltas),
        "median_lost_token_reduction": statistics.median(reductions) if reductions else None,
        "shapes_with_lossless_baseline": len(shapes) - len(reductions),
        "median_baseline_capture": statistics.median(e["baseline_capture"] for e in shapes),
        "median_candidate_capture": statistics.median(e["candidate_capture"] for e in shapes),
        "wins": wins,
        "losses": losses,
    }


def mechanism_summary(rows: Sequence[Mapping[str, Any]], *, policy: str = "arc") -> list[dict[str, Any]]:
    """按 (workload, pressure) 汇总一档策略的机制计数器。

    结果指标只说「赢没赢」，机制指标说「是不是按设计的方式赢的」。ARC 尤其需要：
    ghost 双向命中说明自适应在双向工作，``target_t1`` 卡死在 0 或 capacity 说明它退化
    成了单一策略，``used_blocks_at_eviction`` 说明「淘汰时绝大多数块在缓存里」这个
    capacity 前提到底成不成立。
    """
    grouped: dict[tuple[Any, Any], list[Mapping[str, Any]]] = {}
    for row in rows:
        if row.get("policy") != policy or not cell_is_valid(row)[0]:
            continue
        grouped.setdefault((row.get("workload"), row.get("pressure")), []).append(row)

    def median_stat(items, name):
        values = [i.get("policy_stats", {}).get(name) for i in items]
        values = [v for v in values if isinstance(v, (int, float))]
        return statistics.median(values) if values else None

    out = []
    for (workload, pressure), items in sorted(grouped.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
        capacity = median_stat(items, "capacity")
        used_mean = statistics.median(
            [i["used_blocks_at_eviction_mean"] for i in items if isinstance(i.get("used_blocks_at_eviction_mean"), (int, float))]
            or [0.0]
        )
        out.append(
            {
                "workload": workload,
                "pressure": pressure,
                "topologies": len(items),
                "b1_ghost_hits": median_stat(items, "b1_ghost_hits"),
                "b2_ghost_hits": median_stat(items, "b2_ghost_hits"),
                "target_t1": median_stat(items, "target_t1"),
                "capacity": capacity,
                "t1_size": median_stat(items, "t1_size"),
                "t2_size": median_stat(items, "t2_size"),
                "prefix_evictions": median_stat(items, "prefix_evictions"),
                "revivals": median_stat(items, "revivals"),
                "used_blocks_at_eviction_mean": used_mean,
                # ARC 把 capacity 取作物理块总数；淘汰时在用块占比越高，这个前提越站不住
                "used_ratio_at_eviction": (used_mean / capacity) if capacity else None,
            }
        )
    return out


# --- 渲染 ----------------------------------------------------------------------


def _pct(value, spec="{:+.1%}") -> str:
    return spec.format(value) if isinstance(value, (int, float)) else "—"


def _num(value, spec="{:.0f}") -> str:
    return spec.format(value) if isinstance(value, (int, float)) else "—"


_VERDICT_LABELS = {
    "robust_win": "稳定获益",
    "tradeoff": "有取舍",
    "regression": "退化",
    "no_effect": "无实质差异",
    "no_valid_topology": "无有效拓扑",
}


def format_comparison(comparison: Sequence[Mapping[str, Any]], *, baseline: str, candidate: str) -> str:
    lines = [
        "",
        f"## {baseline.upper()} → {candidate.upper()}",
        "",
        (
            f"| workload | pressure | 有效拓扑 | 独立形状 | {baseline.upper()} 捕获率 "
            f"| {candidate.upper()} 捕获率 | 捕获率差 中位数 | 跨拓扑区间 | 丢失量降幅 | 获益/退化 | 判定 |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |",
    ]
    for cell in comparison:
        verdict = str(cell.get("verdict"))
        total = cell.get("valid_topologies", 0) + cell.get("invalid_topologies", 0)
        span = (
            f"[{_pct(cell.get('min_capture_delta'))}, {_pct(cell.get('max_capture_delta'))}]"
            if cell.get("valid_topologies")
            else "—"
        )
        lines.append(
            f"| {cell['workload']} | {cell['pressure']:g}x "
            f"| {cell.get('valid_topologies', 0)}/{total} "
            f"| {_num(cell.get('distinct_traces'))} "
            f"| {_pct(cell.get('median_baseline_capture'), '{:.1%}')} "
            f"| {_pct(cell.get('median_candidate_capture'), '{:.1%}')} "
            f"| {_pct(cell.get('median_capture_delta'))} "
            f"| {span} "
            f"| {_pct(cell.get('median_lost_token_reduction'))} "
            f"| {len(cell.get('wins', []))}/{len(cell.get('losses', []))} "
            f"| {_VERDICT_LABELS.get(verdict, verdict)} |"
        )
    lines.append(
        "\n**「独立形状」= 该格实际用到的不同 trace 数。** 它等于 1 时区间宽度必然为 0，"
        "那是构造使然不是稳健性：单家族 workload（session / structural / explicit_scan）没有"
        "组排列可打乱，全部 topology_seed 生成同一条 trace；只有 scan / shift 这类混合家族"
        "才真正跨形状。**独立形状为 1 的格只能当单点读。**\n\n"
        "判定量是**捕获率差**（候选 − 基线，单位是可复用上界的百分点），它恒有定义；"
        "「丢失量降幅」只在基线真有损失时可算，基线满分那几档是 `—`，不代表没有差异。"
        "区间是**跨拓扑**的，读作「结论对 workload 形状有多敏感」，不是置信区间："
        "CPU 重放确定性，同一条 trace 重跑逐字节一致。「获益/退化」计的是超过实质阈值的拓扑数；"
        "`无实质差异` 可能藏着少数获益拓扑，必须连这两个计数一起读。"
    )
    return "\n".join(lines)


def format_mechanism(summary: Sequence[Mapping[str, Any]], *, policy: str) -> str:
    lines = [
        "",
        f"## `{policy}` 机制指标（跨拓扑中位数）",
        "",
        "| workload | pressure | B1 命中 | B2 命中 | target_t1 | capacity | T1 | T2 | 淘汰 | 复活 | 淘汰时在用块占比 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary:
        lines.append(
            f"| {row['workload']} | {row['pressure']:g}x "
            f"| {_num(row.get('b1_ghost_hits'))} | {_num(row.get('b2_ghost_hits'))} "
            f"| {_num(row.get('target_t1'), '{:.1f}')} | {_num(row.get('capacity'))} "
            f"| {_num(row.get('t1_size'))} | {_num(row.get('t2_size'))} "
            f"| {_num(row.get('prefix_evictions'))} | {_num(row.get('revivals'))} "
            f"| {_pct(row.get('used_ratio_at_eviction'), '{:.1%}')} |"
        )
    lines.append(
        "\n结果指标只说赢没赢，这张表说是不是按设计赢的：B1/B2 双向命中才算自适应在工作；"
        "`target_t1` 贴死 0 或 capacity 说明已退化成单一策略；"
        "「淘汰时在用块占比」高说明 ARC 取物理块总数作 capacity 的前提站不住。"
    )
    return "\n".join(lines)


def render_payload(payload: Any) -> str:
    rows = payload["rows"] if isinstance(payload, dict) else payload
    parts = []
    for baseline, candidate in COMPARISONS:
        comparison = compare_across_topologies(rows, baseline=baseline, candidate=candidate)
        if comparison:
            parts.append(format_comparison(comparison, baseline=baseline, candidate=candidate))
    mechanism = mechanism_summary(rows, policy="arc")
    if mechanism:
        parts.append(format_mechanism(mechanism, policy="arc"))
    return "\n".join(parts)


# --- CLI -----------------------------------------------------------------------


def _parse_list(text: str, allowed: Sequence[str], *, name: str) -> tuple[str, ...]:
    values = tuple(item.strip() for item in text.split(",") if item.strip())
    unknown = [v for v in values if v not in allowed]
    if not values or unknown:
        raise SystemExit(f"--{name} 取值必须来自 {tuple(allowed)}，非法项 {unknown}")
    if len(set(values)) != len(values):
        raise SystemExit(f"--{name} 不能重复：{values}")
    return values


def _parse_floats(text: str, *, name: str) -> tuple[float, ...]:
    try:
        values = tuple(float(item) for item in text.split(",") if item.strip())
    except ValueError as exc:
        raise SystemExit(f"--{name} 必须是逗号分隔数字：{text!r}") from exc
    if not values or any(v <= 0 for v in values) or len(set(values)) != len(values):
        raise SystemExit(f"--{name} 必须是互不相同的正数：{text!r}")
    return values


def _parse_ints(text: str, *, name: str) -> tuple[int, ...]:
    try:
        values = tuple(int(item) for item in text.split(",") if item.strip())
    except ValueError as exc:
        raise SystemExit(f"--{name} 必须是逗号分隔整数：{text!r}") from exc
    if not values or len(set(values)) != len(values):
        raise SystemExit(f"--{name} 必须是互不相同的整数：{text!r}")
    return values


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prefix Cache 替换策略的纯 CPU 全矩阵")
    parser.add_argument("--policies", default=",".join(POLICIES))
    parser.add_argument("--workloads", default="session,shift,scan,explicit_scan")
    parser.add_argument("--pressures", default=",".join(f"{p:g}" for p in DEFAULT_PRESSURES))
    parser.add_argument(
        "--topology-seeds",
        default=",".join(str(s) for s in DEFAULT_TOPOLOGY_SEEDS),
        help="每个种子是一份独立的 workload 形状；跨种子的区间量的是结论对形状的敏感度",
    )
    parser.add_argument("--target-blocks", type=int, default=1600, help="每条 trace 的目标工作集块数，与压力无关")
    parser.add_argument("--seed", type=int, default=0, help="token 取值种子；不改变复用结构")
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--hold-s", type=float, default=1.0)
    parser.add_argument(
        "--hold-jitter",
        type=float,
        default=0.5,
        help="逐请求持有时长的相对抖动；为 0 时 legacy 与 LRU 按构造完全一致，无法比较",
    )
    parser.add_argument("--json", default=None)
    parser.add_argument("--from-json", default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.from_json:
        print(render_payload(json.loads(Path(args.from_json).read_text(encoding="utf-8"))))
        return 0
    if args.hold_s <= 0:
        raise SystemExit("--hold-s 必须为正：hold_s=0 退化成串行重放，测不出替换策略")

    spec = MatrixSpec(
        policies=_parse_list(args.policies, POLICIES, name="policies"),
        workloads=_parse_list(args.workloads, TRACE_KINDS, name="workloads"),
        pressures=_parse_floats(args.pressures, name="pressures"),
        topology_seeds=_parse_ints(args.topology_seeds, name="topology-seeds"),
        target_working_set_blocks=args.target_blocks,
        seed=args.seed,
        block_size=args.block_size,
        hold_s=args.hold_s,
        hold_jitter=args.hold_jitter,
    )
    rows = run_matrix(spec)
    payload = {
        "rows": rows,
        "comparisons": {
            f"{b}_to_{c}": compare_across_topologies(rows, baseline=b, candidate=c) for b, c in COMPARISONS
        },
        "mechanism_arc": mechanism_summary(rows, policy="arc"),
    }
    print(render_payload(payload))

    if args.json:
        from tests.benchmarks.protocol import fingerprint_dataset, write_result_document

        config = {
            "benchmark": "prefix_matrix",
            "policies": list(spec.policies),
            "workloads": list(spec.workloads),
            "pressures": list(spec.pressures),
            "topology_seeds": list(spec.topology_seeds),
            "target_working_set_blocks": spec.target_working_set_blocks,
            "seed": spec.seed,
            "block_size": spec.block_size,
            "hold_s": spec.hold_s,
            "hold_jitter": spec.hold_jitter,
            "material_delta": MATERIAL_DELTA,
        }
        # 指纹取自真实生成的 trace：配置相同不蕴含 trace 相同（生成逻辑会变）
        traces = sorted({(str(r.get("workload")), r.get("topology_seed"), str(r.get("trace_fingerprint"))) for r in rows})
        dataset_fingerprint = fingerprint_dataset(
            [{"kind": "synthetic_prefix_trace", "workload": w, "topology_seed": t, "trace": fp} for w, t, fp in traces]
        )
        result, manifest = write_result_document(
            args.json,
            payload,
            config=config,
            dataset_fingerprint=dataset_fingerprint,
            repeats=len(spec.topology_seeds),
        )
        print(f"# 结果 {result}")
        print(f"# manifest {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
