"""合成 prefix trace、可复用前缀 oracle 与 Gate 2 判定的纯函数测试（不需要 GPU）。"""

import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from myvllm.engine.block_manager import BlockManager
from myvllm.engine.sequence import Sequence
from myvllm.sampling_params import SamplingParams
from tests.benchmarks.bench_prefix_cache import (
    cell_is_valid,
    classify_comparison,
    compare_policies,
    format_table,
    hit_capture,
    pairing_mismatch,
    prefill_accounting,
)
from tests.benchmarks.prefix_trace import (
    TraceSpec,
    build_trace,
    oracle_reuse_tokens,
    trace_fingerprint,
    working_set_blocks,
)

BS = 16


def _spec(kind, **kw):
    return TraceSpec(kind=kind, block_size=BS, **kw)


@pytest.mark.parametrize("kind", ["session", "structural", "scan"])
def test_prompts_are_block_aligned_and_arrivals_sorted(kind):
    requests = build_trace(_spec(kind), target_working_set_blocks=200, seed=7)
    assert requests, "trace 不能为空"
    assert all(len(r.prompt) % BS == 0 for r in requests), "prompt 必须是块整数倍"
    arrivals = [r.arrival_s for r in requests]
    assert arrivals == sorted(arrivals)


def test_build_trace_reaches_the_target_working_set():
    for target in (64, 256, 1024):
        requests = build_trace(_spec("scan"), target_working_set_blocks=target, seed=3)
        actual = working_set_blocks(requests, BS)
        assert actual >= target, f"目标 {target} 块，实际只有 {actual}"


def test_pressure_raises_arrival_density_not_trace_duration():
    """四档 pressure 必须落在同一段时间窗里，否则瞬时缓存竞争恒定不变。"""
    spans, densities = [], []
    for pressure in (1, 2, 4):
        requests = build_trace(_spec("scan"), target_working_set_blocks=200 * pressure, seed=3)
        span = requests[-1].arrival_s - requests[0].arrival_s
        spans.append(span)
        densities.append(len(requests) / span)
    # 时长基本持平（组自身的跨度会让末尾略微溢出，容忍 1.5×）
    assert max(spans) / min(spans) < 1.5, spans
    # 密度随 pressure 单调上升，且 4× 至少是 1× 的两倍
    assert densities[0] < densities[1] < densities[2], densities
    assert densities[2] > 2 * densities[0], densities


def test_scan_trace_carries_all_three_prefix_families():
    requests = build_trace(_spec("scan"), target_working_set_blocks=600, seed=5)
    tags = {r.family for r in requests}
    assert tags == {"session", "shared", "unique"}, tags


def test_different_seeds_give_disjoint_content():
    """profile trace 与评测 trace 必须不共享内容，否则读到的是过拟合。"""
    a = build_trace(_spec("scan"), target_working_set_blocks=200, seed=1)
    b = build_trace(_spec("scan"), target_working_set_blocks=200, seed=2)
    assert {r.prompt for r in a}.isdisjoint({r.prompt for r in b})


def test_unique_requests_have_no_reusable_prefix():
    requests = build_trace(_spec("scan"), target_working_set_blocks=400, seed=11)
    oracle = oracle_reuse_tokens(requests, BS)
    for request, reuse in zip(requests, oracle):
        if request.family == "unique":
            assert reuse == 0, f"一次性请求不应有可复用前缀，实际 {reuse}"


def test_session_turns_reuse_all_but_the_tail_block():
    spec = _spec("session", session_turns=3, session_base_blocks=4, session_turn_blocks=2)
    requests = build_trace(spec, target_working_set_blocks=8, seed=13)
    first_session = [r for r in requests if r.session_id == requests[0].session_id]
    oracle = dict(zip(requests, oracle_reuse_tokens(requests, BS)))
    # turn 0 冷启动。turn N 能复用 turn N-1 注册的全部整块：hash_blocks 会注册
    # 该请求所有已封闭块（prompt 块对齐时含末块），而 can_allocate 的「尾块不共享」
    # 限制作用在**发起方**身上（turn 1 有 6 块，只扫前 5 块），此处不构成瓶颈。
    assert oracle[first_session[0]] == 0
    assert oracle[first_session[1]] == 4 * BS  # turn 0 的 4 块全部命中
    assert oracle[first_session[2]] == 6 * BS  # turn 1 的 6 块全部命中


def test_oracle_matches_engine_with_an_effectively_infinite_block_pool():
    """oracle 必须与 BlockManager 的命中判定逐条一致，否则捕获率带恒定偏差。"""
    requests = build_trace(_spec("scan"), target_working_set_blocks=300, seed=17)
    oracle = oracle_reuse_tokens(requests, BS)

    Sequence.block_size = BS
    needed = sum(len(r.prompt) // BS for r in requests)
    bm = BlockManager(needed + len(requests) + 8, BS, "lru")
    engine_hits = []
    for request in requests:
        seq = Sequence(list(request.prompt), SamplingParams(ignore_eos=True))
        seq.cache_access_time = request.arrival_s
        num_cached_blocks = bm.can_allocate(seq)
        assert num_cached_blocks >= 0, "块池不足，测试场景配置错误"
        bm.allocate(seq, num_cached_blocks)
        engine_hits.append(seq.num_cached_tokens)
        seq.num_scheduled_tokens = seq.num_tokens - seq.num_cached_tokens
        bm.hash_blocks(seq)
        seq.num_cached_tokens = seq.num_tokens
        bm.deallocate(seq)
    assert engine_hits == oracle


def test_hit_capture_splits_lost_reuse_from_impossible_hits():
    stats = hit_capture([0, 32, 16], [0, 48, 16])
    assert stats["prefix_hit_tokens"] == 48
    assert stats["oracle_reuse_tokens"] == 64
    assert stats["reuse_capture_ratio"] == pytest.approx(48 / 64)
    assert stats["lost_reuse_tokens"] == 16
    assert stats["hits_above_oracle_tokens"] == 0
    # 实际命中超过无限大 cache 的上界 = oracle 与引擎语义脱节，必须被点名
    assert hit_capture([64], [16])["hits_above_oracle_tokens"] == 48
    with pytest.raises(ValueError, match="不一致"):
        hit_capture([1], [1, 2])


def test_cells_polluted_by_preemption_are_discarded():
    ok = {"status": "ok", "num_requests_submitted": 100, "preemptions": 1}
    polluted = {"status": "ok", "num_requests_submitted": 100, "preemptions": 9}
    mismatch = {"status": "ok", "num_requests_submitted": 100, "hits_above_oracle_tokens": 16}
    assert cell_is_valid(ok) == (True, "")
    assert cell_is_valid(polluted) == (False, "active_memory_pressure")
    assert cell_is_valid(mismatch) == (False, "oracle_mismatch")
    assert cell_is_valid({"status": "engine_failed:x"}) == (False, "engine_failed:x")
    # 驱动跟不上 = 实际压力低于标称值，捕获率会被读高，必须判废
    lagging = {**ok, "max_step_s": 0.02, "max_admission_delay_s": 0.5}
    assert cell_is_valid(lagging) == (False, "driver_cannot_keep_up")
    assert cell_is_valid({**ok, "max_step_s": 0.02, "max_admission_delay_s": 0.03}) == (True, "")


_ORACLE_TOKENS = 4000


def _row(policy, pressure, lost, ttft, workload="scan", **overrides):
    """一格可比的合成结果。

    指纹与容量字段不是装饰：`compare_policies` 现在要求两格证明自己重放了同一条
    trace，缺字段的行会被判成 `legacy_row_without_fingerprint`。

    捕获率由 `lost` 与 oracle 推导而不是写死：判定量是**捕获率差**（缺陷 D3 之后的
    口径），两者不自洽的合成行会让判词与 `lost_reuse_tokens` 讲的故事互相矛盾。
    """
    return {
        "status": "ok",
        "policy": policy,
        "workload": workload,
        "pressure": pressure,
        "num_requests_submitted": 100,
        "preemptions": 0,
        "reuse_capture_ratio": (_ORACLE_TOKENS - lost) / _ORACLE_TOKENS,
        "lost_reuse_tokens": lost,
        "ttft_p50_s": ttft,
        "trace_fingerprint": f"fp-{workload}-{pressure}",
        "oracle_reuse_tokens": _ORACLE_TOKENS,
        "working_set_blocks": 800,
        "kv_blocks": 2000,
        **overrides,
    }


# --- 两条正交的种子 ---------------------------------------------------------------


def test_content_seed_alone_cannot_change_the_reuse_structure():
    """钉住 `seed` 不是方差来源：它只换 token 取值，复用关系由组的排列决定。

    这条用例的作用是挡住「跑 10 个 seed 取区间」这种看起来严谨、实际得到 10 个相同
    数字的做法。真正的方差来源是 `topology_seed`。
    """
    a = build_trace(_spec("scan"), target_working_set_blocks=1600, seed=1, topology_seed=3)
    b = build_trace(_spec("scan"), target_working_set_blocks=1600, seed=2, topology_seed=3)
    assert trace_fingerprint(a) != trace_fingerprint(b), "token 取值确实换了"
    # 结构逐条相同：家族序列、到达时刻、每条 prompt 的块数
    assert [r.family for r in a] == [r.family for r in b]
    assert [r.arrival_s for r in a] == [r.arrival_s for r in b]
    assert [len(r.prompt) for r in a] == [len(r.prompt) for r in b]
    # 于是可复用上界也逐条相同
    assert oracle_reuse_tokens(a, BS) == oracle_reuse_tokens(b, BS)


def test_topology_seed_reshuffles_the_order_but_conserves_the_group_mix():
    """拓扑种子换的是排列与逐组参数，不是配比。

    守恒的是**组级**配比：每个周期仍是「会话×4、共享文档×3、一次性×3」。请求级的
    计数不再守恒，因为逐组抖动会改变每组发出多少条请求（会话轮数、文档组请求数）
    ——那正是单家族 trace 唯一的形状自由度，见 `_jitter`。

    全局打乱或改配比都不行：那会把 shift 的两段热点迁移抹平，也会让 scan 的
    「40% 会话 / 30% 共享 / 30% 一次性」这个前提失效，四档之间就不可比了。
    """
    traces = {
        topo: build_trace(_spec("scan"), target_working_set_blocks=1600, seed=0, topology_seed=topo)
        for topo in (None, 0, 5, 11)
    }
    for topo, trace in traces.items():
        assert working_set_blocks(trace, BS) >= 1600, topo
        assert {r.family for r in trace} == {"session", "shared", "unique"}, topo
    # 抖动是对称的，故请求数在各拓扑之间只有有限差异，不会系统性漂移
    sizes = [len(t) for t in traces.values()]
    assert max(sizes) / min(sizes) < 1.5, sizes
    # 但排列确实变了：一次性流量不再固定落在每个周期的末尾三格
    periodic = _group_order(traces[None])
    assert any(_group_order(traces[topo]) != periodic for topo in (0, 5, 11))
    # 每个周期内的组成仍然守恒
    for topo in (0, 5, 11):
        order = _group_order(traces[topo])
        for start in range(0, len(order) - 10, 10):
            assert Counter(order[start : start + 10]) == Counter("ssssdddxxx"), (topo, start, order)


def _group_order(requests):
    """按首次出现顺序还原「组」的排列。

    不能直接看逐请求的 family：一个会话组产出 4 条请求、一个文档组 6 条、一次性组
    1 条，展平后看到的是请求序不是组序。session_id 的首字母（s/d/x）才是组的类型。
    """
    seen, order = set(), []
    for request in requests:
        if request.session_id not in seen:
            seen.add(request.session_id)
            order.append(request.session_id[0])
    return order


def test_topology_seed_is_reproducible_and_defaults_to_the_periodic_order():
    kw = {"target_working_set_blocks": 800, "seed": 0}
    assert trace_fingerprint(build_trace(_spec("scan"), topology_seed=7, **kw)) == trace_fingerprint(
        build_trace(_spec("scan"), topology_seed=7, **kw)
    )
    # 不传 topology_seed = 旧的固定周期序列（scan_weights=(4,3,3) 的轮转），
    # 回归对拍据此保持可复现
    assert _group_order(build_trace(_spec("scan"), **kw))[:10] == list("ssssdddxxx")


def test_shift_keeps_its_phase_split_under_topology_randomisation():
    """热点迁移是 shift 的全部立意；打乱排列不得把两段配比拉平。"""
    requests = build_trace(_spec("shift"), target_working_set_blocks=800, seed=1, topology_seed=4)
    phase1 = Counter(r.family for r in requests if r.phase == 0)
    phase2 = Counter(r.family for r in requests if r.phase == 1)
    assert phase1["session"] > phase1["shared"], phase1
    assert phase2["shared"] > phase2["session"], phase2


# --- 确定性扫描冲刷 trace ---------------------------------------------------------


def test_explicit_scan_lays_out_hot_rounds_then_a_scan_then_a_readout_round():
    requests = build_trace(_spec("explicit_scan"), target_working_set_blocks=800, seed=0)
    assert working_set_blocks(requests, BS) >= 800
    assert {r.family for r in requests} == {"hot", "unique"}
    # 冲刷后的那一轮单独标 phase=1，于是 bench 侧现成的 by-phase 统计直接就是
    # 「策略保住了多少热点」，不需要再从混合流量里反推
    tail = [r for r in requests if r.phase == 1]
    assert all(r.family == "hot" for r in tail)
    assert len(tail) * spec_rounds(requests) == len([r for r in requests if r.family == "hot"])
    # 一次性流量必须整段落在热集合两轮之后、读出轮之前
    scan_times = [r.arrival_s for r in requests if r.family == "unique"]
    hot_pre = [r.arrival_s for r in requests if r.family == "hot" and r.phase == 0]
    assert max(hot_pre) < min(scan_times) and max(scan_times) < min(r.arrival_s for r in tail)


def spec_rounds(requests):
    """explicit_scan 的热集合轮数（含冲刷后那一轮），由 trace 本身数出。"""
    return len([r for r in requests if r.family == "hot"]) // len({r.session_id for r in requests if r.family == "hot"})


def test_explicit_scan_readout_round_can_hit_everything_with_an_infinite_cache():
    """读出轮的 oracle 必须非零，否则这条 trace 测不出任何「保住了多少」。"""
    requests = build_trace(_spec("explicit_scan"), target_working_set_blocks=800, seed=0)
    oracle = oracle_reuse_tokens(requests, BS)
    tail = [o for o, r in zip(oracle, requests) if r.phase == 1]
    assert tail and all(o > 0 for o in tail)


# --- 配对校验 ------------------------------------------------------------------


def test_pairing_accepts_two_cells_that_replayed_the_same_trace():
    assert pairing_mismatch(_row("lru", 4.0, 100, 0.2), _row("arc", 4.0, 80, 0.2)) == ""


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"trace_fingerprint": "other"}, "trace_fingerprint_mismatch"),
        ({"num_requests_submitted": 101}, "request_count_mismatch"),
        ({"oracle_reuse_tokens": 4016}, "oracle_tokens_mismatch"),
        ({"working_set_blocks": 801}, "working_set_mismatch"),
        # 历史 scan/2x 的实际漂移：1584 vs 2099，远超 1%
        ({"kv_blocks": 2099}, "capacity_mismatch"),
    ],
)
def test_pairing_rejects_cells_that_did_not_see_the_same_experiment(overrides, reason):
    base = _row("lru", 2.0, 1000, 0.2)
    candidate = _row("arc", 2.0, 900, 0.2, **overrides)
    assert pairing_mismatch(base, candidate) == reason


def test_pairing_tolerates_sub_percent_capacity_drift():
    """同进程轮转下容量恒等；窄缝只为让跨轮次拼起来的旧结果仍可检查。"""
    assert pairing_mismatch(_row("lru", 2.0, 1, 0.2), _row("arc", 2.0, 1, 0.2, kv_blocks=2019)) == ""
    assert pairing_mismatch(_row("lru", 2.0, 1, 0.2), _row("arc", 2.0, 1, 0.2, kv_blocks=2021)) == "capacity_mismatch"


def test_rows_without_a_fingerprint_are_not_silently_trusted():
    """缺证据不等于通过：旧结果没有指纹，无从证明两格重放了同一条 trace。"""
    legacy = {k: v for k, v in _row("lru", 2.0, 1000, 0.2).items() if k != "trace_fingerprint"}
    assert pairing_mismatch(legacy, _row("arc", 2.0, 900, 0.2)) == "legacy_row_without_fingerprint"


def test_unpairable_cells_are_listed_but_marked_invalid():
    """不可比的格必须出现在对比表里并写明理由，不能悄悄消失。"""
    rows = [_row("lru", 2.0, 1000, 0.2), _row("arc", 2.0, 100, 0.1, kv_blocks=1584)]
    comparison = compare_policies(rows, baseline="lru", candidate="arc")
    assert len(comparison) == 1
    assert comparison[0]["valid"] is False
    assert comparison[0]["invalid_reason"] == "capacity_mismatch"
    # 配对判词优先于单格判词：两格不是同一条 trace 时，抢占判词只会误导排查方向
    preempted = [_row("lru", 2.0, 1000, 0.2, preemptions=50), _row("arc", 2.0, 100, 0.1, kv_blocks=1584)]
    assert compare_policies(preempted, baseline="lru", candidate="arc")[0]["invalid_reason"] == "capacity_mismatch"


def test_trace_fingerprint_changes_with_content_and_arrivals():
    requests = build_trace(_spec("scan"), target_working_set_blocks=200, seed=3)
    assert trace_fingerprint(requests) == trace_fingerprint(list(requests))
    # 同一 spec、不同目标工作集 = 不同的请求流
    assert trace_fingerprint(requests) != trace_fingerprint(
        build_trace(_spec("scan"), target_working_set_blocks=260, seed=3)
    )
    # 改一个 prompt token 必须换指纹
    import dataclasses

    tweaked = list(requests)
    tweaked[0] = dataclasses.replace(tweaked[0], prompt=(tweaked[0].prompt[0] + 1,) + tweaked[0].prompt[1:])
    assert trace_fingerprint(tweaked) != trace_fingerprint(requests)
    # 只改分析用标签则不换：family/session_id/phase 引擎看不到，不影响可比性
    relabelled = list(requests)
    relabelled[0] = dataclasses.replace(relabelled[0], family="x", session_id="y", phase=1)
    assert trace_fingerprint(relabelled) == trace_fingerprint(requests)


# --- 实测 prefill 记账 ----------------------------------------------------------


def test_prefill_accounting_closes_when_hits_match_the_oracle():
    """prefill 摘要只保留主指标和验证恒等式所需字段。"""
    stats = prefill_accounting(
        total_prompt_tokens=10_000,
        measured_prefill_tokens=6_000,
        prefix_hit_tokens=4_000,
        num_requests=100,
    )
    assert stats == {
        "total_prompt_tokens": 10_000,
        "measured_prefill_tokens": 6_000,
        "prefill_tokens_per_request": 60,
        "prefill_residual_tokens": 0,
    }


def test_main_table_contains_only_decision_metrics_and_validity():
    row = _row(
        "arc",
        2.0,
        400,
        0.25,
        actual_pressure=2.0,
        prefill_tokens_per_request=81.5,
        mean_ttft_s=0.31,
        prefill_residual_tokens=0,
    )
    lines = format_table([row]).splitlines()
    assert lines[1] == (
        "| workload | pressure | policy | 有效 | 复用捕获率 | "
        "实测 prefill tok/req | TTFT mean(ms) | TTFT p50(ms) |"
    )
    assert lines[3] == "| scan | 2.0 | `arc` | 是 | 90.0% | 81.5 | 310.0 | 250.0 |"


def test_a_broken_prefill_identity_discards_the_cell():
    """无抢占却对不上账 = 命中口径或 step 计数漏了一处，此时任何结论都不可信。"""
    row = _row("lru", 4.0, 100, 0.2, prefill_residual_tokens=512)
    assert cell_is_valid(row) == (False, "prefill_accounting_mismatch")
    # 有抢占时残差是重跑 prompt 的正常结果，不据此判废
    assert cell_is_valid({**row, "preemptions": 1})[1] != "prefill_accounting_mismatch"
    assert cell_is_valid({**row, "prefill_residual_tokens": 0}) == (True, "")


def test_classification_reports_a_win_when_nothing_regresses():
    rows = [
        _row("lru", 2.0, 1000, 0.20),
        _row("arc", 2.0, 800, 0.18),
        _row("lru", 4.0, 2000, 0.40),
        _row("arc", 4.0, 1000, 0.30),
    ]
    comparison = compare_policies(rows, baseline="lru", candidate="arc")
    assert [c["capture_delta"] for c in comparison] == [pytest.approx(0.05), pytest.approx(0.25)]
    verdict = classify_comparison(comparison)
    assert verdict["verdict"] == "robust_win"
    assert verdict["cells"] == 2
    assert verdict["losses"] == []


def test_classification_calls_a_mixed_result_a_tradeoff_not_a_failure():
    """ARC 的真实形状：一格赢、一格退。压成 pass/fail 只能丢结论或挑格。"""
    rows = [
        _row("session", 4.0, 1000, 0.2, workload="session"),
        _row("arc", 4.0, 600, 0.2, workload="session"),
        _row("lru", 8.0, 1000, 0.2, workload="scan"),
        _row("arc", 8.0, 1200, 0.2, workload="scan"),
    ]
    rows[0] = {**rows[0], "policy": "lru"}
    rows[1] = {**rows[1], "policy": "arc"}
    verdict = classify_comparison(compare_policies(rows, baseline="lru", candidate="arc"))
    assert verdict["verdict"] == "tradeoff"
    assert verdict["wins"] == [("session", 4.0)]
    assert verdict["losses"] == [("scan", 8.0)]


def test_classification_ignores_differences_below_the_material_threshold():
    rows = [_row("lru", 2.0, 1000, 0.2), _row("arc", 2.0, 995, 0.2)]
    verdict = classify_comparison(compare_policies(rows, baseline="lru", candidate="arc"))
    assert verdict["verdict"] == "no_effect"
    assert verdict["wins"] == [] and verdict["losses"] == []


def test_classification_refuses_to_conclude_from_discarded_cells():
    """判废的格不参与判定，也不被当成中性——那等于用无效数据投了一票。"""
    rows = [_row("lru", 2.0, 1000, 0.2, preemptions=50), _row("arc", 2.0, 100, 0.1)]
    verdict = classify_comparison(compare_policies(rows, baseline="lru", candidate="arc"))
    assert verdict == {"verdict": "no_valid_cell", "cells": 0}


# --- 热度迁移 trace ------------------------------------------------------------


def test_shift_trace_flips_the_prefix_family_mix_between_phases():
    requests = build_trace(_spec("shift"), target_working_set_blocks=800, seed=1)
    phase1 = Counter(r.family for r in requests if r.phase == 0)
    phase2 = Counter(r.family for r in requests if r.phase == 1)
    assert phase1["session"] > phase1["shared"], phase1
    assert phase2["shared"] > phase2["session"], phase2
    # 两段都在同一段时间窗内，且一次性流量占比不变（只有 session/shared 换位）
    assert {r.phase for r in requests} == {0, 1}
    assert all(len(r.prompt) % BS == 0 for r in requests)


def test_shift_trace_reaches_the_target_working_set():
    for target in (200, 800):
        requests = build_trace(_spec("shift"), target_working_set_blocks=target, seed=2)
        assert working_set_blocks(requests, BS) >= target
