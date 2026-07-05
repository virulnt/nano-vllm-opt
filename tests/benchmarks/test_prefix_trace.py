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
    compare_policies,
    gate2_verdict,
    hit_capture,
)
from tests.benchmarks.prefix_trace import (
    TraceSpec,
    build_trace,
    oracle_reuse_tokens,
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
    assert stats["hit_capture_ratio"] == pytest.approx(48 / 64)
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


def _row(policy, pressure, lost, ttft, workload="scan"):
    return {
        "status": "ok",
        "policy": policy,
        "workload": workload,
        "pressure": pressure,
        "num_requests_submitted": 100,
        "preemptions": 0,
        "hit_capture_ratio": 0.5,
        "lost_reuse_tokens": lost,
        "ttft_p50_s": ttft,
    }


def test_gate2_passes_only_when_wa_never_regresses_and_sometimes_wins():
    rows = [
        _row("lru", 2.0, 1000, 0.20),
        _row("wa", 2.0, 800, 0.18),
        _row("lru", 4.0, 2000, 0.40),
        _row("wa", 4.0, 2000, 0.40),
    ]
    comparison = compare_policies(rows, baseline="lru", candidate="wa")
    assert [c["lost_token_reduction"] for c in comparison] == [pytest.approx(0.2), pytest.approx(0.0)]
    verdict = gate2_verdict(comparison)
    assert verdict["passed"] is True
    assert verdict["cells"] == 2

    regressed = rows[:2] + [_row("lru", 4.0, 2000, 0.40), _row("wa", 4.0, 2400, 0.44)]
    assert gate2_verdict(compare_policies(regressed, baseline="lru", candidate="wa"))["passed"] is False


def test_gate2_reports_no_verdict_when_every_high_pressure_cell_is_discarded():
    rows = [
        {**_row("lru", 2.0, 1000, 0.2), "preemptions": 50},
        _row("wa", 2.0, 800, 0.18),
    ]
    verdict = gate2_verdict(compare_policies(rows, baseline="lru", candidate="wa"))
    assert verdict == {"passed": False, "reason": "no_valid_scan_high_pressure_cell", "cells": 0}


def test_low_pressure_cells_do_not_decide_gate2():
    rows = [_row("lru", 0.5, 1000, 0.2), _row("wa", 0.5, 10, 0.1)]
    verdict = gate2_verdict(compare_policies(rows, baseline="lru", candidate="wa"))
    assert verdict["cells"] == 0, "0.5× 下 cache 够大，不构成 Gate 2 的证据"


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
