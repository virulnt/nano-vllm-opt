"""CPU 全矩阵驱动的正确性：自变量隔离、判废、四分类与去重（不需要 GPU）。

矩阵本身只是把 `prefix_sim.replay` 跑很多遍，真正会出错的是**汇总**：哪些格算可比、
差值怎么算、几个数字算几个样本。这些错一次就会让整张表读出反方向的结论，所以逐条钉住。
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tests.benchmarks.prefix_matrix import (
    MatrixSpec,
    cell_is_valid,
    compare_across_topologies,
    main,
    mechanism_summary,
    run_matrix,
    summarize,
)
from tests.benchmarks.prefix_trace import TRACE_KINDS

BS = 16


def _small_matrix(**overrides) -> MatrixSpec:
    base = dict(
        policies=("legacy", "lru", "arc"),
        workloads=("scan",),
        pressures=(1.0, 2.0),
        topology_seeds=(0, 1),
        target_working_set_blocks=200,
        block_size=BS,
        hold_s=1.0,
    )
    base.update(overrides)
    return MatrixSpec(**base)


# --- 自变量隔离 ------------------------------------------------------------------


def test_one_trace_is_shared_across_every_pressure_and_policy():
    """压力与策略都不许换 trace——这是整张表可比的前提。

    压力靠缩块池得到，策略靠换 `free_block_ids` 得到；两者都不碰请求流。若哪天有人
    把压力改回「加大目标工作集」，指纹会立刻分叉，这条用例先红。
    """
    rows = run_matrix(_small_matrix())
    by_topology: dict[int, set] = {}
    for row in rows:
        by_topology.setdefault(row["topology_seed"], set()).add(
            (row["trace_fingerprint"], row["num_requests"], row["oracle_tokens"])
        )
    assert by_topology, "矩阵不能为空"
    for topology_seed, seen in by_topology.items():
        assert len(seen) == 1, f"topology {topology_seed} 的各格看到了不同的 trace：{seen}"

    # 块池确实随压力变小，且只随压力变
    pools = {(r["pressure"], r["topology_seed"]): r["num_blocks"] for r in rows}
    for topology_seed in by_topology:
        assert pools[(1.0, topology_seed)] > pools[(2.0, topology_seed)]


@pytest.mark.parametrize("workload", TRACE_KINDS)
def test_different_topologies_really_are_different_traces_for_every_workload(workload):
    rows = run_matrix(_small_matrix(workloads=(workload,)))
    fingerprints = {r["topology_seed"]: r["trace_fingerprint"] for r in rows}
    assert len(set(fingerprints.values())) == len(fingerprints), fingerprints


def test_default_matrix_covers_every_trace_family():
    """报告的 5 × 4 × 10 × 3 扫描必须由默认 CLI 真正执行。"""
    assert MatrixSpec().workloads == TRACE_KINDS


def test_derived_prefill_never_claims_to_be_measured():
    """CPU 侧没有引擎，prefill 只能推导。字段名必须让报告读者看得出这件事。"""
    row = run_matrix(_small_matrix(policies=("lru",), pressures=(2.0,), topology_seeds=(0,)))[0]
    assert row["required_prefill_tokens"] == row["total_prompt_tokens"] - row["hit_tokens"]
    assert row["ideal_prefill_tokens"] == row["total_prompt_tokens"] - row["oracle_tokens"]
    assert not any(key.startswith("measured_") for key in row), sorted(row)


def test_an_unreachable_pressure_is_recorded_rather_than_skipped():
    """少一行和「跑了但没差别」在汇总表里长得一样，所以不能静默跳过。"""
    rows = run_matrix(_small_matrix(pressures=(1000.0,), topology_seeds=(0,)))
    assert rows and all(r["status"].startswith("pressure_unreachable") for r in rows)
    assert all(not cell_is_valid(r)[0] for r in rows)


# --- 判废 ------------------------------------------------------------------------


def test_retirements_discard_a_cell():
    """块池撑不住在飞请求时，测到的是容量压力而不是替换策略。"""
    assert cell_is_valid({"status": "ok", "retirements": 0}) == (True, "")
    assert cell_is_valid({"status": "ok", "retirements": 3}) == (False, "capacity_retirement")
    assert cell_is_valid({"status": "pressure_unreachable:x"}) == (False, "pressure_unreachable:x")


# --- 四分类 ----------------------------------------------------------------------


def _entry(topology_seed, baseline_capture, candidate_capture, *, lost_baseline=1000, fingerprint=None):
    lost_candidate = round(lost_baseline * (1 - (candidate_capture - baseline_capture)) if lost_baseline else 0)
    return {
        "topology_seed": topology_seed,
        "trace_fingerprint": fingerprint or f"fp{topology_seed}",
        "valid": True,
        "invalid_reason": "",
        "baseline_capture": baseline_capture,
        "candidate_capture": candidate_capture,
        "baseline_lost_tokens": lost_baseline,
        "candidate_lost_tokens": lost_candidate,
        "capture_delta": candidate_capture - baseline_capture,
        "lost_token_reduction": ((lost_baseline - lost_candidate) / lost_baseline) if lost_baseline else None,
    }


def test_a_lossless_baseline_must_not_swallow_a_candidate_regression():
    """判定量必须是捕获率差，不能是相对降幅。

    基线零损失时 `(lost_b - lost_c) / lost_b` 是 0/0，而「LRU 满分、候选让出一截」
    恰恰是最需要看清的一档——实测 session/2x 就是这个形状（LRU 100%、ARC 92.8%）。
    用相对降幅驱动判定会把整格当成「无数据」丢掉。
    """
    entries = [_entry(t, 1.0, 0.928, lost_baseline=0) for t in range(3)]
    assert all(e["lost_token_reduction"] is None for e in entries)
    verdict = summarize(entries)
    assert verdict["verdict"] == "regression"
    assert verdict["median_capture_delta"] == pytest.approx(-0.072)
    assert verdict["median_lost_token_reduction"] is None
    assert verdict["shapes_with_lossless_baseline"] == verdict["distinct_traces"]


def test_identical_traces_count_as_one_sample():
    """退化构造把 N 个 topology_seed 指到同一 trace 时，不能虚报样本量。

    不去重的话「0/5 退化」读起来像五次独立确认，实际只有一次；重放又是确定性的，
    那五个数字必然一模一样。
    """
    entries = [_entry(t, 1.0, 0.90, lost_baseline=0, fingerprint="same") for t in range(5)]
    verdict = summarize(entries)
    assert verdict["valid_topologies"] == 5, "原始格数如实保留"
    assert verdict["distinct_traces"] == 1, "样本量是独立形状数"
    assert verdict["losses"] == [0]
    assert verdict["min_capture_delta"] == verdict["max_capture_delta"]


def test_a_mixed_result_is_a_tradeoff_not_a_win():
    verdict = summarize([_entry(0, 0.5, 0.7), _entry(1, 0.5, 0.3), _entry(2, 0.5, 0.7)])
    assert verdict["verdict"] == "tradeoff"
    assert verdict["wins"] == [0, 2] and verdict["losses"] == [1]


def test_robust_win_requires_a_majority_and_a_clean_tail():
    assert summarize([_entry(t, 0.5, 0.7) for t in range(5)])["verdict"] == "robust_win"
    # 多数获益但有一个拓扑实质退化 → 取舍，不是胜利。尾部单独看是必要的
    mixed = [_entry(t, 0.5, 0.7) for t in range(4)] + [_entry(4, 0.5, 0.40)]
    assert summarize(mixed)["verdict"] == "tradeoff"
    # 少数获益、其余持平 → 不够格称稳定获益，但 wins 计数必须留着让人看见
    weak = [_entry(0, 0.5, 0.7)] + [_entry(t, 0.5, 0.505) for t in range(1, 5)]
    weak_verdict = summarize(weak)
    assert weak_verdict["verdict"] == "no_effect"
    assert weak_verdict["wins"] == [0]


def test_differences_below_the_material_threshold_are_no_effect():
    verdict = summarize([_entry(t, 0.5, 0.505) for t in range(3)])
    assert verdict["verdict"] == "no_effect"
    assert verdict["wins"] == [] and verdict["losses"] == []


def test_a_group_with_no_usable_topology_reports_it_instead_of_concluding():
    entries = [{"topology_seed": 0, "valid": False, "invalid_reason": "capacity_retirement", "capture_delta": None}]
    verdict = summarize(entries)
    assert verdict["verdict"] == "no_valid_topology"
    assert verdict["invalid_topologies"] == 1
    assert verdict["invalid_reasons"] == ["capacity_retirement"]


# --- 端到端汇总 ------------------------------------------------------------------


def test_comparison_pairs_within_a_topology_not_across_them():
    """跨拓扑取差值等于比较两份不同的 workload，那不是策略差异。"""
    rows = run_matrix(_small_matrix())
    comparison = compare_across_topologies(rows, baseline="lru", candidate="arc")
    assert comparison
    for cell in comparison:
        assert cell["valid_topologies"] > 0, cell
        for entry in cell["topologies"]:
            source = [r for r in rows if r["topology_seed"] == entry["topology_seed"] and r["pressure"] == cell["pressure"]]
            lru = next(r for r in source if r["policy"] == "lru")
            arc = next(r for r in source if r["policy"] == "arc")
            assert entry["baseline_lost_tokens"] == lru["lost_reuse_tokens"]
            assert entry["candidate_lost_tokens"] == arc["lost_reuse_tokens"]
            assert entry["capture_delta"] == pytest.approx(arc["capture_ratio"] - lru["capture_ratio"])


def test_mechanism_summary_exposes_the_arc_capacity_assumption():
    """结果指标只说赢没赢，机制指标说是不是按设计赢的。

    ARC 把 capacity 取作物理块总数，前提是淘汰时刻绝大多数块都在缓存里；这个前提
    不允许默认成立，必须有现场读数。
    """
    rows = run_matrix(_small_matrix(pressures=(2.0,)))
    summary = mechanism_summary(rows, policy="arc")
    assert summary
    for row in summary:
        assert row["capacity"] == row["capacity"]  # 非 NaN
        assert 0.0 <= row["used_ratio_at_eviction"] <= 1.0, row
        assert row["t1_size"] + row["t2_size"] <= row["capacity"]


def test_cli_refuses_a_serial_replay():
    """hold_s=0 退化成串行重放，legacy 与 LRU 几乎给出相同的 victim，测不出策略。"""
    with pytest.raises(SystemExit, match="hold-s 必须为正|--hold-s 必须为正"):
        main(["--hold-s", "0"])


def test_cli_rejects_unknown_axes():
    with pytest.raises(SystemExit, match="--policies"):
        main(["--policies", "lfu"])
    with pytest.raises(SystemExit, match="--workloads"):
        main(["--workloads", "nope"])
    with pytest.raises(SystemExit, match="--pressures"):
        main(["--pressures", "0"])
