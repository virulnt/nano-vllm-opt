"""bench_serving 测量方法的纯函数验证：不建引擎、不碰 GPU。

被测的是「这张表测的到底是不是它声称的那个东西」：引擎旋钮是否与并发阶梯解耦、
分位数是否由汇合后的逐请求样本算出、峰值指标是否被中位数抹平、瓶颈判定是否只由
实测遥测决定。这些错了都不会抛异常，只会安静地产出一张看起来正常的错表。
"""

import argparse

import pytest

from tests.benchmarks.bench_serving import (
    _DEFAULT_MAX_NUM_BATCHED_TOKENS,
    _DEFAULT_MAX_NUM_SEQS,
    _merge_repeat_samples,
    _utilization_fields,
    _worker_failure_status,
    capacity_consistency,
    classify_bottleneck,
    format_eviction_decision_scaling,
    next_refinement_concurrency,
    pooled_latency_stats,
    repeat_spread,
    resolve_engine_knobs,
    resolve_workload,
    slo_bracket,
)


def _args(**overrides) -> argparse.Namespace:
    base = {
        "workload": None,
        # resolve_workload 已在 main 里把预设摊平；旋钮解析看到的一定是具体长度。
        "prompt_tokens": 512,
        "output_tokens": 256,
        "max_num_seqs": None,
        "max_num_batched_tokens": None,
        "max_model_len": None,
        "kvcache_block_size": 16,
    }
    base.update(overrides)
    return argparse.Namespace(**base)


def _ok(concurrency, **extra):
    return {"concurrency": concurrency, "status": "ok", "ttft_p99_s": 0.1, "tpot_p99_s": 0.02, **extra}


def _bad(concurrency, **extra):
    return {"concurrency": concurrency, "status": "ok", "ttft_p99_s": 9.0, "tpot_p99_s": 0.02, **extra}


# --- 引擎旋钮与并发阶梯解耦 ------------------------------------------------------


def test_engine_knobs_do_not_move_with_the_concurrency_ladder():
    args = _args()
    narrow = resolve_engine_knobs(args, [1, 4, 8])
    wide = resolve_engine_knobs(args, [1, 4, 8, 16, 32])

    # 这是本次改动的核心不变式：mnbt 决定 warmup 探测批形状，warmup 的 activation
    # 峰值又决定 KV 池块数；它一旦跟着 --concurrency 走，阶梯两端就不是同一个系统。
    assert narrow == wide
    assert narrow["max_num_batched_tokens"] == _DEFAULT_MAX_NUM_BATCHED_TOKENS
    assert narrow["max_num_seqs"] == _DEFAULT_MAX_NUM_SEQS


def test_engine_knobs_track_workload_length_only_through_max_model_len():
    short = resolve_engine_knobs(_args(prompt_tokens=512, output_tokens=256), [8])
    long = resolve_engine_knobs(_args(prompt_tokens=4096, output_tokens=256), [8])
    assert short["max_model_len"] == 512 + 256 + 16
    assert long["max_model_len"] == 4096 + 256 + 16
    assert short["max_num_batched_tokens"] == long["max_num_batched_tokens"]


def test_engine_knobs_reject_concurrency_above_max_num_seqs():
    with pytest.raises(SystemExit, match="小于最大并发"):
        resolve_engine_knobs(_args(max_num_seqs=8), [1, 8, 16])


def test_engine_knobs_reject_max_model_len_that_cannot_hold_the_workload():
    with pytest.raises(SystemExit, match="装不下"):
        resolve_engine_knobs(_args(prompt_tokens=4096, output_tokens=256, max_model_len=1024), [8])


# --- workload 解析 --------------------------------------------------------------


def test_engine_knobs_refuse_unresolved_workload():
    with pytest.raises(SystemExit, match="resolve_workload"):
        resolve_engine_knobs(_args(prompt_tokens=None, output_tokens=None), [8])


def test_workload_presets_and_custom_labels():
    assert resolve_workload(_args(prompt_tokens=None, output_tokens=None)) == ("short", 512, 256)
    assert resolve_workload(_args(workload="long", prompt_tokens=None, output_tokens=None)) == ("long", 4096, 256)
    # 显式长度撞上预设时仍标成预设名，避免同一组数字在两次运行里挂两个标签。
    assert resolve_workload(_args(prompt_tokens=4096, output_tokens=256)) == ("long", 4096, 256)
    assert resolve_workload(_args(prompt_tokens=1024, output_tokens=None)) == ("custom", 1024, 256)


def test_workload_preset_and_explicit_lengths_are_mutually_exclusive():
    with pytest.raises(SystemExit, match="互斥"):
        resolve_workload(_args(workload="long", prompt_tokens=512))


# --- 跨 wave 汇合的分位数 -------------------------------------------------------


def test_pooled_percentiles_come_from_every_request_not_from_wave_maxima():
    # 3 个 wave × 4 请求：每个 wave 的最大 TTFT 都是 1.0，逐 wave 算 p99 再取中位数
    # 会得到 1.0；汇合后 N=12，最近秩 p99 仍是 1.0，但 p50 必须落在真实中位数上。
    records = []
    for wave in range(3):
        records.extend(
            {"ttft_s": value, "tpot_mean_s": 0.01, "tpot_steady_mean_s": 0.01, "wave": wave}
            for value in (0.1, 0.2, 0.3, 1.0)
        )

    stats = pooled_latency_stats(records)

    assert stats["ttft_n"] == 12
    assert stats["ttft_p50_s"] == 0.2
    assert stats["ttft_p99_s"] == 1.0
    assert stats["ttft_mean_s"] == pytest.approx((0.1 + 0.2 + 0.3 + 1.0) / 4)


def test_pooled_percentiles_skip_missing_values_and_report_sample_count():
    records = [
        {"ttft_s": 0.5, "tpot_mean_s": None},
        {"ttft_s": None, "tpot_mean_s": 0.02},
        {"ttft_s": True, "tpot_mean_s": 0.04},  # bool 不是观测值
    ]
    stats = pooled_latency_stats(records)
    assert stats["ttft_n"] == 1
    assert stats["ttft_p99_s"] == 0.5
    assert stats["tpot_n"] == 2
    assert stats["tpot_steady_n"] == 0
    assert stats["tpot_steady_p50_s"] is None


def test_repeat_spread_needs_two_samples():
    samples = [{"ttft_p99_s": 0.4}, {"ttft_p99_s": 0.5}, {"ttft_p99_s": 0.42}]
    assert repeat_spread(samples, "ttft_p99_s") == pytest.approx(0.1)
    assert repeat_spread(samples[:1], "ttft_p99_s") is None
    assert repeat_spread(samples, "missing") is None


# --- 跨 wave 合并的聚合方式 -----------------------------------------------------


def test_peak_metrics_take_max_while_latency_takes_median():
    samples = [
        {"wall_s": 1.0, "preemptions": 0, "max_used_blocks": 10, "peak_mem_gb": 9.0},
        {"wall_s": 3.0, "preemptions": 8, "max_used_blocks": 300, "peak_mem_gb": 11.0},
        {"wall_s": 2.0, "preemptions": 0, "max_used_blocks": 12, "peak_mem_gb": 9.1},
    ]

    merged = _merge_repeat_samples(samples)

    # 中位数会把"三次里有一次抢占了 8 次"读成"从没抢占过"，而那一次正是瓶颈证据。
    assert merged["preemptions"] == 8
    assert merged["max_used_blocks"] == 300
    assert merged["peak_mem_gb"] == 11.0
    assert merged["wall_s"] == 2.0


# --- 驱逐决策候选规模 ------------------------------------------------------------


def test_eviction_decision_scaling_groups_samples_by_candidate_count():
    report = format_eviction_decision_scaling(
        [
            {"eviction_decision_samples": [{"candidates": 4, "elapsed_us": 10.0}, {"candidates": 4, "elapsed_us": 30.0}]},
            {"eviction_decision_samples": [{"candidates": 12, "elapsed_us": 50.0}]},
        ]
    )

    assert "| 4 | 10.0 | 30.0 | 2 |" in report
    assert "| 12 | 50.0 | 50.0 | 1 |" in report
    assert format_eviction_decision_scaling([{}]) == ""


# --- 瓶颈判定 ------------------------------------------------------------------


def test_utilization_fields_use_the_real_pool_and_budget_as_denominator():
    row = {"max_used_blocks": 450, "max_total_scheduled_tokens": 8192}
    fields = _utilization_fields(row, kv_blocks=600, max_num_batched_tokens=8192)
    assert fields["kv_utilization_peak"] == pytest.approx(0.75)
    assert fields["token_budget_utilization_peak"] == pytest.approx(1.0)


def test_utilization_fields_stay_missing_without_telemetry():
    fields = _utilization_fields({}, kv_blocks=600, max_num_batched_tokens=8192)
    assert fields == {"kv_utilization_peak": None, "token_budget_utilization_peak": None}


@pytest.mark.parametrize(
    "row, expected",
    [
        ({"kv_utilization_peak": 0.35, "token_budget_utilization_peak": 1.0, "preemptions": 0}, "token_budget_bound"),
        ({"kv_utilization_peak": 0.99, "token_budget_utilization_peak": 0.2, "preemptions": 0}, "kv_bound"),
        # 抢占只可能因 KV 不足触发，故它单独就足以判定 kv_bound。
        ({"kv_utilization_peak": 0.4, "token_budget_utilization_peak": 0.2, "preemptions": 7}, "kv_bound"),
        (
            {"kv_utilization_peak": 0.95, "token_budget_utilization_peak": 0.98, "preemptions": 0},
            "kv_and_token_budget_bound",
        ),
        ({"kv_utilization_peak": 0.3, "token_budget_utilization_peak": 0.2, "preemptions": 0}, "unsaturated"),
        ({"kv_utilization_peak": 0.3}, "unknown"),
        ({}, "unknown"),
    ],
)
def test_classify_bottleneck_is_mechanical(row, expected):
    assert classify_bottleneck(row) == expected


# --- 跨格 KV 池一致性 -----------------------------------------------------------


def test_capacity_consistency_tolerates_measurement_noise():
    # 同配置各格实测仍有约 0.3% 漂移（warmup 的 activation 峰值不是逐字节确定的）；
    # 逐字节相等会把每次运行都标成不一致，噪声会淹没真正的漂移信号。
    noisy = [_ok(1, kv_tokens_capacity=77536), _ok(2, kv_tokens_capacity=77744)]
    result = capacity_consistency(noisy)
    assert result["consistent"] is True
    assert result["relative_spread"] == pytest.approx(208 / 77744)
    assert result["capacities"] == [77536, 77744]


def test_capacity_consistency_flags_drifting_kv_pools():
    drifted = [
        _ok(1, kv_tokens_capacity=34832, env_occupied_bytes=1_000_000_000),
        _ok(8, kv_tokens_capacity=33000, env_occupied_bytes=2_800_000_000),
    ]
    result = capacity_consistency(drifted)
    assert result["consistent"] is False
    assert result["capacities"] == [33000, 34832]
    assert result["relative_spread"] == pytest.approx(1832 / 34832)
    assert result["env_occupied_spread_bytes"] == 1_800_000_000

    same = [_ok(1, kv_tokens_capacity=34832), _ok(8, kv_tokens_capacity=34832)]
    assert capacity_consistency(same)["consistent"] is True
    # 失败格没有容量可比，不能因此判成不一致。
    assert capacity_consistency([{"concurrency": 1, "status": "engine_failed:x"}])["consistent"] is True


# --- SLO 边界细化 ---------------------------------------------------------------


def test_slo_bracket_reports_both_sides_of_the_boundary():
    rows = [_ok(1), _ok(8), _bad(16), _bad(32)]
    assert slo_bracket(rows, ttft_ms=500, tpot_ms=30) == (8, 16)
    # 没有失败格时右端必须保持缺失，不能补成阶梯最大值。
    assert slo_bracket([_ok(1), _ok(8)], ttft_ms=500, tpot_ms=30) == (8, None)
    assert slo_bracket([_bad(1)], ttft_ms=500, tpot_ms=30) == (None, None)


def test_refinement_bisects_inside_the_bracket_and_stops_when_adjacent():
    rows = [_ok(8), _bad(16)]
    assert next_refinement_concurrency(rows, ttft_ms=500, tpot_ms=30) == 12

    rows.append(_ok(12))
    assert next_refinement_concurrency(rows, ttft_ms=500, tpot_ms=30) == 14

    # 边界夹到相邻整数即收敛；再多跑一格也回答不了更细的问题。
    assert next_refinement_concurrency([_ok(12), _bad(13)], ttft_ms=500, tpot_ms=30) is None
    # 不外推：没有失败格时不能凭空往上加并发。
    assert next_refinement_concurrency([_ok(8)], ttft_ms=500, tpot_ms=30) is None


# --- 失败格的可诊断性 -----------------------------------------------------------


def test_worker_failure_status_keeps_the_tail_where_the_exception_is():
    # run_worker 抛出的是 rc + 完整 STDOUT + 完整 STDERR，异常在最末尾。从头截断只会
    # 留下 rc 和一段无信息的启动日志，失败格就变成不可诊断的。
    error = RuntimeError(
        "worker 失败 rc=1\n--- STDOUT ---\n" + "启动噪声 " * 200 + "\n--- STDERR ---\nValueError: 真正的原因"
    )

    status = _worker_failure_status(error)

    assert status.startswith("worker_failed:...")
    assert status.endswith("ValueError: 真正的原因")
    assert len(status) <= len("worker_failed:...") + 300


def test_worker_failure_status_keeps_short_messages_whole():
    status = _worker_failure_status(RuntimeError("worker 失败 rc=1"))
    assert status == "worker_failed:worker 失败 rc=1"
