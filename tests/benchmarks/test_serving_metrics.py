"""`serving_metrics.py` 的纯函数契约测试：已知时间戳算例、边界输入与记账恒等式。"""

import math

import pytest

from tests.benchmarks.serving_metrics import (
    MIN_AGGREGATE_REQUESTS,
    MIN_SEED_REQUESTS,
    SCHEMA_VERSION,
    SchemaError,
    aggregate_seed_cells,
    bin_timeline,
    cell_metrics,
    e2e_s,
    failure_counts,
    filter_phase,
    itl_values_s,
    measurement_rates,
    meets_joint_slo,
    quantile,
    quantile_stats,
    request_tpot_s,
    sample_profile,
    slo_attainment,
    ttft_s,
    validate_record,
    validate_schema,
    wilson_interval,
)


def _record(**overrides):
    base = {
        "request_id": 0,
        "phase": "measurement",
        "planned_arrival_s": 30.0,
        "admitted_at_s": 30.01,
        "first_token_at_s": 30.12,
        "last_token_at_s": 31.25,
        "completed_at_s": 31.26,
        "token_delivery_offsets_s": [30.12, 30.14, 31.25],
        "delivery_chunk_sizes": [1, 1, 1],
        "num_output_tokens": 3,
        "finish_reason": "stop",
        "timed_out": False,
    }
    base.update(overrides)
    return base


# --- 1. TTFT / request TPOT / E2E / ITL 已知时间戳算例 --------------------------


def test_ttft_from_known_timestamps():
    assert ttft_s(_record()) == pytest.approx(0.12)


def test_request_tpot_from_known_timestamps():
    # (31.25 - 30.12) / (3 - 1) = 0.565
    assert request_tpot_s(_record()) == pytest.approx(0.565)


def test_e2e_from_known_timestamps():
    assert e2e_s(_record()) == pytest.approx(1.26)


def test_itl_from_known_delivery_offsets():
    values = itl_values_s(_record())
    assert values == pytest.approx([0.02, 1.11])


# --- 2. 单 token、零 token、未完成、timeout --------------------------------------


def test_request_tpot_null_for_single_token_output():
    record = _record(num_output_tokens=1, last_token_at_s=30.12, token_delivery_offsets_s=[30.12])
    assert request_tpot_s(record) is None


def test_ttft_none_for_zero_token_output():
    record = _record(num_output_tokens=0, first_token_at_s=None, last_token_at_s=None, token_delivery_offsets_s=[])
    assert ttft_s(record) is None
    assert request_tpot_s(record) is None
    assert e2e_s(record) is not None  # completed_at_s 仍在（例如空输出但正常 finish）


def test_e2e_none_for_uncompleted_request():
    record = _record(completed_at_s=None)
    assert e2e_s(record) is None


def test_timed_out_request_fails_joint_slo_even_with_good_ttft():
    record = _record(timed_out=True)
    assert meets_joint_slo(record, ttft_ms=500.0, tpot_ms=100.0) is False


# --- 3. 同 step 多 token 不插值，保留 chunk/burst --------------------------------


def test_itl_uses_real_delivery_events_not_interpolated_tokens():
    # 一个 step 产出 3 个 token，全部记为同一交付时刻；delivery_chunk_sizes 保留 burst 大小。
    record = _record(
        token_delivery_offsets_s=[30.12, 30.50],
        delivery_chunk_sizes=[3, 1],
        num_output_tokens=4,
        last_token_at_s=30.50,
    )
    assert itl_values_s(record) == pytest.approx([0.38])
    assert sum(record["delivery_chunk_sizes"]) == record["num_output_tokens"]


# --- 4. p50/p95/p99 与样本数 ------------------------------------------------------


def test_quantile_nearest_rank_no_interpolation():
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert quantile(values, 50) == 3.0
    assert quantile(values, 99) == 5.0
    assert quantile([], 50) is None


def test_quantile_stats_reports_n_and_method():
    stats = quantile_stats([1.0, 2.0, 3.0], prefix="ttft")
    assert stats["ttft_p50_s"] == 2.0
    assert stats["ttft_n"] == 3
    assert stats["ttft_quantile_method"] == "nearest_rank"
    empty = quantile_stats([], prefix="ttft")
    assert empty["ttft_n"] == 0
    assert empty["ttft_p50_s"] is None


# --- 5. 联合 SLO 及失败请求留在分母 ------------------------------------------------


def test_meets_joint_slo_requires_both_ttft_and_tpot():
    good = _record()  # ttft=0.12s, tpot=0.565s
    assert meets_joint_slo(good, ttft_ms=500.0, tpot_ms=1000.0) is True
    assert meets_joint_slo(good, ttft_ms=100.0, tpot_ms=1000.0) is False  # TTFT 120ms > 100ms
    assert meets_joint_slo(good, ttft_ms=500.0, tpot_ms=100.0) is False  # TPOT 565ms > 100ms


def test_single_token_output_only_judged_on_ttft():
    record = _record(num_output_tokens=1, last_token_at_s=30.12, token_delivery_offsets_s=[30.12])
    assert meets_joint_slo(record, ttft_ms=500.0, tpot_ms=1.0) is True


def test_slo_attainment_keeps_failed_requests_in_denominator():
    records = [
        _record(request_id=0),  # 通过
        _record(request_id=1, timed_out=True, first_token_at_s=None, completed_at_s=None),  # 失败
        _record(request_id=2, first_token_at_s=None, completed_at_s=None),  # 未首 token，失败
    ]
    result = slo_attainment(records, ttft_ms=500.0, tpot_ms=1000.0)
    assert result["slo_total"] == 3
    assert result["slo_ok"] == 1
    assert result["slo_attainment"] == pytest.approx(1 / 3)


def test_failure_counts_distinguishes_timeout_from_incomplete():
    records = [
        _record(request_id=0),
        _record(request_id=1, timed_out=True, completed_at_s=None),
        _record(request_id=2, completed_at_s=None, finish_reason=None),
    ]
    counts = failure_counts(records)
    assert counts["num_timed_out"] == 1
    assert counts["num_failed"] == 1


# --- 6. offered/admitted/completed/output/goodput 分母 ---------------------------


def test_measurement_rates_denominators():
    records = [
        _record(request_id=0),
        _record(
            request_id=1,
            admitted_at_s=None,
            first_token_at_s=None,
            last_token_at_s=None,
            completed_at_s=None,
            token_delivery_offsets_s=[],
            delivery_chunk_sizes=[],
            num_output_tokens=0,
        ),
    ]
    rates = measurement_rates(records, measurement_duration_s=2.0, ttft_ms=500.0, tpot_ms=1000.0)
    assert rates["offered_rate_req_s"] == pytest.approx(1.0)  # 2 offered / 2s
    assert rates["admitted_rate_req_s"] == pytest.approx(0.5)  # 1 admitted / 2s
    assert rates["completed_rate_req_s"] == pytest.approx(0.5)  # 1 completed / 2s
    assert rates["output_throughput_tok_s"] == pytest.approx(1.5)  # 3 tokens / 2s


def test_measurement_rates_excludes_drain_completion_and_delivery_from_window_rates():
    record = _record(
        planned_arrival_s=0.5,
        admitted_at_s=0.6,
        first_token_at_s=0.8,
        token_delivery_offsets_s=[0.8, 1.2],
        delivery_chunk_sizes=[1, 2],
        last_token_at_s=1.2,
        completed_at_s=1.3,
    )
    rates = measurement_rates(
        [record],
        measurement_duration_s=1.0,
        ttft_ms=500.0,
        tpot_ms=1000.0,
        measurement_start_s=0.0,
        measurement_end_s=1.0,
    )
    assert rates["offered_rate_req_s"] == pytest.approx(1.0)
    assert rates["admitted_rate_req_s"] == pytest.approx(1.0)
    assert rates["completed_rate_req_s"] == pytest.approx(0.0)
    assert rates["output_throughput_tok_s"] == pytest.approx(1.0)
    assert rates["request_goodput_req_s"] == pytest.approx(1.0)


def test_measurement_rates_rejects_nonpositive_duration():
    with pytest.raises(ValueError):
        measurement_rates([_record()], measurement_duration_s=0.0, ttft_ms=500.0, tpot_ms=100.0)


# --- 7. goodput 记账恒等式 --------------------------------------------------------


def test_goodput_bookkeeping_identity():
    records = [_record(request_id=i) for i in range(5)] + [
        _record(request_id=5, timed_out=True, first_token_at_s=None, completed_at_s=None)
    ]
    rates = measurement_rates(records, measurement_duration_s=10.0, ttft_ms=500.0, tpot_ms=1000.0)
    identity = rates["offered_rate_req_s"] * rates["slo_attainment"]
    assert rates["request_goodput_req_s"] == pytest.approx(identity)


def test_cell_metrics_includes_goodput_identity_and_failure_counts():
    records = [_record(request_id=i) for i in range(3)]
    cell = cell_metrics(records, measurement_duration_s=3.0, ttft_ms=500.0, tpot_ms=1000.0)
    assert cell["num_timed_out"] == 0
    assert cell["num_failed"] == 0
    assert cell["ttft_n"] == 3
    assert cell["request_goodput_req_s"] == pytest.approx(cell["offered_rate_req_s"] * cell["slo_attainment"])


# --- 8. Wilson interval 边界 ------------------------------------------------------


def test_wilson_interval_known_values():
    # 100% 达成、样本量 100：区间不会是 [1, 1]，下界应显著小于 1。
    low, high = wilson_interval(100, 100)
    assert high == pytest.approx(1.0)
    assert low < 1.0
    assert low > 0.9


def test_wilson_interval_zero_total_is_none():
    assert wilson_interval(0, 0) == (None, None)


def test_wilson_interval_rejects_successes_out_of_range():
    with pytest.raises(ValueError):
        wilson_interval(5, 3)


# --- 9. timeline binning 不把 drain 混入 measurement throughput -----------------


def _timeline_sample(**overrides):
    base = {
        "timestamp_s": 0.0,
        "phase": "measurement",
        "waiting_requests": 0,
        "running_requests": 1,
        "completed_requests_cumulative": 0,
        "output_tokens_cumulative": 0,
        "kv_used_blocks": 1,
        "kv_utilization": 0.1,
        "preemptions_cumulative": 0,
        "recomputed_prefill_tokens_cumulative": 0,
        "max_step_s": 0.01,
    }
    base.update(overrides)
    return base


def test_bin_timeline_separates_measurement_and_drain_phases():
    samples = [
        _timeline_sample(timestamp_s=0.0, phase="measurement", completed_requests_cumulative=0),
        _timeline_sample(timestamp_s=1.0, phase="measurement", completed_requests_cumulative=5),
        _timeline_sample(timestamp_s=2.0, phase="drain", completed_requests_cumulative=20),
    ]
    rows = bin_timeline(samples, bin_s=1.0)
    measurement_rows = filter_phase(rows, "measurement")
    drain_rows = filter_phase(rows, "drain")
    assert len(measurement_rows) == 2
    assert len(drain_rows) == 1
    # drain bin 的完成速率会包含收尾的跳变，不能被算进 measurement 吞吐里。
    assert drain_rows[0]["completed_rate_req_s"] == pytest.approx(15.0)
    assert all(row["completed_rate_req_s"] != pytest.approx(15.0) for row in measurement_rows if row["completed_rate_req_s"] is not None)


def test_bin_timeline_never_merges_two_phases_in_one_bin():
    rows = bin_timeline(
        [
            _timeline_sample(timestamp_s=0.10, phase="measurement", completed_requests_cumulative=1),
            _timeline_sample(timestamp_s=0.20, phase="drain", completed_requests_cumulative=2),
        ],
        bin_s=1.0,
    )
    assert [row["phase"] for row in rows] == ["measurement", "drain"]
    assert [row["completed_requests_cumulative"] for row in rows] == [1, 2]
    assert all(row["completed_rate_req_s"] is None for row in rows)


def test_bin_timeline_rejects_nonpositive_bin_width():
    with pytest.raises(ValueError):
        bin_timeline([_timeline_sample()], bin_s=0.0)


def test_bin_timeline_empty_input():
    assert bin_timeline([], bin_s=1.0) == []


# --- 10. 新 schema 接受、旧 schema 明确拒绝 --------------------------------------


def test_validate_schema_accepts_current_version():
    validate_schema({"schema_version": SCHEMA_VERSION, "rows": []})


def test_validate_schema_rejects_missing_or_old_version():
    with pytest.raises(SchemaError):
        validate_schema({"rows": []})
    with pytest.raises(SchemaError):
        validate_schema({"schema_version": "goodput_v0", "rows": []})


def test_validate_record_reports_missing_fields():
    with pytest.raises(SchemaError):
        validate_record({"request_id": 0})
    validate_record(_record())  # 不抛出


# --- 跨 seed 聚合与样本门槛 --------------------------------------------------------


def test_sample_profile_confirmation_threshold():
    assert sample_profile(per_seed_counts=[MIN_SEED_REQUESTS] * 10) == "confirmation"
    assert sample_profile(per_seed_counts=[MIN_SEED_REQUESTS] * 2) == "exploratory"
    assert sample_profile(per_seed_counts=[MIN_SEED_REQUESTS] * 10, declared_profile="scan") == "exploratory"
    assert sample_profile(per_seed_counts=[MIN_SEED_REQUESTS - 1] * 20) == "exploratory"
    assert sum([MIN_SEED_REQUESTS - 1] * 20) >= MIN_AGGREGATE_REQUESTS  # 总量够但单 seed 不够
    assert sample_profile(per_seed_counts=[]) == "exploratory"


def test_aggregate_seed_cells_pools_records_and_sums_duration():
    seed_a = {"records": [_record(request_id=i) for i in range(3)], "measurement_duration_s": 3.0}
    seed_b = {"records": [_record(request_id=i) for i in range(2)], "measurement_duration_s": 2.0}
    aggregate = aggregate_seed_cells([seed_a, seed_b], ttft_ms=500.0, tpot_ms=1000.0)
    assert aggregate["num_seeds"] == 2
    assert aggregate["ttft_n"] == 5
    assert aggregate["offered_rate_req_s"] == pytest.approx(5 / 5.0)
    assert aggregate["sample_profile"] == "exploratory"  # 远低于 1000 条门槛


def test_aggregate_seed_cells_requires_at_least_one_seed():
    with pytest.raises(ValueError):
        aggregate_seed_cells([], ttft_ms=500.0, tpot_ms=1000.0)


def test_aggregate_seed_cells_rejects_nonpositive_duration():
    with pytest.raises(ValueError):
        aggregate_seed_cells(
            [{"records": [_record()], "measurement_duration_s": 0.0}], ttft_ms=500.0, tpot_ms=1000.0
        )


def test_bin_timeline_takes_peak_for_transient_swap_queues_and_last_for_counters():
    """transient 队列取 bin 内峰值：它们衡量「同时有多少请求不可调度」，均值会抹平尖峰。"""
    rows = bin_timeline(
        [
            _timeline_sample(
                timestamp_s=0.1,
                swapping_out_requests=3,
                swapped_requests=1,
                restoring_requests=0,
                swap_preemptions_cumulative=3,
                swap_overflow_recompute_cumulative=0,
            ),
            _timeline_sample(
                timestamp_s=0.9,
                swapping_out_requests=0,
                swapped_requests=4,
                restoring_requests=2,
                swap_preemptions_cumulative=5,
                swap_overflow_recompute_cumulative=1,
            ),
        ],
        bin_s=1.0,
    )
    assert len(rows) == 1
    assert rows[0]["swapping_out_requests_max"] == 3
    assert rows[0]["swapped_requests_max"] == 4
    assert rows[0]["restoring_requests_max"] == 2
    # 累计量取 bin 内最后一个样本，与既有 preemptions_cumulative 同口径。
    assert rows[0]["swap_preemptions_cumulative"] == 5
    assert rows[0]["swap_overflow_recompute_cumulative"] == 1


def test_bin_timeline_defaults_swap_gauges_for_timelines_recorded_before_the_axis():
    """recompute 档与历史 JSON 没有这些键；缺省为 0 而不是 KeyError。"""
    rows = bin_timeline([_timeline_sample(timestamp_s=0.0)], bin_s=1.0)
    assert rows[0]["swapping_out_requests_max"] == 0
    assert rows[0]["swapped_requests_max"] == 0
    assert rows[0]["restoring_requests_max"] == 0
    assert rows[0]["swap_preemptions_cumulative"] == 0
    assert rows[0]["swap_overflow_recompute_cumulative"] == 0
