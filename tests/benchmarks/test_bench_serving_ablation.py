"""bench_serving 消融汇总的纯函数验证：不建引擎、不碰 GPU。

被测的是判读逻辑而不是测量本身：SLO 判定、iso-interactivity 插值和阶梯解析算错了
都不会抛异常，只会安静地产出一张看起来正常的错表，故必须逐条钉住。
"""

import argparse
from types import SimpleNamespace

import pytest

from tests.benchmarks.bench_serving import (
    StageSpec,
    _engine_kwargs_for_stage,
    _merge_repeat_samples,
    _resolved_backend_fields,
    _ServingProbe,
    format_bottleneck_table,
    interactivity_tok_s,
    iso_interactivity_throughput,
    meets_slo,
    parse_stage_spec,
    render_payload,
    slo_capacity,
    slo_constrained_throughput,
    summarize_stage,
)

_DEFAULTS = StageSpec(
    label="default",
    model="/ckpt/base",
    quantization="none",
    kvcache_dtype="fp16",
    attention_backend="triton",
    operator_backend="cutlass",
    kv_eviction_min_retained_tokens=None,
    kv_eviction_strategy="score",
    kv_eviction_recent_window=32,
)


def _row(concurrency, *, tpot_mean=0.02, tput=100.0, ttft_p99=0.1, tpot_p99=0.02, **extra):
    return {
        "concurrency": concurrency,
        "status": "ok",
        "tpot_mean_s": tpot_mean,
        "output_tok_s": tput,
        "ttft_p99_s": ttft_p99,
        "tpot_p99_s": tpot_p99,
        **extra,
    }


def test_bottleneck_table_exposes_risk_chain_events():
    rendered = format_bottleneck_table(
        [
            _row(
                8,
                kv_utilization_peak=0.99,
                token_budget_utilization_peak=1.0,
                preemptions=2,
                recomputed_prefill_tokens=4096,
                critical_entries=1,
                lossy_reclaim_successes=3,
                preemptions_avoided=3,
                max_total_scheduled_tokens=8192,
                max_forward_seqs=8,
            )
        ]
    )

    assert "CRITICAL 进入" in rendered
    assert "reclaim 成功" in rendered
    assert "| 2 | 4096 | 1 | 3 | 3 |" in rendered


# --- stage 解析 ---------------------------------------------------------------


def test_stage_inherits_unspecified_keys():
    stage = parse_stage_spec("+W8A8:model=/ckpt/w8a8,quant=w8a8", _DEFAULTS)
    assert stage.label == "+W8A8"
    assert stage.model == "/ckpt/w8a8"
    assert stage.quantization == "w8a8"
    # 未写的键必须原样继承，否则消融就不是单变量了。
    assert stage.kvcache_dtype == _DEFAULTS.kvcache_dtype
    assert stage.operator_backend == _DEFAULTS.operator_backend


def test_stage_engine_kwargs_always_include_requested_backends():
    # Config 的 cutlass preset 会把 attention 解析成 cuda；即使 CLI 写的是默认
    # triton，也必须显式传入，不能靠省略字段表达请求。
    assert _engine_kwargs_for_stage(_DEFAULTS) == {
        "attention_backend": "triton",
        "operator_backend": "cutlass",
    }


def test_resolved_backend_fields_come_from_actual_config():
    config = SimpleNamespace(
        attention_backend="triton",
        operator_backend="cutlass",
        w8a8_int8_gemm_backend="cutlass",
        w8a8_int8_producer_backend="cuda",
        w8a8_fp8_gemm_backend="triton",
        w8a8_fp8_producer_backend="triton",
        decode_qkv_preprocess_backend="cuda",
        quantization="w8a8_int8",
    )
    fields = _resolved_backend_fields(
        config,
        requested_attention_backend="triton",
        requested_operator_backend="cutlass",
    )
    assert fields["attention_backend"] == "triton"
    assert fields["w8a8_int8_gemm_backend"] == "cutlass"
    assert fields["resolved_quantization"] == "w8a8_int8"
    assert "w8a8_fp8_gemm_backend" not in fields
    assert "w8a8_fp8_producer_backend" not in fields

    config.quantization = "w8a8_fp8"
    fp8_fields = _resolved_backend_fields(
        config,
        requested_attention_backend="triton",
        requested_operator_backend="cutlass",
    )
    assert fp8_fields["w8a8_fp8_gemm_backend"] == "triton"
    assert "w8a8_int8_gemm_backend" not in fp8_fields
    assert "w8a8_int8_producer_backend" not in fp8_fields

    config.attention_backend = "cuda"
    with pytest.raises(RuntimeError, match="请求与实际 Config 后端不一致"):
        _resolved_backend_fields(
            config,
            requested_attention_backend="triton",
            requested_operator_backend="cutlass",
        )


def test_stage_parses_eviction_ints_and_explicit_none():
    stage = parse_stage_spec("+驱逐:evict=4096,evict_window=64", _DEFAULTS)
    assert stage.kv_eviction_min_retained_tokens == 4096
    assert stage.kv_eviction_recent_window == 64
    assert parse_stage_spec("关驱逐:evict=none", stage).kv_eviction_min_retained_tokens is None


@pytest.mark.parametrize(
    "text",
    [
        "缺冒号 quant=w8a8",  # 没有标签分隔符
        ":quant=w8a8",  # 空标签
        "级:kvcache=int8",  # 未知键
        "级:quant=w9a9",  # 非法枚举值
        "级:evict=abc",  # 整数字段给了非整数
    ],
)
def test_stage_rejects_malformed_spec(text):
    # 静默忽略拼错的键会产出一张没人看得出错的消融表，必须显式报错。
    with pytest.raises(argparse.ArgumentTypeError):
        parse_stage_spec(text, _DEFAULTS)


# --- interactivity 与 iso 插值 -------------------------------------------------


def test_interactivity_is_reciprocal_of_tpot_mean():
    assert interactivity_tok_s({"tpot_mean_s": 0.025}) == pytest.approx(40.0)
    # 缺失、非正与布尔都不能当成有效观测。
    assert interactivity_tok_s({"tpot_mean_s": 0.0}) is None
    assert interactivity_tok_s({}) is None
    assert interactivity_tok_s({"tpot_mean_s": True}) is None


def test_iso_interpolates_between_bracketing_concurrency():
    # 并发 1 → 50 tok/s/user、100 tok/s；并发 8 → 25 tok/s/user、300 tok/s。
    rows = [_row(1, tpot_mean=0.02, tput=100.0), _row(8, tpot_mean=0.04, tput=300.0)]
    result = iso_interactivity_throughput(rows, 37.5)
    # 37.5 落在 50 与 25 的正中，线性插值应得 (100+300)/2。
    assert result["throughput"] == pytest.approx(200.0)
    assert result["reason"] is None
    assert result["bracket"] == [1, 8]


def test_iso_refuses_to_extrapolate_outside_measured_range():
    rows = [_row(1, tpot_mean=0.02, tput=100.0), _row(8, tpot_mean=0.04, tput=300.0)]
    above = iso_interactivity_throughput(rows, 80.0)
    below = iso_interactivity_throughput(rows, 10.0)
    assert above["throughput"] is None and above["reason"] == "target_above_measured"
    assert below["throughput"] is None and below["reason"] == "target_below_measured"


def test_iso_takes_pareto_reading_when_curve_is_not_monotonic():
    # 抢占会让吞吐随并发回落，同一 target 因此可能落进两段区间；应取吞吐更高的那段。
    rows = [
        _row(1, tpot_mean=0.02, tput=100.0),  # 50 tok/s/user
        _row(8, tpot_mean=0.04, tput=400.0),  # 25 tok/s/user
        _row(16, tpot_mean=0.02, tput=120.0),  # 50 tok/s/user，吞吐回落
    ]
    # 两段都含 30：前段插得 340（100→400 走 80%），后段插得 344（400→120 走 20%）。
    result = iso_interactivity_throughput(rows, 30.0)
    assert result["throughput"] == pytest.approx(344.0)
    assert result["bracket"] == [8, 16]


def test_iso_needs_two_ok_points():
    rows = [_row(1), {"concurrency": 8, "status": "engine_failed:OOM"}]
    assert iso_interactivity_throughput(rows, 40.0)["reason"] == "need_two_ok_concurrency_points"


# --- 服务探针 -----------------------------------------------------------------


def test_serving_probe_records_mixed_shape_and_eviction_deltas():
    class Scheduler:
        def __init__(self):
            self.waiting = [1, 2]
            self.running = [1]
            self.block_manager = SimpleNamespace(
                used_block_ids={3, 4},
                stats=SimpleNamespace(
                    prefix_cached_blocks_reused=2,
                    prefix_cached_blocks_overwritten=3,
                    pure_free_blocks_allocated=4,
                ),
            )
            self.stats = SimpleNamespace(
                evicted_blocks=3,
                freed_blocks=2,
                critical_entries=1,
                critical_steps=2,
                lossy_reclaim_attempts=2,
                lossy_reclaim_successes=1,
                preemptions=4,
                recomputed_prefill_tokens=768,
                preemptions_avoided=1,
                max_kv_utilization=0.97,
            )
            self.preempted = []
            self.calls = 0

        def schedule(self):
            self.calls += 1
            if self.calls == 1:
                # 更大的纯 prefill 不能污染后续记录的 mixed shape。
                return [SimpleNamespace(is_prefill=True, num_scheduled_tokens=512) for _ in range(8)], True
            return [
                SimpleNamespace(is_prefill=False, num_scheduled_tokens=1, num_cached_tokens=768),
                SimpleNamespace(is_prefill=True, num_scheduled_tokens=7),
            ], True

        def preempt(self, seq):
            self.preempted.append(seq)

    scheduler = Scheduler()
    stats = scheduler.stats
    engine = SimpleNamespace(scheduler=scheduler, eviction=SimpleNamespace(stats=stats))
    with _ServingProbe(engine) as probe:
        engine.scheduler.schedule()
        seqs, _ = engine.scheduler.schedule()
        engine.scheduler.preempt(seqs[0])
        stats.evicted_blocks += 2
        stats.freed_blocks += 1
        stats.lossy_reclaim_attempts += 1
        stats.lossy_reclaim_successes += 1
        stats.preemptions += 1
        stats.recomputed_prefill_tokens += 768
        scheduler.block_manager.stats.prefix_cached_blocks_overwritten += 2

    result = probe.to_json()
    assert result["mixed_prefill_steps"] == 1
    assert result["max_mixed_prefill_seqs"] == 1
    assert result["max_mixed_decode_seqs"] == 1
    assert result["max_mixed_total_query_tokens"] == 8
    assert result["max_mixed_query_tokens_per_seq"] == 7
    assert result["max_mixed_query_lengths"] == [1, 7]
    assert result["preemptions"] == 1
    # 单步 query token 峰值必须覆盖纯 prefill 步（8×512），只统计 mixed step 会漏掉它——
    # 而纯 prefill 波恰恰是 TTFT 的成因。
    assert result["max_total_scheduled_tokens"] == 4096
    # 抢占时该序列已缓存 768 token，这就是重预填充代价；deallocate 之后再读会是 0。
    assert result["recomputed_prefill_tokens"] == 768
    assert result["evicted_blocks"] == 2
    assert result["freed_blocks"] == 1
    assert result["lossy_reclaim_attempts"] == 1
    assert result["lossy_reclaim_successes"] == 1
    assert result["prefix_cached_blocks_overwritten"] == 2


def test_repeat_merge_keeps_mixed_shape_from_one_real_sample():
    samples = [
        {
            "wall_s": 1.0,
            "max_mixed_prefill_seqs": 1,
            "max_mixed_decode_seqs": 9,
            "max_mixed_total_query_tokens": 18,
            "max_mixed_query_tokens_per_seq": 9,
            "max_mixed_query_lengths": [1] * 9 + [9],
        },
        {
            "wall_s": 3.0,
            "max_mixed_prefill_seqs": 2,
            "max_mixed_decode_seqs": 2,
            "max_mixed_total_query_tokens": 20,
            "max_mixed_query_tokens_per_seq": 9,
            "max_mixed_query_lengths": [1, 1, 9, 9],
        },
        {
            "wall_s": 2.0,
            "max_mixed_prefill_seqs": 9,
            "max_mixed_decode_seqs": 1,
            "max_mixed_total_query_tokens": 10,
            "max_mixed_query_tokens_per_seq": 1,
            "max_mixed_query_lengths": [1] * 10,
        },
    ]

    merged = _merge_repeat_samples(samples)

    # total_q 的中间实测样本是第一项（18）；整组字段必须随它原子复制。
    assert merged["wall_s"] == 2.0
    assert merged["max_mixed_prefill_seqs"] == 1
    assert merged["max_mixed_decode_seqs"] == 9
    assert merged["max_mixed_total_query_tokens"] == 18
    assert merged["max_mixed_query_tokens_per_seq"] == 9
    assert merged["max_mixed_query_lengths"] == [1] * 9 + [9]


# --- SLO 容量 -----------------------------------------------------------------


def test_meets_slo_uses_p99_and_rejects_missing_percentiles():
    assert meets_slo(_row(1, ttft_p99=0.5, tpot_p99=0.03), ttft_ms=500, tpot_ms=30)
    assert not meets_slo(_row(1, ttft_p99=0.501), ttft_ms=500, tpot_ms=30)
    assert not meets_slo(_row(1, tpot_p99=0.031), ttft_ms=500, tpot_ms=30)
    assert not meets_slo({"concurrency": 1, "status": "ok"}, ttft_ms=500, tpot_ms=30)
    # 失败格不能因为没有分位数就被跳过判定。
    assert not meets_slo({"concurrency": 1, "status": "run_failed:x"}, ttft_ms=500, tpot_ms=30)


def test_slo_capacity_reports_ceiling_and_contiguity():
    rows = [_row(1), _row(8), _row(16, ttft_p99=2.0)]
    capacity = slo_capacity(rows, ttft_ms=500, tpot_ms=30)
    assert capacity["concurrency"] == 8
    assert capacity["contiguous"] is True

    # 中间格掉出 SLO：上限仍是 16，但不连续，不能当稳定容量引用。
    holed = [_row(1), _row(8, tpot_p99=0.9), _row(16)]
    holed_capacity = slo_capacity(holed, ttft_ms=500, tpot_ms=30)
    assert holed_capacity["concurrency"] == 16
    assert holed_capacity["contiguous"] is False


def test_slo_constrained_throughput_uses_best_passing_real_point():
    rows = [
        _row(1, tput=100.0, ttft_p99=0.1),
        _row(8, tput=350.0, ttft_p99=0.4, preemptions=2),
        _row(16, tput=300.0, ttft_p99=0.45, preemptions=8),
        _row(32, tput=500.0, ttft_p99=0.8),
    ]

    result = slo_constrained_throughput(rows, ttft_ms=500, tpot_ms=30)

    # C_SLO 是 16，但满足约束的最高实测吞吐落在 C=8；两者不能强行绑定。
    assert result == {"throughput": 350.0, "concurrency": 8}


def test_slo_constrained_throughput_rejects_missing_or_invalid_throughput():
    rows = [
        _row(1, tput=80.0),
        {"concurrency": 4, "status": "ok", "ttft_p99_s": 0.1, "tpot_p99_s": 0.02},
        _row(8, tput=True),
        _row(16, tput=999.0, tpot_p99=0.5),
    ]
    assert slo_constrained_throughput(rows, ttft_ms=500, tpot_ms=30) == {
        "throughput": 80.0,
        "concurrency": 1,
    }
    assert slo_constrained_throughput([], ttft_ms=500, tpot_ms=30) == {
        "throughput": None,
        "concurrency": None,
    }


def test_slo_capacity_is_zero_when_nothing_passes():
    rows = [
        _row(
            1,
            ttft_p99=9.0,
            eviction_status="triggered",
            evicted_blocks=3,
        )
    ]
    capacity = slo_capacity(rows, ttft_ms=500, tpot_ms=30)
    assert capacity == {"concurrency": 0, "contiguous": True, "num_passing": 0}
    summary = summarize_stage("+驱逐", None, rows, slo_ttft_ms=500, slo_tpot_ms=30, iso_target=40.0)
    assert summary["evicted_blocks_at_slo"] is None
    assert summary["eviction_status"] == "unknown"


# --- 阶段汇总与渲染 -------------------------------------------------------------


def test_summarize_keeps_slo_throughput_point_separate_from_capacity_ceiling():
    rows = [
        _row(
            1,
            tput=100.0,
            kv_bytes_per_token=1024,
            kv_tokens_capacity=8192,
            preemptions=0,
            eviction_status="eligible:no_evictions_observed",
            evicted_blocks=0,
        ),
        _row(
            8,
            tput=350.0,
            ttft_p99=0.4,
            preemptions=3,
            peak_mem_gb=9.5,
            eviction_status="triggered",
            evicted_blocks=8,
        ),
        _row(16, tput=300.0, ttft_p99=0.45, preemptions=40),
    ]
    summary = summarize_stage("+W8A8", None, rows, slo_ttft_ms=500, slo_tpot_ms=30, iso_target=40.0)
    assert summary["slo_max_concurrency"] == 16
    assert summary["slo_output_tok_s"] == 350.0
    assert summary["slo_throughput_concurrency"] == 8
    # 延迟、抢占与显存都必须来自吞吐最优的同一个实测格。
    assert summary["ttft_p99_at_slo_s"] == 0.4
    assert summary["preemptions_at_slo"] == 3
    assert summary["eviction_status"] == "triggered"
    assert summary["evicted_blocks_at_slo"] == 8
    assert summary["peak_mem_gb_at_slo"] == 9.5
    # KV 容量取第一个成功格；一致性由 capacity_consistency 单独证明，不靠假设。
    assert summary["kv_tokens_capacity"] == 8192
    assert summary["kv_capacity_consistent"] is True
    # 上限 16 之上没有实测的失败格，边界区间的右端必须保持缺失而不是补一个数。
    assert summary["slo_first_failing_concurrency"] is None


def test_render_marks_eviction_stage_that_cannot_trigger():
    rows = [
        _row(
            1,
            eviction_status="no-op:workload_within_retention_floor",
            evicted_blocks=0,
        ),
        _row(
            8,
            tpot_mean=0.04,
            tput=300.0,
            eviction_status="no-op:workload_within_retention_floor",
            evicted_blocks=0,
        ),
    ]
    rendered = render_payload(
        {"stages": [{"label": "+页级驱逐", "spec": None, "rows": rows}]},
        slo_ttft_ms=500,
        slo_tpot_ms=30,
        iso_target=40.0,
    )
    assert "no-op:workload_within_retention_floor" in rendered
    assert "没有发生页级驱逐" in rendered


def test_slo_tier_label_follows_the_thresholds_not_the_default():
    from tests.benchmarks.bench_serving import slo_tier_label

    assert "Interactive 档" in slo_tier_label(500.0, 30.0)
    # 同一份结果换档重渲染时脚注必须跟着变；写死 Interactive 会把结论的适用范围说错。
    assert "Server 档" in slo_tier_label(2000.0, 100.0)
    custom = slo_tier_label(800.0, 40.0)
    assert "自定义阈值" in custom and "MLPerf" in custom and "Interactive" not in custom


def test_render_payload_handles_both_shapes():
    rows = [_row(1), _row(8, tpot_mean=0.04, tput=300.0)]
    flat = render_payload(rows, slo_ttft_ms=500, slo_tpot_ms=30, iso_target=40.0)
    assert "Serving concurrency ladder" in flat
    assert "消融阶梯" not in flat

    staged = render_payload(
        {"stages": [{"label": "FP16 基线", "spec": None, "rows": rows}]},
        slo_ttft_ms=500,
        slo_tpot_ms=30,
        iso_target=40.0,
    )
    assert "消融阶梯" in staged
    assert "FP16 基线" in staged
    # 阈值口径必须随表落到输出里，脱离阈值的「满足 SLO 最大并发」无法解读。
    assert "TTFT p99 ≤ 500 ms" in staged
    assert "Interactive 档" in staged
    assert "SLO 约束输出吞吐" in staged
    assert "辅助等交互性截面" in staged
    assert "不是 goodput" in staged
