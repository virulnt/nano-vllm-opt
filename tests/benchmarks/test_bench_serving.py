"""唯一 serving CLI 的 CPU 契约：cell 展开、payload、样本门槛与 schema 拒绝。"""

import argparse

import pytest

from tests.benchmarks.bench_serving import (
    SCHEMA_VERSION,
    _cell_config,
    _stage_from_args,
    _validate_hybrid_prefix_stages,
    _validate_hybrid_swap_budgets,
    expand_cells,
    format_rate_table,
    main,
    render_payload,
)
from tests.benchmarks.serving_common import StageSpec
from tests.benchmarks.serving_metrics import SchemaError


def _args(**overrides):
    base = {
        "model": "/ckpt/base",
        "quantization": "none",
        "kvcache_dtype": "fp16",
        "attention_backend": "triton",
        "operator_backend": "cutlass",
        "kv_eviction_min_retained_tokens": None,
        "kv_eviction_strategy": "score",
        "kv_eviction_recent_window": 32,
        "preemption_recovery": "recompute",
        "hybrid_swap_max_checkpoints": 1,
        "hybrid_swap_host_bytes": None,
        "hybrid_state_host_bytes": 0,
        "hybrid_state_host_staging_slots": 2,
        "hybrid_state_host_lookup": "1",
        "hybrid_state_host_sync_restore": "0",
        "hybrid_state_cache_slots": 8,
        "hybrid_state_cache_interval": 4096,
        "enable_prefix_cache": "1",
        "traffic_pattern": "unique",
        "revisit_docs": 6,
        "revisit_prefix_tokens": None,
        "warmup_duration_s": 10.0,
        "measurement_duration_s": 120.0,
        "drain_timeout_s": 60.0,
        "timeline_bin_s": 1.0,
        "prompt_tokens": 512,
        "output_tokens": 256,
        "gpu_memory_utilization": 0.9,
        "kvcache_block_size": 16,
        "enforce_eager": "1",
        "slo_ttft_ms": 500.0,
        "slo_tpot_ms": 30.0,
        "max_num_seqs": None,
        "max_num_batched_tokens": None,
        "max_model_len": None,
    }
    base.update(overrides)
    return argparse.Namespace(**base)


def _record(request_id=0):
    return {
        "request_id": request_id,
        "phase": "measurement",
        "planned_arrival_s": 10.0,
        "admitted_at_s": 10.01,
        "first_token_at_s": 10.02,
        "last_token_at_s": 10.04,
        "completed_at_s": 10.05,
        "token_delivery_offsets_s": [10.02, 10.04],
        "delivery_chunk_sizes": [1, 1],
        "num_output_tokens": 2,
        "finish_reason": "stop",
        "timed_out": False,
    }


def test_expand_cells_covers_each_stage_rate_seed_once():
    fp16 = _stage_from_args(_args())
    int8 = StageSpec(**{**fp16.to_json(), "label": "int8", "quantization": "w8a8"})
    cells = expand_cells([fp16, int8], [2.0, 4.0], [0, 1])
    assert len(cells) == 8
    assert {(stage.label, rate, seed) for stage, rate, seed in cells} == {
        (label, rate, seed) for label in ("default", "int8") for rate in (2.0, 4.0) for seed in (0, 1)
    }
    with pytest.raises(ValueError, match="重复"):
        expand_cells([fp16], [2.0, 2.0], [0])


def test_cell_config_passes_every_open_loop_and_engine_value_to_worker():
    args = _args()
    cfg = _cell_config(args, _stage_from_args(args), 4.0, 7)
    assert cfg["offered_rate_req_s"] == 4.0
    assert cfg["seed"] == 7
    assert cfg["warmup_duration_s"] == 10.0
    assert cfg["measurement_duration_s"] == 120.0
    assert cfg["drain_timeout_s"] == 60.0
    assert cfg["timeline_bin_s"] == 1.0
    assert cfg["engine_kwargs"] == {
        "attention_backend": "triton",
        "operator_backend": "cutlass",
        "preemption_recovery": "recompute",
        "hybrid_swap_max_checkpoints": 1,
        "hybrid_state_host_bytes": 0,
        "hybrid_state_host_staging_slots": 2,
        "hybrid_state_host_lookup": True,
        "hybrid_state_host_sync_restore": False,
        "hybrid_state_cache_slots": 8,
        "hybrid_state_cache_interval": 4096,
        "enable_prefix_cache": True,
    }


@pytest.mark.parametrize("budget", [None, 0, -1])
def test_serving_rejects_swap_stage_without_positive_host_budget(budget):
    stage = _stage_from_args(
        _args(preemption_recovery="hybrid_swap", hybrid_swap_host_bytes=budget)
    )
    with pytest.raises(SystemExit, match="swap_host_bytes"):
        _validate_hybrid_swap_budgets([stage])


def test_hybrid_prefix_controls_require_a_real_host_pool():
    from dataclasses import replace

    stage = replace(_stage_from_args(_args()), hybrid_state_host_lookup=False)
    with pytest.raises(SystemExit, match="需要正数 host_bytes"):
        _validate_hybrid_prefix_stages([stage])
    _validate_hybrid_prefix_stages([replace(stage, hybrid_state_host_bytes=2**30)])


def test_cell_config_propagates_explicit_swap_host_budget():
    args = _args(
        preemption_recovery="hybrid_swap",
        hybrid_swap_max_checkpoints=8,
        hybrid_swap_host_bytes=2**31,
    )
    cfg = _cell_config(args, _stage_from_args(args), 4.0, 7)
    assert cfg["engine_kwargs"]["preemption_recovery"] == "hybrid_swap"
    assert cfg["engine_kwargs"]["hybrid_swap_max_checkpoints"] == 8
    assert cfg["engine_kwargs"]["hybrid_swap_host_bytes"] == 2**31


def test_render_payload_requires_new_schema_and_keeps_failed_seed_visible():
    payload = {
        "schema_version": SCHEMA_VERSION,
        "stages": [
            {
                "label": "FP16",
                "rates": [
                    {
                        "offered_rate_req_s": 2.0,
                        "seeds": [{"status": "worker_failed:boom"}],
                        "aggregate": None,
                    }
                ],
            }
        ],
    }
    text = render_payload(payload)
    assert "0/1" in text
    assert "Open-loop serving" in text
    with pytest.raises(SchemaError):
        render_payload({"stages": []})


def test_rate_table_reports_all_new_latency_and_rate_columns():
    aggregate = {
        "sample_profile": "exploratory",
        "offered_rate_req_s": 2.0,
        "admitted_rate_req_s": 2.0,
        "completed_rate_req_s": 1.0,
        "request_goodput_req_s": 2.0,
        "output_throughput_tok_s": 4.0,
        "ttft_p50_s": 0.02,
        "ttft_p95_s": 0.02,
        "ttft_p99_s": 0.02,
        "request_tpot_p50_s": 0.02,
        "request_tpot_p95_s": 0.02,
        "request_tpot_p99_s": 0.02,
        "e2e_p50_s": 0.05,
        "e2e_p95_s": 0.05,
        "e2e_p99_s": 0.05,
        "itl_p50_s": 0.02,
        "itl_p95_s": 0.02,
        "itl_p99_s": 0.02,
        "slo_attainment": 1.0,
        "slo_ci_low": 0.2,
        "slo_ci_high": 1.0,
        "num_timed_out": 0,
    }
    entry = {"offered_rate_req_s": 2.0, "seeds": [{"status": "ok"}], "aggregate": aggregate}
    text = format_rate_table("FP16", [entry])
    for label in ("offered", "admitted", "completed", "goodput", "TTFT", "req TPOT", "E2E", "ITL"):
        assert label in text


def test_confirmation_rejects_insufficient_seeds_before_building_an_engine():
    with pytest.raises(SystemExit, match="至少需要 3 个 seed"):
        main(["--model", "/not-used", "--profile", "confirmation", "--seeds", "0"])


def test_render_payload_adds_pressure_evidence_table():
    payload = {
        "schema_version": SCHEMA_VERSION,
        "stages": [
            {
                "label": "FP16",
                "rates": [
                    {
                        "offered_rate_req_s": 2.0,
                        "seeds": [{"status": "ok"}],
                        "aggregate": {
                            "sample_profile": "exploratory",
                            "queue_p50": 1.0,
                            "queue_p95": 2.0,
                            "queue_end": 0.0,
                            "kv_utilization_peak": 0.5,
                            "preemptions": 1,
                            "recomputed_prefill_tokens": 16,
                            "max_step_s": 0.01,
                            "num_failed": 0,
                        },
                    }
                ],
            }
        ],
    }
    assert "Pressure evidence" in render_payload(payload)


def test_pressure_summary_separates_real_swaps_from_overflow_recompute():
    """overflow 不为零意味着该格已被重算污染，不能当作纯 swap 结果引用。"""
    from tests.benchmarks.bench_serving import _pressure_summary

    seed_cells = [
        {
            "swap_preemptions": 6,
            "swap_overflow_recompute": 2,
            "swap_failures": 0,
            "swap_out_bytes": 4096,
            "preemptions": 8,
            "recomputed_prefill_tokens": 512,
            "timeline": [
                {"phase": "measurement", "waiting_requests_mean": 1.0, "kv_utilization_max": 0.9,
                 "max_step_s": 0.05, "swapped_requests_max": 2},
                {"phase": "measurement", "waiting_requests_mean": 3.0, "kv_utilization_max": 0.95,
                 "max_step_s": 0.07, "swapped_requests_max": 5},
                # drain 阶段不得并入 measurement 窗口的读数。
                {"phase": "drain", "waiting_requests_mean": 0.0, "kv_utilization_max": 0.2,
                 "max_step_s": 0.01, "swapped_requests_max": 9},
            ],
        }
    ]
    summary = _pressure_summary(seed_cells)
    assert summary["swap_preemptions"] == 6
    assert summary["swap_overflow_recompute"] == 2
    assert summary["swap_failures"] == 0
    assert summary["swap_out_bytes"] == 4096
    assert summary["swapped_requests_peak"] == 5


def test_pressure_summary_reports_zero_swap_evidence_for_the_recompute_arm():
    from tests.benchmarks.bench_serving import _pressure_summary

    summary = _pressure_summary(
        [{"preemptions": 3, "recomputed_prefill_tokens": 256, "timeline": [
            {"phase": "measurement", "waiting_requests_mean": 2.0, "kv_utilization_max": 0.8, "max_step_s": 0.04}
        ]}]
    )
    assert summary["swap_preemptions"] == 0
    assert summary["swapped_requests_peak"] == 0
    assert summary["recomputed_prefill_tokens"] == 256
