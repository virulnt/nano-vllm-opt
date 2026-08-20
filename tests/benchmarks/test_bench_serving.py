"""唯一 serving CLI 的 CPU 契约：cell 展开、payload、样本门槛与 schema 拒绝。"""

import argparse

import pytest

from tests.benchmarks.bench_serving import (
    SCHEMA_VERSION,
    _cell_config,
    _stage_from_args,
    expand_cells,
    main,
    format_rate_table,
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
    assert cfg["engine_kwargs"] == {"attention_backend": "triton", "operator_backend": "cutlass"}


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
