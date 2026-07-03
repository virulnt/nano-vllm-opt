"""Serving benchmark 的纯函数单测；不对性能数字设阈值。"""

import argparse

import pytest

from tests.benchmarks.bench_serving import (
    _config_for_manifest,
    _median_numeric,
    format_kv_dashboard,
    format_serving_table,
    max_ok_concurrency,
    parse_int_list,
)


def test_parse_int_list_rejects_empty_non_positive_and_duplicates():
    assert parse_int_list("1,4,8", name="concurrency") == [1, 4, 8]
    for text in ("", "0,1", "1,-2", "4,4", "a,1"):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_int_list(text, name="concurrency")


def test_median_numeric_only_merges_numeric_scalars():
    merged = _median_numeric(
        [
            {"output_tok_s": 10.0, "ttft_p50_s": 0.2, "status": "ok", "samples": [1]},
            {"output_tok_s": 14.0, "ttft_p50_s": 0.4, "status": "ok", "samples": [2]},
            {"output_tok_s": 12.0, "ttft_p50_s": 0.3, "status": "ok", "samples": [3]},
        ]
    )

    assert merged["output_tok_s"] == 12.0
    assert merged["ttft_p50_s"] == 0.3
    # 非数值字段保留第一份，避免合成一个不存在的嵌套样本。
    assert merged["status"] == "ok"
    assert merged["samples"] == [1]


def test_max_ok_concurrency_ignores_failed_boundary():
    rows = [
        {"concurrency": 1, "status": "ok"},
        {"concurrency": 4, "status": "ok"},
        {"concurrency": 8, "status": "run_failed:OOM"},
    ]

    assert max_ok_concurrency(rows) == 4


def test_serving_manifest_records_fp8_artifact_lineage(tmp_path):
    """FP8 没有 artifact_manifest.json 时也必须记录 format/version。"""
    model = tmp_path / "fp8"
    model.mkdir()
    (model / "config.json").write_text(
        '{"quantization_config":{"quant_method":"compressed-tensors",'
        '"format":"float-quantized","version":"0.17.1"}}',
        encoding="utf-8",
    )
    args = argparse.Namespace(
        model=str(model),
        quantization="w8a8_fp8",
        kvcache_dtype="fp16",
        attention_backend="triton",
        prompt_tokens=512,
        output_tokens=256,
        warmup_runs=1,
        repeats=3,
        seed=0,
        gpu_memory_utilization=0.9,
        max_num_seqs=None,
        max_num_batched_tokens=None,
        max_model_len=None,
        kvcache_block_size=16,
        enforce_eager="1",
        kv_eviction_budget_tokens=None,
        kv_eviction_strategy="score",
        kv_eviction_recent_window=32,
        kv_eviction_protect_sink="1",
    )

    config = _config_for_manifest(args, [1, 8, 32])

    assert config["lineage"] == {
        "quant_method": "compressed-tensors",
        "format": "float-quantized",
        "version": "0.17.1",
    }


def test_format_tables_keep_oom_evidence_and_capacity_columns():
    rows = [
        {
            "concurrency": 4,
            "status": "ok",
            "kv_bytes_per_token": 1024.0,
            "kv_tokens_capacity": 8192,
            "workload_sequence_capacity": 10,
            "kv_blocks": 512,
            "kv_block_bytes": 16384,
            "budget_bytes": 256 * 2**20,
            "weights_bytes": 4096 * 2**20,
            "env_occupied_bytes": 128 * 2**20,
            "ttft_p50_s": 0.1,
            "ttft_p99_s": 0.2,
            "tpot_p50_s": 0.01,
            "tpot_p99_s": 0.02,
            "tpot_steady_mean_s": 0.012,
            "output_tok_s": 100.0,
            "wall_s": 10.0,
            "peak_mem_gb": 9.5,
        },
        {"concurrency": 8, "status": "run_failed:CUDA out of memory"},
    ]

    dashboard = format_kv_dashboard(rows)
    serving = format_serving_table(rows)

    assert "最大完成并发（可能包含抢占）：4" in dashboard
    assert "1024" in dashboard
    assert "run_failed:CUDA out of memory" in dashboard
    assert "run_failed:CUDA out of memory" in serving
    assert "100.0" in serving
