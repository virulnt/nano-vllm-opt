"""Recovery 家族、子进程协议与报告渲染的纯函数测试（不需模型）。

运行: pytest tests/test_eval_recovery.py -v
"""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks.metrics import (
    parse_metric_key,
    recovery_pct,
    abs_delta,
    macro_recovery,
    worst_task_recovery,
)
from benchmarks.subprocess_quant import WorkerRequest


def test_parse_metric_key_with_filter_suffix():
    scores = {"acc_norm,none": 0.75, "acc_norm_stderr,none": 0.01}
    assert parse_metric_key(scores, "acc_norm,none") == 0.75


def test_recovery_and_delta():
    assert recovery_pct(0.80, 0.76) == pytest.approx(95.0)
    assert abs_delta(0.80, 0.76) == pytest.approx(-0.04)


def test_recovery_fp16_zero_is_nan():
    assert math.isnan(recovery_pct(0.0, 0.0))


def test_macro_recovery_skips_nan():
    # (0.8→0.4)=50%, (0.0→0.0)=nan 跳过 → 50
    assert macro_recovery([(0.8, 0.4), (0.0, 0.0)]) == 50.0


def test_worst_task_recovery():
    assert worst_task_recovery([(0.8, 0.8), (0.8, 0.4)]) == 50.0


def test_worker_request_roundtrip():
    req = WorkerRequest(operation="lm_eval", model_path="/m", quantization="w8a8",
                        config={"tasks": ["gsm8k"], "limit": 20})
    assert WorkerRequest.from_json(req.to_json()) == req


def test_build_recovery_table():
    from scripts.eval_recovery import build_recovery_table

    tasks = [{"name": "gsm8k", "metric": "exact_match,flexible-extract"},
             {"name": "hellaswag", "metric": "acc_norm,none"}]
    fp = {"gsm8k": {"exact_match,flexible-extract": 0.50},
          "hellaswag": {"acc_norm,none": 0.80}}
    w8 = {"gsm8k": {"exact_match,flexible-extract": 0.45},
          "hellaswag": {"acc_norm,none": 0.78}}
    table = build_recovery_table(fp, w8, tasks)
    row = table["rows"][0]
    assert row["task"] == "gsm8k" and row["fp16"] == 0.50 and row["w8a8"] == 0.45
    assert round(row["recovery"], 1) == 90.0
    assert round(table["macro_recovery"], 2) == round((90.0 + 97.5) / 2, 2)


def test_compare_scores_within_tolerance():
    from scripts.eval_adapter_parity import compare_scores

    tasks = [{"name": "hellaswag", "metric": "acc_norm,none"}]
    hf = {"hellaswag": {"acc_norm,none": 0.800}}
    nano = {"hellaswag": {"acc_norm,none": 0.805}}
    r = compare_scores(hf, nano, tasks, tol=0.02)
    assert r["passed"] is True
    assert abs(r["rows"][0]["abs_diff"] - 0.005) < 1e-9


def test_compare_scores_exceeds_tolerance():
    from scripts.eval_adapter_parity import compare_scores

    tasks = [{"name": "hellaswag", "metric": "acc_norm,none"}]
    hf = {"hellaswag": {"acc_norm,none": 0.80}}
    nano = {"hellaswag": {"acc_norm,none": 0.60}}
    assert compare_scores(hf, nano, tasks, tol=0.02)["passed"] is False


def test_build_kv_column_computes_recovery():
    """GSM8K INT8KV 列对齐 FP16 基线算 Recovery% 与 Δ。"""
    from scripts.eval_recovery import build_kv_column

    task = {"name": "gsm8k", "num_fewshot": 5, "metric": "exact_match,flexible-extract"}
    fp = {"gsm8k": {"exact_match,flexible-extract": 0.86}}
    w8 = {"gsm8k": {"exact_match,flexible-extract": 0.84}}
    col = build_kv_column(fp["gsm8k"], w8["gsm8k"], task, "w8a8_int8kv")
    assert col["fp16"] == 0.86
    assert col["label"] == "w8a8_int8kv"
    assert col["score"] == 0.84
    assert abs(col["delta"] - (-0.02)) < 1e-9
    assert abs(col["recovery"] - (0.84 / 0.86 * 100)) < 1e-6


def test_render_summary_contains_real_path_disclaimer_and_table():
    from scripts.eval_report import render_summary_md

    recovery = {"rows": [{"task": "gsm8k", "metric": "exact_match,flexible-extract",
                          "fp16": 0.5, "w8a8": 0.45, "delta": -0.05, "recovery": 90.0}],
                "macro_recovery": 90.0, "worst_recovery": 90.0,
                "profile": "regression", "sampled": True}
    fidelity = {"mean_kl": 0.002, "p95_kl": 0.01, "top1_agreement": 0.98}
    parity = {"passed": True, "tol": 0.02}
    md = render_summary_md(parity, recovery, fidelity)
    assert "int8_gemm" in md            # 真实路径声明
    assert "sampled" in md.lower()       # 诚实标注
    assert "gsm8k" in md and "90.0" in md
