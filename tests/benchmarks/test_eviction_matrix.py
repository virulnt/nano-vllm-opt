"""驱逐评测矩阵装配单测（纯 CPU：对照映射与表格格式化，不跑引擎）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tests.benchmarks.eviction_matrix import (
    MODES,
    engine_kwargs_for,
    format_perf,
    format_quality,
)


def test_mode_mapping_covers_spec_baselines():
    # spec 4.1 四组对照一一对应
    assert set(MODES) == {"full", "sliding", "sink_recent", "paged"}
    assert engine_kwargs_for("full", 2048) == {}
    sliding = engine_kwargs_for("sliding", 2048)
    assert sliding["kv_eviction_strategy"] == "oldest"
    assert sliding["kv_eviction_protect_sink"] is False
    sink = engine_kwargs_for("sink_recent", 2048)
    assert sink["kv_eviction_strategy"] == "oldest"
    assert sink["kv_eviction_protect_sink"] is True
    paged = engine_kwargs_for("paged", 4096)
    assert paged["kv_eviction_strategy"] == "score"
    assert paged["kv_eviction_budget_tokens"] == 4096


def test_format_perf_renders_ok_and_oom_cells():
    rows = [
        {"mode": "full", "length": 4096, "status": "ok",
         "tpot_steady_mean_s": 0.030, "peak_seq_blocks": 17,
         "peak_pool_blocks": 17, "evicted_blocks": 0, "freed_blocks": 0,
         "output_tok_s": 33.0, "batch": 1},
        {"mode": "paged", "length": 4096, "status": "ok",
         "tpot_steady_mean_s": 0.024, "peak_seq_blocks": 9,
         "peak_pool_blocks": 9, "evicted_blocks": 8, "freed_blocks": 8,
         "output_tok_s": 41.0, "batch": 1},
        {"mode": "paged", "length": 8192, "status": "oom:xx"},
    ]
    text = format_perf(rows, ["full", "paged"], [4096, 8192])
    assert "OOM" in text
    assert "30.0" in text and "24.0" in text
    assert "解引用口径" in text and "显存口径" in text


def test_format_quality_uses_full_as_denominator():
    rows = [
        {"mode": "full", "length": 4096, "depth": 0.5, "status": "ok",
         "accuracy": 0.8},
        {"mode": "paged", "length": 4096, "depth": 0.5, "status": "ok",
         "accuracy": 0.6},
        {"mode": "sliding", "length": 4096, "depth": 0.5, "status": "oom:x"},
    ]
    text = format_quality(rows, ["full", "paged", "sliding"])
    assert "0.75" in text  # 0.6 / 0.8 恢复率
    assert "OOM" in text
