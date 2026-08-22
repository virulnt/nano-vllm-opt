"""V3-A 参数扫描入口的纯 CPU 契约。"""

import pytest

from tests.benchmarks.hybrid_prefix_sweep import build_grid, cell_key, format_table
from tests.benchmarks.hybrid_prefix_trace import _percentile


def test_staged_grid_covers_controls_shapes_and_concurrency_without_full_product():
    budget = 2 * 1024**3
    cells = build_grid(host_budget=budget)

    assert len(cells) == 28
    assert len({cell_key(cell) for cell in cells}) == len(cells)
    assert {(cell["doc_blocks"], cell["host_bytes"]) for cell in cells if "shape" in cell["stages"]} == {
        (blocks, host) for blocks in (1, 8, 16, 32) for host in (0, budget)
    }
    assert {(cell["max_num_seqs"], cell["host_bytes"]) for cell in cells if "concurrency" in cell["stages"]} == {
        (seqs, host) for seqs in (1, 2) for host in (0, budget)
    }
    sync = [cell for cell in cells if cell["sync"]]
    assert len(sync) == 1
    assert sync[0]["host_bytes"] == budget
    assert {cell["host_staging_slots"] for cell in cells if "staging" in cell["stages"]} == {1, 2, 4}


def test_nearest_rank_percentile_is_exact_and_rejects_invalid_fraction():
    values = list(range(1, 13))
    assert _percentile(values, 0.5) == 6
    assert _percentile(values, 0.95) == 12
    assert _percentile([], 0.95) != _percentile([], 0.95)  # NaN
    with pytest.raises(ValueError, match="fraction"):
        _percentile(values, 1.01)


def test_rendered_sweep_keeps_latency_sample_counts_visible():
    row = {
        "stages": ["sync"],
        "docs": 2,
        "doc_blocks": 8,
        "shared_prefix_tokens": 2048,
        "max_num_seqs": 2,
        "interval": 512,
        "slots": 2,
        "host_bytes": 2 * 1024**3,
        "host_checkpoints": 41,
        "host_staging_slots": 2,
        "sync": True,
        "status": "ok",
        "seed_wall_s": 2.0,
        "revisit_wall_s": 0.5,
        "revisit_ttft_median_s": 0.2,
        "revisit_ttft_p95_s": 0.4,
        "revisit_ttft_samples": 30,
        "revisit_tpot_median_s": 0.01,
        "revisit_tpot_p95_s": 0.02,
        "revisit_tpot_samples": 30,
        "revisit_reused_blocks": 16,
        "revisit_clamped_blocks": 0,
    }
    table = format_table([row])
    assert "TTFT p50" in table
    assert "TPOT p95" in table
    assert "  30" in table
