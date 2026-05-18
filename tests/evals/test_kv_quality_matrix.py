import pytest

from benchmarks.kv_quality_matrix import build_gsm8k_rows, parse_lengths


def test_parse_lengths_preserves_order():
    assert parse_lengths("2048,4096,8192") == [2048, 4096, 8192]


@pytest.mark.parametrize("value", ["", "2048,0", "2048,2048", "2048,nope"])
def test_parse_lengths_rejects_invalid_grid(value):
    with pytest.raises(ValueError):
        parse_lengths(value)


def test_build_gsm8k_rows_keeps_all_kv_dtypes_and_baseline_delta():
    scores = {
        "fp16": {"gsm8k": {"exact_match,flexible-extract": 0.80}},
        "int8_per_token_head": {"gsm8k": {"exact_match,flexible-extract": 0.76}},
        "fp8_per_token_head": {"gsm8k": {"exact_match,flexible-extract": 0.72}},
    }
    rows = build_gsm8k_rows(scores)
    assert [row["kvcache_dtype"] for row in rows] == [
        "fp16", "int8_per_token_head", "fp8_per_token_head"
    ]
    assert rows[0]["delta_vs_fp16"] == 0.0
    assert rows[0]["recovery_vs_fp16_pct"] == 100.0
    assert rows[1]["delta_vs_fp16"] == pytest.approx(-0.04)
    assert rows[1]["recovery_vs_fp16_pct"] == pytest.approx(95.0)
    assert rows[2]["delta_vs_fp16"] == pytest.approx(-0.08)
