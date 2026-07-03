"""基线配置表：三条评测链路共用的唯一定义处。"""
import pytest

from tests.benchmarks.baselines import ALL_LABELS, FP8_LABELS, LENGTHS, build_configs


def test_covers_the_two_by_two_of_weight_and_kv_precision():
    """权重精度 × KV 精度必须四格齐全——B2 缺列正是当初要补的缺口。"""
    configs = build_configs("/fp", "/w8")
    grid = {(c.quantization, c.kvcache_dtype) for c in configs}
    assert grid == {
        (None, "fp16"), ("w8a8", "fp16"), (None, "int8"), ("w8a8", "int8"),
    }
    assert [c.code for c in configs] == ["B0", "B1", "B2", "B3"]


def test_weight_source_maps_to_the_right_path():
    configs = {c.label: c for c in build_configs("/fp", "/w8")}
    assert configs["fp16"].model_path == "/fp"
    assert configs["bf16_int8kv"].model_path == "/fp"      # B2 用原精度权重
    assert configs["w8a8_fp16kv"].model_path == "/w8"
    assert configs["w8a8_int8kv"].model_path == "/w8"


def test_int8_kv_flag_matches_dtype():
    from myvllm.engine.kv_quant import KVQuantMode, get_kv_quant_mode

    for config in build_configs("/fp", "/w8"):
        mode = get_kv_quant_mode(config.kvcache_dtype)
        assert config.int8_kv == (mode is KVQuantMode.INT8_PER_TOKEN_HEAD)


def test_int8_kv_flag_survives_canonical_spelling():
    """别名与规范名必须给出同一个判档结果（字符串比较会在这里失效）。"""
    from dataclasses import replace

    from tests.benchmarks.baselines import build_configs as _build

    alias = [c for c in _build("/fp", "/w8") if c.label == "w8a8_int8kv"][0]
    assert alias.int8_kv
    assert replace(alias, kvcache_dtype="int8_per_token_head").int8_kv


def test_label_subset_selects_and_preserves_order():
    configs = build_configs("/fp", "/w8", ["w8a8_int8kv", "fp16"])
    assert [c.label for c in configs] == ["fp16", "w8a8_int8kv"]


def test_unknown_label_rejected_rather_than_silently_dropped():
    with pytest.raises(ValueError, match="未知基线标签"):
        build_configs("/fp", "/w8", ["b2"])


def test_length_grid_reaches_native_32k_context():
    assert LENGTHS == [2048, 4096, 8192, 16384, 32768]
    assert ALL_LABELS == [
        "fp16", "w8a8_fp16kv", "bf16_int8kv", "w8a8_int8kv", "w8a8_fp8_fp16kv",
    ]
    assert FP8_LABELS == ["w8a8_fp8_fp16kv"]


def test_fp8_baseline_absent_until_its_artifact_path_is_given():
    """FP8 是第三条血缘（float-quantized），没有产物路径时不能拿 INT8 顶替。"""
    assert all(c.label != "w8a8_fp8_fp16kv" for c in build_configs("/fp", "/w8"))
    configs = build_configs("/fp", "/w8", fp8="/fp8")
    b4 = [c for c in configs if c.label == "w8a8_fp8_fp16kv"]
    assert len(b4) == 1
    assert (b4[0].code, b4[0].model_path, b4[0].quantization, b4[0].kvcache_dtype) == (
        "B4", "/fp8", "w8a8_fp8", "fp16",
    )
    assert not b4[0].int8_kv


def test_naming_fp8_baseline_without_path_errors_rather_than_dropping_it():
    """点名了却拿回四格结果，会把「没跑」读成「跑了但没差别」。"""
    with pytest.raises(ValueError, match="需要 --fp8"):
        build_configs("/fp", "/w8", ["fp16", "w8a8_fp8_fp16kv"])
