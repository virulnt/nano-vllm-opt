"""Stage 3 benchmark 实验协议：run manifest、结构化结果落盘与数据指纹（Task 0）。

这层的目的只有一个：任何一份 Stage 3 数字，都必须能回答"在哪个 revision、哪块卡、
哪个 seed、哪份数据上跑出来的"。答不上来的运行不允许被标记为正式结果。

运行: pytest tests/benchmarks/test_protocol.py -v
"""

import json
import math
import os
import sys
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest

from benchmarks.protocol import (
    OPERATOR_ATTRIBUTION_CONFIG_PATH,
    OperatorAttributionConfig,
    STAGE3_CONFIG_PATH,
    RunManifest,
    build_run_manifest,
    config_fingerprint,
    fingerprint_dataset,
    load_benchmark_config,
    load_operator_attribution_config,
    manifest_path_for,
    write_attribution_rows,
    write_result_document,
    write_json_atomic,
    write_jsonl_atomic,
)
from benchmarks.timing import AttributionRow
from myvllm.quant.artifact import QuantConfigError


def _manifest(**overrides) -> RunManifest:
    base = dict(
        git_revision="abc1234",
        git_dirty_files=("myvllm/quant/artifact.py",),
        artifact_path=None,
        artifact_triple=None,
        gpu_name="NVIDIA GeForce RTX 4070 SUPER",
        driver_version="580.00",
        torch_version="2.8.0+cu128",
        triton_version="3.4.0",
        cuda_version="12.8",
        seed=1234,
        dataset_fingerprint="a" * 64,
        warmup=25,
        repeats=100,
        command=("python", "-m", "benchmarks.stage3_w8a8"),
        created_at="2026-07-21T00:00:00+00:00",
        benchmark_config={"seed": 1234},
        config_fingerprint=config_fingerprint({"seed": 1234}),
    )
    base.update(overrides)
    return RunManifest(**base)


# --- 正式结果判定 -------------------------------------------------------------


def test_manifest_with_full_environment_is_official():
    manifest = _manifest()
    assert manifest.missing_for_official() == ()
    assert manifest.is_official


def test_dirty_worktree_does_not_block_official():
    """Stage 3 全程不自动 commit，工作区必然是脏的；脏不能等于结果不正式。"""
    assert _manifest(git_dirty_files=("a.py", "b.py")).is_official


@pytest.mark.parametrize(
    "field,empty",
    [
        ("gpu_name", ""),
        ("driver_version", ""),
        ("torch_version", ""),
        ("triton_version", ""),
        ("cuda_version", ""),
        ("git_revision", ""),
        ("dataset_fingerprint", ""),
        ("seed", None),
        ("command", ()),
    ],
)
def test_missing_environment_or_seed_is_not_official(field, empty):
    """缺环境/seed/数据指纹 => 只能作为探索性数字，不能进正式结论表。"""
    manifest = _manifest(**{field: empty})
    assert field in manifest.missing_for_official()
    assert not manifest.is_official


def test_manifest_json_roundtrip():
    manifest = _manifest()
    assert RunManifest.from_json(manifest.to_json()) == manifest


def test_manifest_json_marks_official_flag():
    """落盘的 JSON 自带 official 标记，读结果的人不必自己重算判定规则。"""
    assert _manifest().to_json()["official"] is True
    assert _manifest(seed=None).to_json()["official"] is False


@pytest.mark.parametrize(
    "field,bad",
    [
        ("dataset_fingerprint", "not-a-sha"),
        ("config_fingerprint", "z" * 64),
        ("seed", True),
        ("warmup", -1),
        ("repeats", True),
        ("command", ("",)),
        ("command", "python"),
        ("git_dirty_files", "a.py"),
        ("created_at", "2026-07-21T00:00:00"),
    ],
)
def test_manifest_rejects_invalid_reproducibility_field(field, bad):
    """非空不代表有效：坏 hash、bool seed 和无时区时间都不能混成正式结果。"""
    with pytest.raises(QuantConfigError) as exc:
        _manifest(**{field: bad})
    assert field in str(exc.value)


def test_manifest_allows_missing_official_fields_but_marks_unofficial():
    """采集不到环境时仍允许写探索结果；缺失与格式错误是两种不同状态。"""
    manifest = _manifest(
        git_revision="",
        gpu_name="",
        driver_version="",
        torch_version="",
        triton_version="",
        cuda_version="",
        seed=None,
        dataset_fingerprint="",
        command=(),
    )
    assert not manifest.is_official


def test_manifest_from_json_rejects_tampered_derived_official_flag():
    payload = _manifest().to_json()
    payload["official"] = False
    with pytest.raises(QuantConfigError) as exc:
        RunManifest.from_json(payload)
    assert "official" in str(exc.value)


def test_manifest_from_json_rejects_unknown_field():
    payload = _manifest().to_json()
    payload["future_field"] = "silently ignored"
    with pytest.raises(QuantConfigError) as exc:
        RunManifest.from_json(payload)
    assert "future_field" in str(exc.value)


def test_build_run_manifest_reads_repo_and_config():
    """真实构造：至少 git revision、命令行、seed、配置指纹要落到位。"""
    config = load_benchmark_config(STAGE3_CONFIG_PATH)
    manifest = build_run_manifest(config, dataset_fingerprint="c" * 64)
    assert len(manifest.git_revision) >= 7
    assert manifest.seed == config["seed"]
    assert manifest.command[0]
    assert len(manifest.config_fingerprint) == 64
    assert manifest.dataset_fingerprint == "c" * 64


def test_build_run_manifest_does_not_coerce_invalid_override():
    """调用方传错计数类型时直接拒绝，不能用 int() 静默截断后伪装成合法配置。"""
    config = load_benchmark_config(STAGE3_CONFIG_PATH)
    with pytest.raises(QuantConfigError) as exc:
        build_run_manifest(config, dataset_fingerprint="c" * 64, warmup=1.5)
    assert "warmup" in str(exc.value)


def test_build_run_manifest_records_artifact_triple(tmp_path):
    """带 artifact 跑时必须记录三元组，否则事后无法确认用的是哪一版权重。"""
    from myvllm.quant.artifact import ARTIFACT_MANIFEST_FILENAME, dump_canonical_json

    payload = {
        "format_version": "0.1.0",
        "model_version": "Qwen3-4B@abc1234",
        "quant_version": "smoothquant-a0.5-v0.1.0",
        "kernel_version": "triton-int8-v1",
        "source_model": "/m",
        "source_revision": "abc1234",
        "created_at": "2026-07-21T00:00:00+00:00",
        "files": [{"name": "model.safetensors", "size_bytes": 1, "sha256": "0" * 64}],
    }
    dump_canonical_json(payload, tmp_path / ARTIFACT_MANIFEST_FILENAME)
    config = load_benchmark_config(STAGE3_CONFIG_PATH)
    manifest = build_run_manifest(
        config, artifact_path=tmp_path, dataset_fingerprint="c" * 64
    )
    assert manifest.artifact_triple == (
        "Qwen3-4B@abc1234",
        "smoothquant-a0.5-v0.1.0",
        "triton-int8-v1",
    )


def test_artifact_lineage_separates_int8_and_fp8_products(tmp_path):
    """两条 W8A8 血缘在 manifest 里必须可区分：format 是唯一的机器可读判据。"""
    from benchmarks.protocol import artifact_lineage

    for name, fmt in (("int8", "int-quantized"), ("fp8", "float-quantized")):
        model = tmp_path / name
        model.mkdir()
        (model / "config.json").write_text(json.dumps({
            "quantization_config": {
                "quant_method": "compressed-tensors", "format": fmt, "version": "0.17.1",
            }
        }), encoding="utf-8")
        assert artifact_lineage(model) == {
            "quant_method": "compressed-tensors", "format": fmt, "version": "0.17.1",
        }


@pytest.mark.parametrize("payload", ["{}", "not json", None])
def test_artifact_lineage_reports_plain_weights_as_all_none(tmp_path, payload):
    """原精度权重与读不到的目录都记全 None——本函数只描述身份，不承担判路。"""
    from benchmarks.protocol import artifact_lineage

    model = tmp_path / "m"
    model.mkdir()
    if payload is not None:
        (model / "config.json").write_text(payload, encoding="utf-8")
    assert artifact_lineage(model) == {
        "quant_method": None, "format": None, "version": None,
    }


# --- 数据指纹 ----------------------------------------------------------------


def test_fingerprint_dataset_is_stable_and_order_sensitive():
    """同样的记录同样的顺序 => 同样的指纹；换顺序 => 换指纹（评测集顺序会影响 PPL）。"""
    rows = [{"id": 1, "text": "甲"}, {"id": 2, "text": "乙"}]
    assert fingerprint_dataset(rows) == fingerprint_dataset(list(rows))
    assert fingerprint_dataset(rows) != fingerprint_dataset(rows[::-1])


def test_fingerprint_dataset_ignores_key_insertion_order():
    a = [{"id": 1, "text": "甲"}]
    b = [{"text": "甲", "id": 1}]
    assert fingerprint_dataset(a) == fingerprint_dataset(b)


def test_fingerprint_dataset_consumes_generator():
    rows = [{"id": i} for i in range(4)]
    assert fingerprint_dataset(r for r in rows) == fingerprint_dataset(rows)


def test_fingerprint_empty_dataset_is_distinct_constant():
    """空数据集必须有确定指纹，且不能与任何非空数据集撞上。"""
    assert len(fingerprint_dataset([])) == 64
    assert fingerprint_dataset([]) != fingerprint_dataset([{}])


# --- 结构化结果落盘 -----------------------------------------------------------


def test_write_jsonl_atomic_one_row_per_line(tmp_path):
    path = tmp_path / "raw.jsonl"
    rows = [{"m": 1, "us": 12.5}, {"m": 8, "us": 20.0}]
    write_jsonl_atomic(path, rows)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert [json.loads(l) for l in lines] == rows


def test_write_jsonl_atomic_is_byte_stable(tmp_path):
    rows = [{"b": 1, "a": 2}]
    p1, p2 = tmp_path / "1.jsonl", tmp_path / "2.jsonl"
    write_jsonl_atomic(p1, rows)
    write_jsonl_atomic(p2, [{"a": 2, "b": 1}])
    assert p1.read_bytes() == p2.read_bytes()


def test_write_jsonl_rejects_non_finite(tmp_path):
    """kernel 计时出现 inf/nan 说明测量本身坏了，不能安静写进结果事实源。"""
    path = tmp_path / "raw.jsonl"
    with pytest.raises(QuantConfigError):
        write_jsonl_atomic(path, [{"m": 1, "us": math.inf}])
    assert not path.exists()


def test_write_json_atomic_roundtrip(tmp_path):
    path = tmp_path / "summary.json"
    write_json_atomic(path, {"tok_s": 24.4})
    assert json.loads(path.read_text(encoding="utf-8")) == {"tok_s": 24.4}


# --- benchmark 配置 -----------------------------------------------------------


def test_stage3_config_is_loadable_and_complete():
    """配置文件是所有 Stage 3 脚本的唯一入口，字段缺失应当立刻暴露。"""
    config = load_benchmark_config(STAGE3_CONFIG_PATH)
    assert config["seed"] == 1234
    shapes = {s["name"]: (s["k"], s["n"]) for s in config["kernel_matrix"]["shapes"]}
    # 真实 Qwen3-4B 形状：hidden=2560、intermediate=9728、32 头 + 8 KV 头 × head_dim=128
    assert shapes == {
        "qkv": (2560, 6144),
        "o_proj": (4096, 2560),
        "gate_up": (2560, 19456),
        "down": (9728, 2560),
    }
    assert config["kernel_matrix"]["m_values"][0] == 1
    assert config["precision_gate"]["green_delta_ppl"] == 0.35


def test_load_benchmark_config_rejects_missing_key(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"seed": 1}), encoding="utf-8")
    with pytest.raises(QuantConfigError) as exc:
        load_benchmark_config(path)
    assert str(path) in str(exc.value)


def _write_bad_config(tmp_path, mutate) -> Path:
    payload = deepcopy(load_benchmark_config(STAGE3_CONFIG_PATH))
    mutate(payload)
    path = tmp_path / "bad-stage3.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "mutate,needle",
    [
        (lambda c: c.__setitem__("schema_version", "0.2.0"), "schema_version"),
        (lambda c: c.__setitem__("seed", True), "seed"),
        (lambda c: c["defaults"].__setitem__("warmup", -1), "defaults.warmup"),
        (
            lambda c: c["kernel_matrix"].__setitem__("repeats", 0),
            "kernel_matrix.repeats",
        ),
        (lambda c: c["dtypes"].append("float16"), "dtypes"),
        (
            lambda c: c["kernel_matrix"]["shapes"][0].__setitem__("k", 0),
            "kernel_matrix.shapes[0].k",
        ),
        (
            lambda c: c["calibration"]["alphas"].__setitem__(0, 1.5),
            "calibration.alphas[0]",
        ),
        (lambda c: c["precision_gate"].__setitem__("future_gate", 1), "future_gate"),
    ],
)
def test_load_benchmark_config_rejects_invalid_nested_contract(
    tmp_path, mutate, needle
):
    """配置在入口一次性校验，不能等 benchmark 跑到一半才以 KeyError 或错误口径失败。"""
    path = _write_bad_config(tmp_path, mutate)
    with pytest.raises(QuantConfigError) as exc:
        load_benchmark_config(path)
    assert str(path) in str(exc.value)
    assert needle in str(exc.value)


# --- operator attribution 配置与结果 ------------------------------------------


def _attribution_config_payload(model: Path) -> dict:
    return {
        "schema_version": 1,
        "model": str(model),
        "seed": 0,
        "warmup": 5,
        "repeats": 20,
        "prefill_tokens": [32, 128, 512, 2048],
        "decode_batches": [1, 2, 4, 8, 16],
        "decode_contexts": [2048, 8192, 16384],
        "baseline_labels": ["w8a8_fp16kv", "w8a8_int8kv"],
        "execution_modes": ["eager", "cuda_graph"],
    }


def test_operator_attribution_config_is_strict_and_manifest_fingerprintable():
    # require_model=False：这条用例校验的是仓库里那份配置的 schema 与指纹，
    # 不是本机有没有那份 checkpoint。CPU-only CI 上权重不存在，仍必须能判定配置合法。
    config = load_operator_attribution_config(
        OPERATOR_ATTRIBUTION_CONFIG_PATH, require_model=False
    )

    assert isinstance(config, OperatorAttributionConfig)
    assert config.model == Path(
        os.path.expanduser("~/huggingface/w8a8-community/llmc-a0.8")
    ).resolve()
    assert config.prefill_tokens == (32, 128, 512, 2048)
    payload = config.to_json()
    manifest = build_run_manifest(
        payload,
        warmup=config.warmup,
        repeats=config.repeats,
    )
    assert manifest.benchmark_config == payload
    assert manifest.config_fingerprint == config_fingerprint(payload)


def test_operator_attribution_config_rejects_unknown_fields(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    payload = _attribution_config_payload(model)
    payload["future_default"] = True
    path = tmp_path / "operator-attribution.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(QuantConfigError, match="future_default"):
        load_operator_attribution_config(path)


def test_operator_attribution_config_requires_checkpoint_by_default(tmp_path):
    # require_model 默认为 True 是运行路径的保护：缺 checkpoint 必须在跑任何昂贵
    # 工作前就炸，而不是等模型加载到一半。传 False 只放宽这一条存在性检查。
    missing = tmp_path / "absent-checkpoint"
    path = tmp_path / "operator-attribution.json"
    path.write_text(
        json.dumps(_attribution_config_payload(missing)), encoding="utf-8"
    )

    with pytest.raises(QuantConfigError, match="路径不存在"):
        load_operator_attribution_config(path)

    config = load_operator_attribution_config(path, require_model=False)
    assert config.model == missing.resolve()


def _failed_attribution_row(case_id: str) -> AttributionRow:
    return AttributionRow(
        schema_version=1,
        case_id=case_id,
        phase="decode",
        workload_path="paged_decode",
        execution_mode="eager",
        baseline_label="w8a8_int8kv",
        family="attention",
        subfamily=None,
        layer_count=36,
        dispatch_count=36,
        shape_signature={"batch": 1, "context": 2048},
        input_dtype="float16",
        weight_dtype="int8",
        kv_dtype="uint8",
        backend="triton",
        warmup=5,
        repeats=20,
        samples_us=(),
        median_us=None,
        p90_us=None,
        share=None,
        attributed_total_us=None,
        status="failed",
        error="CUDA out of memory",
    )


def test_write_attribution_rows_preserves_failed_rows(tmp_path):
    path = tmp_path / "operator-attribution.jsonl"

    write_attribution_rows(path, [_failed_attribution_row("decode-b1-c2048")])

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["case_id"] == "decode-b1-c2048"
    assert payload["status"] == "failed"
    assert payload["error"] == "CUDA out of memory"
    assert payload["samples_us"] == []


def test_write_attribution_rows_replaces_complete_file_on_repeat(tmp_path):
    path = tmp_path / "operator-attribution.jsonl"
    write_attribution_rows(path, [_failed_attribution_row("first")])

    write_attribution_rows(path, [_failed_attribution_row("second")])

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["case_id"] == "second"


def test_manifest_path_sits_next_to_result_with_stable_suffix(tmp_path):
    assert manifest_path_for(tmp_path / "kv-decode.json") == tmp_path / "kv-decode.manifest.json"
    # 结果文件换后缀（JSONL 也是结果事实源之一）不改变配对规则。
    assert manifest_path_for(tmp_path / "rows.jsonl") == tmp_path / "rows.manifest.json"


def test_write_result_document_emits_payload_and_run_identity(tmp_path):
    path = tmp_path / "kv-decode.json"
    rows = [{"batch": 1, "ctx": 2048, "ms": 0.074}]
    config = {"benchmark": "kv_decode_kernel_bench", "batches": [1], "contexts": [2048]}

    result, manifest_file = write_result_document(
        path, rows, config=config, warmup=5, repeats=50
    )

    assert result == path
    assert manifest_file == tmp_path / "kv-decode.manifest.json"
    # 结果的 schema 由调用方决定，本函数不得包装或改写。
    assert json.loads(result.read_text(encoding="utf-8")) == rows

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert manifest["benchmark_config"] == config
    assert manifest["config_fingerprint"] == config_fingerprint(config)
    assert manifest["warmup"] == 5 and manifest["repeats"] == 50
    assert manifest["command"] == list(sys.argv)
    assert RunManifest.from_json(manifest).to_json() == manifest
    # 「哪个 commit / 哪块卡 / 哪个 seed」三问必须有字段承接，缺一就答不上。
    for key in ("git_revision", "gpu_name", "torch_version", "triton_version",
                "cuda_version", "created_at"):
        assert key in manifest


def test_write_result_document_refuses_non_finite_and_leaves_no_partial_result(tmp_path):
    path = tmp_path / "rows.json"

    with pytest.raises(ValueError):
        write_result_document(
            path, [{"ms": math.inf}], config={"benchmark": "x"}
        )

    # 结果事实源要么完整正确要么不存在；manifest 先写不影响这一点。
    assert not path.exists()


def test_write_result_document_replaces_both_files_on_repeat(tmp_path):
    path = tmp_path / "rows.json"
    write_result_document(path, [{"run": 1}], config={"benchmark": "x", "n": 1})

    write_result_document(path, [{"run": 2}], config={"benchmark": "x", "n": 2})

    assert json.loads(path.read_text(encoding="utf-8")) == [{"run": 2}]
    manifest = json.loads(manifest_path_for(path).read_text(encoding="utf-8"))
    assert manifest["benchmark_config"]["n"] == 2
