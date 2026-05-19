"""W8A8 量化产物 schema 与校验（Task 0）。

分层：schema round-trip（纯 CPU 无依赖）；拒绝路径（缺字段/未知枚举/未知大版本/
重复模块/ignored 与 fallback 冲突/三元组缺失）；文件级 hash 校验与规范化 JSON 稳定性。

这些用例全部不碰 GPU，也不碰 torch：协议层必须能在没有显卡的机器上被完整验证。

运行: pytest tests/test_quant_artifact.py -v
"""

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from myvllm.quant.artifact import (
    ACTIVATION_SCALE_DTYPE,
    ARTIFACT_MANIFEST_FILENAME,
    FORMAT_VERSION,
    QUANT_CONFIG_FILENAME,
    ArtifactFile,
    ArtifactManifest,
    CalibrationManifest,
    QuantArtifactError,
    QuantConfigError,
    W8A8QuantConfig,
    canonical_json_text,
    dump_canonical_json,
    load_artifact_manifest,
    load_quant_config,
    sha256_file,
    validate_artifact_files,
)


def _valid_quant_config_json() -> dict:
    return {
        "format_version": FORMAT_VERSION,
        "quant_method": "int8_w8a8",
        "weight_granularity": "per_channel",
        "act_granularity": "per_token",
        "zero_point": False,
        "pack_format": "row_major_int8",
        "weight_scale_dtype": "float16",
        "activation_scale_dtype": "float32",
        "ignored_modules": ["lm_head"],
        "fallback_modules": ["model.layers.0.mlp.down_proj"],
        "producer_fusion": ["rmsnorm_qkv", "silu_mul_down"],
    }


def _valid_manifest_json() -> dict:
    return {
        "format_version": FORMAT_VERSION,
        "model_version": "Qwen3-4B@abc1234",
        "quant_version": "smoothquant-a0.5-v0.1.0",
        "kernel_version": "triton-int8-v1",
        "source_model": "/home/u/huggingface/Qwen3-4B",
        "source_revision": "abc1234",
        "created_at": "2026-07-21T00:00:00+00:00",
        "files": [
            {
                "name": "model-00001-of-00001.safetensors",
                "size_bytes": 4,
                "sha256": "0" * 64,
            },
        ],
    }


# --- W8A8QuantConfig：合法 round-trip 与拒绝路径 -------------------------------


def test_quant_config_roundtrip(tmp_path):
    """写盘再读回必须得到完全相同的 dataclass，且列表字段固化为 tuple。"""
    payload = _valid_quant_config_json()
    cfg = W8A8QuantConfig.from_json(payload)
    assert cfg.ignored_modules == ("lm_head",)
    assert cfg.activation_scale_dtype == ACTIVATION_SCALE_DTYPE
    path = tmp_path / QUANT_CONFIG_FILENAME
    dump_canonical_json(cfg.to_json(), path)
    assert load_quant_config(path) == cfg


@pytest.mark.parametrize(
    "missing", ["quant_method", "zero_point", "ignored_modules", "pack_format"]
)
def test_quant_config_missing_field_rejected(missing):
    """缺任一必填字段必须报错并点名该字段，不允许用默认值补齐。"""
    payload = _valid_quant_config_json()
    payload.pop(missing)
    with pytest.raises(QuantConfigError) as exc:
        W8A8QuantConfig.from_json(payload)
    assert missing in str(exc.value)


def test_quant_config_unknown_field_rejected():
    """未知字段 = 未知语义，必须 fail-fast 而不是忽略。"""
    payload = _valid_quant_config_json()
    payload["rotation"] = {"kind": "hadamard"}
    with pytest.raises(QuantConfigError) as exc:
        W8A8QuantConfig.from_json(payload)
    assert "rotation" in str(exc.value)


@pytest.mark.parametrize(
    "field,bad",
    [
        ("quant_method", "int4_w4a8"),
        ("weight_granularity", "per_group"),
        ("act_granularity", "per_channel"),
        ("pack_format", "column_major_int8"),
        ("weight_scale_dtype", "float32"),
        ("activation_scale_dtype", "float16"),
        ("zero_point", True),
    ],
)
def test_quant_config_unknown_enum_rejected(field, bad):
    """v0.1 只支持唯一取值；任何别的取值都必须带上期望值与实际值报错。"""
    payload = _valid_quant_config_json()
    payload[field] = bad
    with pytest.raises(QuantConfigError) as exc:
        W8A8QuantConfig.from_json(payload)
    assert field in str(exc.value) and str(bad) in str(exc.value)


@pytest.mark.parametrize("version", ["1.0.0", "2.3.1"])
def test_quant_config_unknown_major_version_rejected(version):
    """大版本不认识时不得猜测其余字段语义。"""
    payload = _valid_quant_config_json()
    payload["format_version"] = version
    with pytest.raises(QuantConfigError) as exc:
        W8A8QuantConfig.from_json(payload)
    assert version in str(exc.value)


def test_quant_config_future_minor_version_rejected():
    """小版本更高意味着有本 loader 不认识的新能力（如 rotation），同样 fail-fast。"""
    payload = _valid_quant_config_json()
    payload["format_version"] = "0.9.0"
    with pytest.raises(QuantConfigError):
        W8A8QuantConfig.from_json(payload)


def test_quant_config_duplicate_module_rejected():
    """重复模块名说明导出侧有 bug，静默去重会掩盖它。"""
    payload = _valid_quant_config_json()
    payload["ignored_modules"] = ["lm_head", "lm_head"]
    with pytest.raises(QuantConfigError) as exc:
        W8A8QuantConfig.from_json(payload)
    assert "lm_head" in str(exc.value)


def test_quant_config_ignored_fallback_conflict_rejected():
    """同一模块既 ignored 又 fallback，运行时无法判定该走哪条路径。"""
    payload = _valid_quant_config_json()
    payload["fallback_modules"] = ["lm_head"]
    with pytest.raises(QuantConfigError) as exc:
        W8A8QuantConfig.from_json(payload)
    assert "lm_head" in str(exc.value)


def test_quant_config_unknown_producer_fusion_rejected():
    """producer_fusion 是能力白名单，不能出现 runtime 不会实现的条目。"""
    payload = _valid_quant_config_json()
    payload["producer_fusion"] = ["rmsnorm_qkv", "attention_output"]
    with pytest.raises(QuantConfigError) as exc:
        W8A8QuantConfig.from_json(payload)
    assert "attention_output" in str(exc.value)


def test_load_quant_config_error_names_path(tmp_path):
    """异常信息必须能定位到具体文件，否则多 artifact 场景无法排查。"""
    path = tmp_path / QUANT_CONFIG_FILENAME
    payload = _valid_quant_config_json()
    payload["quant_method"] = "int4_w4a8"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(QuantConfigError) as exc:
        load_quant_config(path)
    assert str(path) in str(exc.value)


# --- ArtifactManifest：三元组与文件校验 ---------------------------------------


@pytest.mark.parametrize(
    "missing", ["model_version", "quant_version", "kernel_version"]
)
def test_manifest_version_triple_required(missing):
    """model/quant/kernel 三元组缺一不可：回滚要求整组一起换。"""
    payload = _valid_manifest_json()
    payload.pop(missing)
    with pytest.raises(QuantArtifactError) as exc:
        ArtifactManifest.from_json(payload)
    assert missing in str(exc.value)


def test_manifest_must_not_hash_itself():
    """manifest 自身进入 files 会形成自引用哈希，永远算不出稳定值。"""
    payload = _valid_manifest_json()
    payload["files"].append(
        {"name": ARTIFACT_MANIFEST_FILENAME, "size_bytes": 1, "sha256": "1" * 64}
    )
    with pytest.raises(QuantArtifactError) as exc:
        ArtifactManifest.from_json(payload)
    assert ARTIFACT_MANIFEST_FILENAME in str(exc.value)


def test_manifest_rejects_escaping_path():
    """相对路径逃逸出 artifact 根目录必须被拒绝。"""
    payload = _valid_manifest_json()
    payload["files"][0]["name"] = "../outside.safetensors"
    with pytest.raises(QuantArtifactError):
        ArtifactManifest.from_json(payload)


def test_manifest_rejects_duplicate_file():
    payload = _valid_manifest_json()
    payload["files"].append(dict(payload["files"][0]))
    with pytest.raises(QuantArtifactError):
        ArtifactManifest.from_json(payload)


def test_validate_artifact_files_accepts_intact_tree(tmp_path):
    blob = tmp_path / "model-00001-of-00001.safetensors"
    blob.write_bytes(b"abcd")
    payload = _valid_manifest_json()
    payload["files"][0]["sha256"] = sha256_file(blob)
    manifest = ArtifactManifest.from_json(payload)
    validate_artifact_files(tmp_path, manifest)


def test_validate_artifact_files_locates_tampered_file(tmp_path):
    """篡改任一文件时，异常必须点名该文件并给出期望/实际 hash。"""
    blob = tmp_path / "model-00001-of-00001.safetensors"
    blob.write_bytes(b"abcd")
    payload = _valid_manifest_json()
    payload["files"][0]["sha256"] = sha256_file(blob)
    manifest = ArtifactManifest.from_json(payload)
    blob.write_bytes(b"abce")
    with pytest.raises(QuantArtifactError) as exc:
        validate_artifact_files(tmp_path, manifest)
    assert "model-00001-of-00001.safetensors" in str(exc.value)
    assert manifest.files[0].sha256 in str(exc.value)


def test_validate_artifact_files_reports_missing_file(tmp_path):
    manifest = ArtifactManifest.from_json(_valid_manifest_json())
    with pytest.raises(QuantArtifactError) as exc:
        validate_artifact_files(tmp_path, manifest)
    assert "model-00001-of-00001.safetensors" in str(exc.value)


def test_validate_artifact_files_reports_size_mismatch(tmp_path):
    """size 先于 hash 检查：大文件上省一次全量读取，且错误更直观。"""
    blob = tmp_path / "model-00001-of-00001.safetensors"
    blob.write_bytes(b"abcdefgh")
    payload = _valid_manifest_json()
    payload["files"][0]["sha256"] = sha256_file(blob)
    manifest = ArtifactManifest.from_json(payload)
    with pytest.raises(QuantArtifactError) as exc:
        validate_artifact_files(tmp_path, manifest)
    assert "size" in str(exc.value)


def test_manifest_roundtrip(tmp_path):
    payload = _valid_manifest_json()
    manifest = ArtifactManifest.from_json(payload)
    path = tmp_path / ARTIFACT_MANIFEST_FILENAME
    dump_canonical_json(manifest.to_json(), path)
    assert load_artifact_manifest(path) == manifest
    assert isinstance(manifest.files[0], ArtifactFile)


# --- CalibrationManifest ------------------------------------------------------


def test_calibration_manifest_roundtrip():
    manifest = CalibrationManifest(
        method="smoothquant",
        alpha=0.5,
        dataset_name="wikitext2-train",
        dataset_fingerprint="f" * 64,
        num_samples=512,
        seq_len=512,
        seed=1234,
        source_model="/home/u/huggingface/Qwen3-4B",
        source_revision="abc1234",
        created_at="2026-07-21T00:00:00+00:00",
    )
    assert CalibrationManifest.from_json(manifest.to_json()) == manifest


def test_calibration_manifest_rejects_alpha_out_of_range():
    with pytest.raises(QuantConfigError):
        CalibrationManifest(
            method="smoothquant",
            alpha=1.5,
            dataset_name="wikitext2-train",
            dataset_fingerprint="f" * 64,
            num_samples=512,
            seq_len=512,
            seed=1234,
            source_model="m",
            source_revision="r",
            created_at="2026-07-21T00:00:00+00:00",
        )


@pytest.mark.parametrize(
    "field,bad",
    [
        ("method", ""),
        ("dataset_name", ""),
        ("source_model", ""),
        ("source_revision", ""),
        ("created_at", ""),
    ],
)
def test_calibration_manifest_rejects_empty_replay_field(field, bad):
    """回放所需的字符串字段不能为空，否则 manifest 只有结构、没有可复现语义。"""
    payload = {
        "method": "smoothquant",
        "alpha": 0.5,
        "dataset_name": "wikitext2-train",
        "dataset_fingerprint": "f" * 64,
        "num_samples": 512,
        "seq_len": 512,
        "seed": 1234,
        "source_model": "/home/u/huggingface/Qwen3-4B",
        "source_revision": "abc1234",
        "created_at": "2026-07-21T00:00:00+00:00",
        "format_version": FORMAT_VERSION,
    }
    payload[field] = bad
    with pytest.raises(QuantConfigError) as exc:
        CalibrationManifest.from_json(payload)
    assert field in str(exc.value)


@pytest.mark.parametrize("fingerprint", ["z" * 64, "A" * 64, "f" * 63, "f" * 65])
def test_calibration_manifest_rejects_invalid_dataset_sha256(fingerprint):
    payload = {
        "method": "smoothquant",
        "alpha": 0.5,
        "dataset_name": "wikitext2-train",
        "dataset_fingerprint": fingerprint,
        "num_samples": 512,
        "seq_len": 512,
        "seed": 1234,
        "source_model": "model",
        "source_revision": "abc1234",
        "created_at": "2026-07-21T00:00:00+00:00",
        "format_version": FORMAT_VERSION,
    }
    with pytest.raises(QuantConfigError) as exc:
        CalibrationManifest.from_json(payload)
    assert "dataset_fingerprint" in str(exc.value)


@pytest.mark.parametrize(
    "field,bad",
    [("num_samples", True), ("seq_len", True), ("seed", True), ("seed", "1234")],
)
def test_calibration_manifest_rejects_boolean_or_non_integer_counts(field, bad):
    payload = {
        "method": "smoothquant",
        "alpha": 0.5,
        "dataset_name": "wikitext2-train",
        "dataset_fingerprint": "f" * 64,
        "num_samples": 512,
        "seq_len": 512,
        "seed": 1234,
        "source_model": "model",
        "source_revision": "abc1234",
        "created_at": "2026-07-21T00:00:00+00:00",
        "format_version": FORMAT_VERSION,
    }
    payload[field] = bad
    with pytest.raises(QuantConfigError) as exc:
        CalibrationManifest.from_json(payload)
    assert field in str(exc.value)


@pytest.mark.parametrize(
    "created_at",
    ["not-a-time", "2026-07-21T00:00:00"],
)
def test_calibration_manifest_requires_timezone_aware_iso_timestamp(created_at):
    payload = {
        "method": "smoothquant",
        "alpha": 0.5,
        "dataset_name": "wikitext2-train",
        "dataset_fingerprint": "f" * 64,
        "num_samples": 512,
        "seq_len": 512,
        "seed": 1234,
        "source_model": "model",
        "source_revision": "abc1234",
        "created_at": created_at,
        "format_version": FORMAT_VERSION,
    }
    with pytest.raises(QuantConfigError) as exc:
        CalibrationManifest.from_json(payload)
    assert "created_at" in str(exc.value)


# --- 规范化 JSON --------------------------------------------------------------


def test_canonical_json_is_byte_stable_regardless_of_key_order():
    """同一内容、不同插入顺序必须产出同样的字节，否则 hash 不可复现。"""
    a = {"b": 1, "a": [3, 2], "c": {"y": 1, "x": 2}}
    b = {"c": {"x": 2, "y": 1}, "a": [3, 2], "b": 1}
    assert canonical_json_text(a) == canonical_json_text(b)
    assert canonical_json_text(a).endswith("\n")


def test_canonical_json_written_twice_is_byte_identical(tmp_path):
    payload = _valid_quant_config_json()
    p1, p2 = tmp_path / "a.json", tmp_path / "b.json"
    dump_canonical_json(payload, p1)
    dump_canonical_json(payload, p2)
    assert p1.read_bytes() == p2.read_bytes()


@pytest.mark.parametrize("bad", [math.inf, -math.inf, math.nan])
def test_canonical_json_rejects_non_finite_float(bad):
    """NaN/Inf 是 JSON 扩展语法，落盘后别的工具读不了，且通常代表上游已经算坏。"""
    with pytest.raises(QuantConfigError) as exc:
        canonical_json_text({"metrics": {"ppl": bad}})
    assert "metrics" in str(exc.value) and "ppl" in str(exc.value)


def test_dump_canonical_json_is_atomic_on_failure(tmp_path):
    """写入过程中失败不得留下半个文件或临时文件残渣。"""
    path = tmp_path / "out.json"
    path.write_text("原内容", encoding="utf-8")
    with pytest.raises(QuantConfigError):
        dump_canonical_json({"x": math.nan}, path)
    assert path.read_text(encoding="utf-8") == "原内容"
    assert list(tmp_path.iterdir()) == [path]


def test_sha256_file_matches_hashlib(tmp_path):
    import hashlib

    blob = tmp_path / "blob.bin"
    data = b"\x00\x01" * 100000
    blob.write_bytes(data)
    assert sha256_file(blob, chunk_bytes=4096) == hashlib.sha256(data).hexdigest()
