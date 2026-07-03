"""W8A8 dispatch profile 的 ABI 兼容性、解析与配置装载测试。

slim profile 只做 ABI 兼容性判定与稳定标识，不再编码逐 M 的融合路由，故本文件不再
测试早期的 select/route 决策函数（已随瘦身移除）。
"""

import json
from types import SimpleNamespace

import pytest

from myvllm.quant.dispatch import (
    DISPATCH_PROFILE_VERSION,
    W8A8_KERNEL_VERSION,
    W8A8ExecutionProfile,
    W8A8RuntimeSignature,
    _WARNED_FALLBACKS,
    bind_runtime,
    execution_profile_from_json,
)

RUNTIME = W8A8RuntimeSignature(
    gpu_capability=(8, 9),
    torch_version="2.10.0",
    triton_version="3.6.0",
    kernel_version=W8A8_KERNEL_VERSION,
)

_MISMATCH = W8A8RuntimeSignature(
    gpu_capability=(9, 0),
    torch_version=RUNTIME.torch_version,
    triton_version=RUNTIME.triton_version,
)


def _profile(*, profile_id="sm89-test", strict=False, runtime=RUNTIME):
    return W8A8ExecutionProfile(
        profile_id=profile_id,
        gpu_name="test-gpu",
        expected_runtime=RUNTIME,
        generated_command=("python", "build-profile"),
        runtime=runtime,
        input_dtype="bfloat16",
        strict=strict,
    )


def test_compatible_profile_binds_without_warning(recwarn):
    bound = bind_runtime(_profile(runtime=None), RUNTIME, input_dtype="bfloat16")
    assert bound.compatible
    assert bound.compatibility_reasons == ()
    assert not recwarn.list


def test_incompatible_non_strict_bind_warns_once_and_stays_compatible_false():
    _WARNED_FALLBACKS.clear()
    profile = _profile(profile_id="sm89-warn-once", runtime=None)
    with pytest.warns(RuntimeWarning, match="w8a8_dispatch_fallback") as records:
        first = bind_runtime(profile, _MISMATCH, input_dtype="bfloat16")
        bind_runtime(profile, _MISMATCH, input_dtype="bfloat16")
    assert len(records) == 1  # 同一 (profile_id, reason) 只告警一次
    assert not first.compatible
    assert any("gpu_capability" in reason for reason in first.compatibility_reasons)


def test_strict_profile_mismatch_fails_at_bind_time():
    with pytest.raises(RuntimeError, match="不兼容"):
        bind_runtime(
            _profile(runtime=None), _MISMATCH, input_dtype="bfloat16", strict=True
        )


def test_unbound_input_dtype_is_incompatible():
    profile = bind_runtime(_profile(runtime=None), RUNTIME, input_dtype="float32")
    assert not profile.compatible
    assert profile.compatibility_reasons == ("input_dtype_unbound",)


def _profile_payload(**overrides):
    payload = {
        "schema_version": DISPATCH_PROFILE_VERSION,
        "profile_id": "sm89-config-test",
        "gpu_name": "test-gpu",
        "gpu_capability": [8, 9],
        "torch_version": "2.10.0",
        "triton_version": "3.6.0",
        "kernel_version": W8A8_KERNEL_VERSION,
        "generated_command": ["python", "build-profile"],
    }
    payload.update(overrides)
    return payload


def test_profile_json_roundtrip():
    profile = execution_profile_from_json(_profile_payload())
    assert profile.profile_id == "sm89-config-test"
    assert profile.expected_runtime.gpu_capability == (8, 9)
    assert profile.expected_runtime.kernel_version == W8A8_KERNEL_VERSION
    assert profile.generated_command == ("python", "build-profile")


def test_profile_json_rejects_stale_schema_version():
    with pytest.raises(ValueError, match="schema_version"):
        execution_profile_from_json(_profile_payload(schema_version="0.1.0"))


def test_profile_json_rejects_unknown_field():
    payload = _profile_payload()
    payload["projections"] = {}  # 早期字段，slim schema 不再接受
    with pytest.raises(ValueError):
        execution_profile_from_json(payload)


@pytest.mark.parametrize("field", ["gpu_capability", "generated_command", "profile_id"])
def test_profile_json_rejects_malformed_contract(field):
    with pytest.raises(ValueError):
        execution_profile_from_json(_profile_payload(**{field: None}))


def test_config_loads_profile_before_model_construction(tmp_path, monkeypatch):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    profile_path = tmp_path / "dispatch.json"
    profile_path.write_text(json.dumps(_profile_payload()), encoding="utf-8")
    metadata = SimpleNamespace(path=str(model), execution_plan="w8a8_int8")
    monkeypatch.setattr(
        "myvllm.config.inspect_quant_artifact", lambda *args, **kwargs: metadata
    )
    monkeypatch.setattr(
        "myvllm.config.AutoConfig.from_pretrained",
        lambda _path: SimpleNamespace(max_position_embeddings=1024),
    )
    from myvllm.config import Config

    config = Config(
        str(model),
        quantization="w8a8",
        w8a8_dispatch_profile=str(profile_path),
    )

    assert config.w8a8_execution_profile.profile_id == "sm89-config-test"
    assert config.w8a8_dispatch_profile == str(profile_path.resolve())


def test_config_accepts_explicit_cuda_int8_producer_backend(tmp_path, monkeypatch):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        "myvllm.config.inspect_quant_artifact",
        lambda *args, **kwargs: SimpleNamespace(path=str(model), execution_plan="w8a8_int8"),
    )
    monkeypatch.setattr(
        "myvllm.config.AutoConfig.from_pretrained",
        lambda _path: SimpleNamespace(max_position_embeddings=1024),
    )
    from myvllm.config import Config

    config = Config(
        str(model), quantization="w8a8_int8", w8a8_int8_producer_backend="cuda"
    )
    assert config.w8a8_int8_producer_backend == "cuda"


def test_config_rejects_cuda_int8_producer_backend_for_non_int8(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    from myvllm.config import Config

    with pytest.raises(ValueError, match="只能与 quantization='w8a8_int8'"):
        Config(str(model), w8a8_int8_producer_backend="cuda")


def test_config_rejects_profile_on_non_w8a8_model(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    from myvllm.config import Config

    with pytest.raises(ValueError, match="只能与"):
        Config(str(model), w8a8_dispatch_profile="dispatch.json")


def test_config_strict_mismatch_fails_before_worker_construction(tmp_path, monkeypatch):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    profile_path = tmp_path / "dispatch.json"
    profile_path.write_text(json.dumps(_profile_payload()), encoding="utf-8")
    monkeypatch.setattr(
        "myvllm.config.inspect_quant_artifact",
        lambda *args, **kwargs: SimpleNamespace(path=str(model), execution_plan="w8a8_int8"),
    )
    monkeypatch.setattr(
        "myvllm.config.AutoConfig.from_pretrained",
        lambda _path: SimpleNamespace(
            max_position_embeddings=1024, dtype=__import__("torch").bfloat16
        ),
    )
    monkeypatch.setattr(
        "myvllm.quant.dispatch.current_runtime_signature",
        lambda _device: W8A8RuntimeSignature(
            gpu_capability=(9, 0),
            torch_version="2.10.0",
            triton_version="3.6.0",
        ),
    )
    from myvllm.config import Config

    with pytest.raises(RuntimeError, match="不兼容"):
        Config(
            str(model),
            quantization="w8a8",
            w8a8_dispatch_profile=str(profile_path),
            w8a8_dispatch_strict=True,
        )
