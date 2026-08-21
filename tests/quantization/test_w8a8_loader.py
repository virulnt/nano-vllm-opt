"""compressed-tensors W8A8 产物的预检、构造与严格加载测试。"""

import json
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from myvllm.quant.artifact import (
    ARTIFACT_MANIFEST_FILENAME,
    ArtifactManifest,
    QuantArtifactError,
    build_artifact_files,
    dump_canonical_json,
)
from myvllm.quant.compressed_tensors import inspect_quant_artifact
from myvllm.utils.loader import load_model


def _quantization_config() -> dict:
    return {
        "quant_method": "compressed-tensors",
        "format": "int-quantized",
        "quantization_status": "compressed",
        "ignore": ["lm_head"],
        "config_groups": {
            "group_0": {
                "format": "int-quantized",
                "targets": ["Linear"],
                "weights": {
                    "num_bits": 8,
                    "type": "int",
                    "symmetric": True,
                    "strategy": "channel",
                    "dynamic": False,
                },
                "input_activations": {
                    "num_bits": 8,
                    "type": "int",
                    "symmetric": True,
                    "strategy": "token",
                    "dynamic": True,
                },
            }
        },
    }


def _model_config(quantization_config: dict | None = None) -> dict:
    return {
        "architectures": ["Qwen3ForCausalLM"],
        "hidden_size": 4,
        "intermediate_size": 8,
        "num_attention_heads": 3,
        "num_key_value_heads": 1,
        "head_dim": 2,
        "num_hidden_layers": 1,
        "vocab_size": 16,
        "tie_word_embeddings": True,
        "quantization_config": quantization_config or _quantization_config(),
    }


def _artifact_tensors() -> dict[str, torch.Tensor]:
    shapes = {
        "model.layers.0.self_attn.q_proj": (6, 4),
        "model.layers.0.self_attn.k_proj": (2, 4),
        "model.layers.0.self_attn.v_proj": (2, 4),
        "model.layers.0.self_attn.o_proj": (4, 6),
        "model.layers.0.mlp.gate_proj": (8, 4),
        "model.layers.0.mlp.up_proj": (8, 4),
        "model.layers.0.mlp.down_proj": (4, 8),
    }
    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn(16, 4, dtype=torch.bfloat16),
        "model.layers.0.input_layernorm.weight": torch.randn(4, dtype=torch.bfloat16),
        "model.layers.0.post_attention_layernorm.weight": torch.randn(4, dtype=torch.bfloat16),
        "model.layers.0.self_attn.q_norm.weight": torch.randn(2, dtype=torch.bfloat16),
        "model.layers.0.self_attn.k_norm.weight": torch.randn(2, dtype=torch.bfloat16),
        "model.norm.weight": torch.randn(4, dtype=torch.bfloat16),
    }
    for index, (prefix, shape) in enumerate(shapes.items(), start=1):
        tensors[f"{prefix}.weight"] = torch.full(shape, index, dtype=torch.int8)
        tensors[f"{prefix}.weight_scale"] = torch.full((shape[0], 1), index / 10, dtype=torch.bfloat16)
    return tensors


def _write_artifact(
    root: Path,
    *,
    config: dict | None = None,
    tensors: dict[str, torch.Tensor] | None = None,
) -> Path:
    root.mkdir()
    (root / "config.json").write_text(json.dumps(config or _model_config()), encoding="utf-8")
    save_file(tensors or _artifact_tensors(), root / "model.safetensors")
    manifest = ArtifactManifest(
        model_version="Qwen-test@revision",
        quant_version="compressed-tensors-test",
        kernel_version="nano-vllm-opt-test",
        source_model="Qwen-test",
        source_revision="revision",
        created_at="2026-09-08T00:00:00+00:00",
        files=build_artifact_files(root, ("config.json", "model.safetensors")),
    )
    dump_canonical_json(manifest.to_json(), root / ARTIFACT_MANIFEST_FILENAME)
    return root


def test_inspect_returns_frozen_metadata_without_materializing_tensors(tmp_path: Path):
    artifact = _write_artifact(tmp_path / "artifact")
    metadata = inspect_quant_artifact(artifact)

    assert metadata.quant_method == "compressed-tensors"
    assert metadata.format == "int-quantized"
    assert metadata.targets == ("Linear",)
    assert metadata.ignore == ("lm_head",)
    assert len(metadata.quantized_modules) == 7
    with pytest.raises(FrozenInstanceError):
        metadata.format = "other"


@pytest.mark.parametrize(
    ("path", "bad"),
    [
        (("quant_method",), "gptq"),
        (("format",), "pack-quantized"),
        (("quantization_status",), "initialized"),
        (("config_groups", "group_0", "format"), "pack-quantized"),
        (("config_groups", "group_0", "weights", "num_bits"), 4),
        (("config_groups", "group_0", "weights", "type"), "float"),
        (("config_groups", "group_0", "weights", "symmetric"), False),
        (("config_groups", "group_0", "weights", "strategy"), "tensor"),
        (("config_groups", "group_0", "weights", "dynamic"), True),
        (("config_groups", "group_0", "input_activations", "num_bits"), 4),
        (("config_groups", "group_0", "input_activations", "type"), "float"),
        (("config_groups", "group_0", "input_activations", "symmetric"), False),
        (("config_groups", "group_0", "input_activations", "strategy"), "channel"),
        (("config_groups", "group_0", "input_activations", "dynamic"), False),
        (("config_groups", "group_0", "targets"), ["model.layers.0.mlp"]),
        (("ignore",), ["lm_head", "model.layers.0.mlp.down_proj"]),
    ],
)
def test_inspect_rejects_unsupported_config_semantics(tmp_path: Path, path, bad):
    """结构性字段（quant_method/format/targets/ignore）仍逐字段报错，可用路径定位；

    weights/input_activations 内部字段的语义校验已按 spec §3 收拢进 QuantScheme
    匹配器（见 myvllm/quant/scheme.py），不再是逐字段独立校验，因此这里改为断言
    错误信息里包含被改坏的实际取值——两层校验的架构变化是本次重构的目标之一，
    不是回归；仍然覆盖同一组"哪些取值必须被拒绝"的用例。
    """
    scheme = _quantization_config()
    cursor = scheme
    for part in path[:-1]:
        cursor = cursor[part]
    cursor[path[-1]] = bad
    artifact = _write_artifact(tmp_path / "artifact", config=_model_config(scheme))

    with pytest.raises(QuantArtifactError) as exc:
        inspect_quant_artifact(artifact)
    message = str(exc.value)
    is_operand_semantic_field = path[:2] == ("config_groups", "group_0") and path[2] in (
        "weights",
        "input_activations",
    )
    if is_operand_semantic_field:
        assert repr(bad) in message
    else:
        assert ".".join(path) in message


@pytest.mark.parametrize("problem", ["weight_dtype", "scale_shape", "float_dtype", "missing", "extra"])
def test_inspect_rejects_broken_tensor_contract(tmp_path: Path, problem: str):
    tensors = _artifact_tensors()
    q_weight = "model.layers.0.self_attn.q_proj.weight"
    q_scale = "model.layers.0.self_attn.q_proj.weight_scale"
    if problem == "weight_dtype":
        tensors[q_weight] = tensors[q_weight].to(torch.bfloat16)
    elif problem == "scale_shape":
        tensors[q_scale] = torch.ones(3, 2, dtype=torch.bfloat16)
    elif problem == "float_dtype":
        tensors["model.embed_tokens.weight"] = torch.ones(16, 4, dtype=torch.int8)
    elif problem == "missing":
        tensors.pop(q_scale)
    else:
        tensors["model.layers.0.extra.weight"] = torch.ones(4, 4, dtype=torch.int8)
        tensors["model.layers.0.extra.weight_scale"] = torch.ones(4, 1)
    artifact = _write_artifact(tmp_path / "artifact", tensors=tensors)

    with pytest.raises(QuantArtifactError):
        inspect_quant_artifact(artifact)


def test_inspect_rejects_duplicate_tensor_across_files(tmp_path: Path):
    artifact = _write_artifact(tmp_path / "artifact")
    save_file(
        {"model.layers.0.self_attn.q_proj.weight": torch.ones(6, 4, dtype=torch.int8)},
        artifact / "duplicate.safetensors",
    )
    with pytest.raises(QuantArtifactError, match="重复"):
        inspect_quant_artifact(artifact)


def test_inspect_rejects_tensor_parallel_before_reading_headers(tmp_path: Path, monkeypatch):
    artifact = _write_artifact(tmp_path / "artifact")
    monkeypatch.setattr("myvllm.quant.compressed_tensors.safe_open", lambda *a, **k: pytest.fail("不应读权重"))
    with pytest.raises(QuantArtifactError, match="tp=1"):
        inspect_quant_artifact(artifact, tensor_parallel_size=2)


def test_config_auto_detects_artifact_before_transformers_config(tmp_path: Path, monkeypatch):
    artifact = _write_artifact(tmp_path / "artifact")
    calls = []

    def fake_auto_config(path):
        calls.append(path)
        return SimpleNamespace(max_position_embeddings=128)

    monkeypatch.setattr("myvllm.config.AutoConfig.from_pretrained", fake_auto_config)
    from myvllm.config import Config

    config = Config(str(artifact))
    assert config.quantization == "w8a8_int8"
    assert config.quant_artifact_metadata is not None
    assert config.quant_artifact_metadata.execution_plan == "w8a8_int8"
    assert calls == [str(artifact)]


def test_w8a8_linear_constructs_final_storage_without_fp_skeleton(monkeypatch):
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    from myvllm.layers.linear import ColumnParallelLinear, set_quant_mode

    set_quant_mode("w8a8_int8")
    try:
        linear = ColumnParallelLinear(4, 8)
        assert linear.weight.dtype == torch.int8
        assert linear.weight.shape == (8, 4)
        assert linear.weight_scale.dtype == torch.float32
        assert linear.weight_scale.shape == (8,)
    finally:
        set_quant_mode(None)


class _DirectWeight(nn.Module):
    def __init__(self, shape: tuple[int, ...], dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False)
        self.weight.weight_loader = self._load

    @staticmethod
    def _load(param, loaded):
        param.copy_(loaded)


class _QuantLinear(_DirectWeight):
    def __init__(self, shape: tuple[int, int]):
        super().__init__(shape, torch.int8)
        self.register_buffer("weight_scale", torch.empty(shape[0], dtype=torch.float32))
        self.weight_scale.weight_loader = self._load


class _MergedQuantLinear(_QuantLinear):
    def __init__(self, output_sizes: tuple[int, ...], input_size: int):
        super().__init__((sum(output_sizes), input_size))
        self.output_sizes = output_sizes

    def _load(self, param, loaded, shard_id):
        index = {"q": 0, "k": 1, "v": 2}.get(shard_id, shard_id)
        offset = sum(self.output_sizes[:index])
        size = self.output_sizes[index]
        target = param.narrow(0, offset, size)
        target.copy_(loaded.reshape(target.shape))


class _StrictModel(nn.Module):
    packed_modules_mapping = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }

    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = _DirectWeight((16, 4), torch.bfloat16)
        layer = nn.Module()
        layer.input_layernorm = _DirectWeight((4,), torch.bfloat16)
        layer.post_attention_layernorm = _DirectWeight((4,), torch.bfloat16)
        layer.self_attn = nn.Module()
        layer.self_attn.q_norm = _DirectWeight((2,), torch.bfloat16)
        layer.self_attn.k_norm = _DirectWeight((2,), torch.bfloat16)
        layer.self_attn.qkv_proj = _MergedQuantLinear((6, 2, 2), 4)
        layer.self_attn.o_proj = _QuantLinear((4, 6))
        layer.mlp = nn.Module()
        layer.mlp.gate_up_proj = _MergedQuantLinear((8, 8), 4)
        layer.mlp.down_proj = _QuantLinear((4, 8))
        self.model.layers = nn.ModuleList([layer])
        self.model.norm = _DirectWeight((4,), torch.bfloat16)


def test_strict_loader_maps_weights_and_scales_once(tmp_path: Path):
    artifact = _write_artifact(tmp_path / "artifact")
    metadata = inspect_quant_artifact(artifact)
    model = _StrictModel()

    report = load_model(model, artifact, metadata=metadata)

    assert report.expected == report.loaded
    assert report.skipped == () and report.unexpected == ()
    assert model.model.layers[0].self_attn.qkv_proj.weight_scale.dtype == torch.float32
    assert torch.equal(
        model.model.layers[0].self_attn.qkv_proj.weight[:6],
        _artifact_tensors()["model.layers.0.self_attn.q_proj.weight"],
    )


def test_strict_loader_failure_does_not_return_partially_loaded_model(tmp_path: Path):
    artifact = _write_artifact(tmp_path / "artifact")
    metadata = inspect_quant_artifact(artifact)
    model = _StrictModel()
    model.model.layers[0].self_attn.qkv_proj.weight.weight_loader = lambda *args: (_ for _ in ()).throw(
        RuntimeError("boom")
    )

    with pytest.raises(RuntimeError, match="boom"):
        load_model(model, artifact, metadata=metadata)


@pytest.mark.parametrize("problem", ["shape", "nonfinite"])
def test_startup_health_check_rejects_invalid_logits(problem: str):
    from myvllm.engine.model_runner import ModelRunner

    runner = ModelRunner.__new__(ModelRunner)
    runner.config = SimpleNamespace(hf_config=SimpleNamespace(vocab_size=5))
    runner.rank = 0
    runner.prepare_prefill = lambda seqs: (torch.zeros(2), torch.zeros(2))
    runner.prepare_sample = lambda seqs: torch.ones(2)
    runner.sampler = lambda logits, temperatures: torch.zeros(2)
    logits = torch.zeros((1, 5) if problem == "shape" else (2, 5))
    if problem == "nonfinite":
        logits[0, 0] = float("nan")
    runner.run_model = lambda input_ids, positions, is_prefill: logits

    with pytest.raises(RuntimeError, match="形状|非有限"):
        runner._startup_health_check([object(), object()])
