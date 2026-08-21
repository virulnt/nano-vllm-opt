"""compressed-tensors FP8_DYNAMIC 产物预检测试，验证 float-quantized 格式、F8_E4M3 权重和 BF16 `[N, 1]` weight scale。夹具与 INT8 路径同构，以分别覆盖共享结构校验和 FP8 专有 dtype/strategy 语义。"""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from myvllm.quant.artifact import (
    ARTIFACT_MANIFEST_FILENAME,
    ArtifactManifest,
    QuantArtifactError,
    build_artifact_files,
    dump_canonical_json,
)
from myvllm.quant.compressed_tensors import inspect_quant_artifact


def _fp8_quantization_config() -> dict:
    return {
        "quant_method": "compressed-tensors",
        "format": "float-quantized",
        "quantization_status": "compressed",
        "ignore": ["lm_head"],
        "config_groups": {
            "group_0": {
                "format": "float-quantized",
                "targets": ["Linear"],
                "weights": {
                    "num_bits": 8,
                    "type": "float",
                    "symmetric": True,
                    "strategy": "channel",
                    "dynamic": False,
                },
                "input_activations": {
                    "num_bits": 8,
                    "type": "float",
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
        "quantization_config": quantization_config or _fp8_quantization_config(),
    }


def _qwen35_model_config() -> dict:
    quantization_config = _fp8_quantization_config()
    quantization_config["ignore"] = ["model.visual.blocks.0.attn.qkv", "lm_head"]
    return {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "quantization_config": quantization_config,
        "text_config": {
            "hidden_size": 4,
            "intermediate_size": 8,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 2,
            "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "linear_num_key_heads": 1,
            "linear_key_head_dim": 2,
            "linear_num_value_heads": 2,
            "linear_value_head_dim": 2,
        },
    }


def _qwen35_fp8_artifact_tensors() -> dict[str, torch.Tensor]:
    shapes = {
        "model.language_model.layers.0.linear_attn.in_proj_qkv": (8, 4),
        "model.language_model.layers.0.linear_attn.in_proj_z": (4, 4),
        "model.language_model.layers.0.linear_attn.in_proj_b": (2, 4),
        "model.language_model.layers.0.linear_attn.in_proj_a": (2, 4),
        "model.language_model.layers.0.linear_attn.out_proj": (4, 4),
        "model.language_model.layers.0.mlp.gate_proj": (8, 4),
        "model.language_model.layers.0.mlp.up_proj": (8, 4),
        "model.language_model.layers.0.mlp.down_proj": (4, 8),
        "model.language_model.layers.1.self_attn.q_proj": (8, 4),
        "model.language_model.layers.1.self_attn.k_proj": (2, 4),
        "model.language_model.layers.1.self_attn.v_proj": (2, 4),
        "model.language_model.layers.1.self_attn.o_proj": (4, 4),
        "model.language_model.layers.1.mlp.gate_proj": (8, 4),
        "model.language_model.layers.1.mlp.up_proj": (8, 4),
        "model.language_model.layers.1.mlp.down_proj": (4, 8),
    }
    tensors = {
        "model.language_model.embed_tokens.weight": torch.randn(16, 4, dtype=torch.bfloat16),
        "model.visual.blocks.0.attn.qkv.weight": torch.randn(4, 4, dtype=torch.bfloat16),
    }
    for prefix, shape in shapes.items():
        tensors[f"{prefix}.weight"] = torch.randn(shape, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        tensors[f"{prefix}.weight_scale"] = torch.ones(shape[0], 1, dtype=torch.bfloat16)
    return tensors


def _fp8_artifact_tensors() -> dict[str, torch.Tensor]:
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
        # 0A 实测：权重张量是 F8_E4M3，scale 是 BF16 [N,1]（不是 INT8 产物的 FP32/[N]）。
        tensors[f"{prefix}.weight"] = torch.full(shape, float(index), dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        tensors[f"{prefix}.weight_scale"] = torch.full((shape[0], 1), index / 10, dtype=torch.bfloat16)
    return tensors


def _write_artifact(
    root: Path,
    *,
    config: dict | None = None,
    tensors: dict[str, torch.Tensor] | None = None,
    with_manifest: bool = True,
) -> Path:
    root.mkdir()
    (root / "config.json").write_text(json.dumps(config or _model_config()), encoding="utf-8")
    save_file(tensors or _fp8_artifact_tensors(), root / "model.safetensors")
    if with_manifest:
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


def test_inspect_fp8_artifact_matches_w8a8_fp8_execution_plan(tmp_path: Path):
    artifact = _write_artifact(tmp_path / "artifact")
    metadata = inspect_quant_artifact(artifact)

    assert metadata.quant_method == "compressed-tensors"
    assert metadata.format == "float-quantized"
    assert metadata.execution_plan == "w8a8_fp8"
    assert metadata.targets == ("Linear",)
    assert metadata.ignore == ("lm_head",)
    assert len(metadata.quantized_modules) == 7


def test_inspect_rejects_fp8_artifact_without_replay_manifest(tmp_path: Path):
    artifact = _write_artifact(tmp_path / "artifact", with_manifest=False)

    with pytest.raises(QuantArtifactError, match=ARTIFACT_MANIFEST_FILENAME):
        inspect_quant_artifact(artifact)


def test_inspect_qwen35_fp8_artifact_includes_all_gdn_linear_projections(tmp_path: Path):
    artifact = _write_artifact(
        tmp_path / "artifact",
        config=_qwen35_model_config(),
        tensors=_qwen35_fp8_artifact_tensors(),
    )

    metadata = inspect_quant_artifact(artifact)

    assert metadata.execution_plan == "w8a8_fp8"
    assert len(metadata.quantized_modules) == 15
    assert "model.language_model.layers.0.linear_attn.in_proj_a" in metadata.quantized_modules
    assert "model.language_model.layers.0.linear_attn.in_proj_b" in metadata.quantized_modules
    assert "model.language_model.layers.0.linear_attn.out_proj" in metadata.quantized_modules


def test_inspect_rejects_fp8_weight_tensor_with_wrong_dtype(tmp_path: Path):
    """权重张量必须真是 F8_E4M3；哪怕 config_groups 语义写对了，物理存储对不上也要拒绝。"""
    tensors = _fp8_artifact_tensors()
    q_weight = "model.layers.0.self_attn.q_proj.weight"
    tensors[q_weight] = tensors[q_weight].to(torch.bfloat16)
    artifact = _write_artifact(tmp_path / "artifact", tensors=tensors)

    with pytest.raises(QuantArtifactError, match="F8_E4M3"):
        inspect_quant_artifact(artifact)


def test_inspect_accepts_fp32_weight_scale_alongside_bf16(tmp_path: Path):
    """spec §4：产物侧 scale dtype 不限定 FP32，运行时才归一化；BF16/FP32 都要能通过。"""
    tensors = _fp8_artifact_tensors()
    scale_name = "model.layers.0.self_attn.q_proj.weight_scale"
    tensors[scale_name] = tensors[scale_name].to(torch.float32)
    artifact = _write_artifact(tmp_path / "artifact", tensors=tensors)

    metadata = inspect_quant_artifact(artifact)
    assert metadata.execution_plan == "w8a8_fp8"


def test_inspect_rejects_format_scheme_mismatch(tmp_path: Path):
    """顶层 format="float-quantized" 但 config_groups 语义其实是 int8——两层必须一致。"""
    scheme = _fp8_quantization_config()
    scheme["config_groups"]["group_0"]["weights"]["type"] = "int"
    scheme["config_groups"]["group_0"]["input_activations"]["type"] = "int"
    artifact = _write_artifact(tmp_path / "artifact", config=_model_config(scheme))

    with pytest.raises(QuantArtifactError):
        inspect_quant_artifact(artifact)


def test_inspect_rejects_fp8_block_strategy_explicitly(tmp_path: Path):
    """FP8_BLOCK 是本阶段显式非目标（spec §1/§3），必须拒绝而不是静默当 per-channel 处理。"""
    scheme = _fp8_quantization_config()
    scheme["config_groups"]["group_0"]["weights"]["strategy"] = "block"
    scheme["config_groups"]["group_0"]["weights"]["block_structure"] = "128x128"
    scheme["config_groups"]["group_0"]["input_activations"]["strategy"] = "group"
    scheme["config_groups"]["group_0"]["input_activations"]["group_size"] = 128
    artifact = _write_artifact(tmp_path / "artifact", config=_model_config(scheme))

    with pytest.raises(QuantArtifactError, match="FP8_BLOCK"):
        inspect_quant_artifact(artifact)


def test_inspect_rejects_int_quantized_format_with_fp8_tensor_dtype(tmp_path: Path):
    """顶层 format 写成 int-quantized，但张量物理存储其实是 F8_E4M3——同一血缘边界的反例。"""
    scheme = _fp8_quantization_config()
    scheme["format"] = "int-quantized"
    scheme["config_groups"]["group_0"]["format"] = "int-quantized"
    scheme["config_groups"]["group_0"]["weights"]["type"] = "int"
    scheme["config_groups"]["group_0"]["input_activations"]["type"] = "int"
    artifact = _write_artifact(tmp_path / "artifact", config=_model_config(scheme))

    with pytest.raises(QuantArtifactError, match="I8"):
        inspect_quant_artifact(artifact)
