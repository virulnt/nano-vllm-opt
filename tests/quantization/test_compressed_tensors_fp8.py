"""compressed-tensors FP8_DYNAMIC（float-quantized）产物的预检测试。

Commit 2（见 .superpowers/specs/2026-08-18-w8a8-fp8-runtime-design.md §8）：产物结构
取自 Commit 0A 用 `scripts/export_fp8_probe.py` 对 Qwen3-0.6B 实测的真实结构——
`format` 顶层与组级均为 "float-quantized"、权重 dtype 是 F8_E4M3、
`weight_scale` dtype 是 BF16 shape [N,1]（不是 FP32/[N]，与 INT8 产物不同）。
夹具字段与 test_w8a8_loader.py 的 INT8 夹具保持同构，方便对照两条路径共享的
结构性校验（缺失/多余/命名）与各自独有的语义校验（dtype/strategy 组合）。
"""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from myvllm.quant.artifact import QuantArtifactError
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
        tensors[f"{prefix}.weight"] = torch.full(
            shape, float(index), dtype=torch.bfloat16
        ).to(torch.float8_e4m3fn)
        tensors[f"{prefix}.weight_scale"] = torch.full(
            (shape[0], 1), index / 10, dtype=torch.bfloat16
        )
    return tensors


def _write_artifact(
    root: Path,
    *,
    config: dict | None = None,
    tensors: dict[str, torch.Tensor] | None = None,
) -> Path:
    root.mkdir()
    (root / "config.json").write_text(
        json.dumps(config or _model_config()), encoding="utf-8"
    )
    save_file(tensors or _fp8_artifact_tensors(), root / "model.safetensors")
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
