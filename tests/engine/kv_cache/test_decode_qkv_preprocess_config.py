from types import SimpleNamespace

import pytest
import torch

import myvllm.config as config_module
from myvllm.config import Config


def _hf(**overrides):
    values = {
        "architectures": ["Qwen3ForCausalLM"],
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "hidden_size": 4096,
        "attention_bias": False,
        "rope_scaling": None,
        "max_position_embeddings": 4096,
        "dtype": torch.bfloat16,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _config(tmp_path, monkeypatch, hf=None, backend="cuda", **kwargs):
    monkeypatch.setattr(
        config_module.AutoConfig,
        "from_pretrained",
        lambda _: hf or _hf(),
    )
    return Config(
        str(tmp_path),
        decode_qkv_preprocess_backend=backend,
        kvcache_dtype="int8_per_token_head",
        **kwargs,
    )


def test_decode_qkv_preprocess_default_auto_keeps_unsupported_config_unfused(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(config_module.AutoConfig, "from_pretrained", lambda _: _hf())
    assert Config(str(tmp_path)).decode_qkv_preprocess_backend == "unfused"


def test_decode_qkv_preprocess_default_auto_selects_frozen_qwen3_matrix(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(config_module.AutoConfig, "from_pretrained", lambda _: _hf())
    config = Config(str(tmp_path), kvcache_dtype="int8_per_token_head")
    assert config.decode_qkv_preprocess_backend == "cuda"


def test_decode_qkv_preprocess_accepts_frozen_qwen3_matrix(tmp_path, monkeypatch):
    config = _config(tmp_path, monkeypatch, attention_backend="cuda")
    assert config.decode_qkv_preprocess_backend == "cuda"
    assert config.kvcache_dtype == "int8_per_token_head"


@pytest.mark.parametrize(
    ("hf", "kwargs", "message"),
    [
        (_hf(architectures=["LlamaForCausalLM"]), {}, "Qwen3ForCausalLM"),
        (_hf(num_attention_heads=16), {}, "32/8/128"),
        (_hf(attention_bias=True), {}, "QKV bias"),
        (_hf(rope_scaling={"rope_type": "yarn"}), {}, "rope_scaling"),
        (_hf(), {"kvcache_dtype": "fp16"}, "INT8/FP8"),
        (_hf(), {"tensor_parallel_size": 2}, "tensor_parallel_size=1"),
        (_hf(), {"kvcache_block_size": 32}, "block_size=16"),
        (_hf(), {"attention_backend": "flash_attn"}, "triton/cuda"),
    ],
)
def test_decode_qkv_preprocess_rejects_unsupported_matrix(
    tmp_path, monkeypatch, hf, kwargs, message
):
    base = {"kvcache_dtype": "int8_per_token_head"}
    base.update(kwargs)
    monkeypatch.setattr(config_module.AutoConfig, "from_pretrained", lambda _: hf)
    with pytest.raises(ValueError, match=message):
        Config(
            str(tmp_path),
            decode_qkv_preprocess_backend="cuda",
            **base,
        )


@pytest.mark.parametrize(
    ("hf", "kwargs"),
    [
        (_hf(architectures=["LlamaForCausalLM"]), {"kvcache_dtype": "int8"}),
        (_hf(), {"kvcache_dtype": "fp16"}),
        (_hf(), {"tensor_parallel_size": 2, "kvcache_dtype": "int8"}),
    ],
)
def test_decode_qkv_preprocess_auto_resolves_unsupported_matrix_to_unfused(
    tmp_path, monkeypatch, hf, kwargs
):
    monkeypatch.setattr(config_module.AutoConfig, "from_pretrained", lambda _: hf)
    config = Config(str(tmp_path), decode_qkv_preprocess_backend="auto", **kwargs)
    assert config.decode_qkv_preprocess_backend == "unfused"


def test_decode_qkv_preprocess_rejects_unknown_backend(tmp_path, monkeypatch):
    monkeypatch.setattr(config_module.AutoConfig, "from_pretrained", lambda _: _hf())
    with pytest.raises(ValueError, match="auto.*unfused.*cuda"):
        Config(str(tmp_path), decode_qkv_preprocess_backend="invalid")
