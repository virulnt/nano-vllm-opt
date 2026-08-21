from types import SimpleNamespace

import pytest
import torch

import myvllm.config as config_module
from myvllm.config import Config


def _qwen35_config():
    return SimpleNamespace(
        architectures=["Qwen3_5ForCausalLM"],
        max_position_embeddings=8192,
        dtype=torch.bfloat16,
    )


def _config(tmp_path, monkeypatch, **kwargs):
    monkeypatch.setattr(
        config_module.AutoConfig,
        "from_pretrained",
        lambda _: _qwen35_config(),
    )
    return Config(
        str(tmp_path),
        enforce_eager=True,
        enable_prefix_cache=False,
        attention_backend="flash_attn",
        kvcache_block_size=256,
        **kwargs,
    )


def test_hybrid_swap_requires_explicit_positive_host_budget(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="显式设置正数 hybrid_swap_host_bytes"):
        _config(tmp_path, monkeypatch, preemption_recovery="hybrid_swap")
    with pytest.raises(ValueError, match="正整数或 None"):
        _config(
            tmp_path,
            monkeypatch,
            preemption_recovery="hybrid_swap",
            hybrid_swap_host_bytes=0,
        )


@pytest.mark.parametrize("budget", [True, float(2**30), float("nan")])
def test_hybrid_swap_rejects_non_integer_host_budget(tmp_path, monkeypatch, budget):
    with pytest.raises(TypeError, match="正整数"):
        _config(
            tmp_path,
            monkeypatch,
            preemption_recovery="hybrid_swap",
            hybrid_swap_host_bytes=budget,
        )


def test_hybrid_swap_accepts_explicit_host_budget(tmp_path, monkeypatch):
    config = _config(
        tmp_path,
        monkeypatch,
        preemption_recovery="hybrid_swap",
        hybrid_swap_host_bytes=2**30,
    )
    assert config.hybrid_swap_host_bytes == 2**30


def test_recompute_does_not_require_or_allocate_a_host_budget(tmp_path, monkeypatch):
    config = _config(tmp_path, monkeypatch, preemption_recovery="recompute")
    assert config.hybrid_swap_host_bytes is None
