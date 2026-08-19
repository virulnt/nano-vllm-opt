from types import SimpleNamespace

import pytest

import myvllm.config as config_module
from myvllm.config import Config


def _hf():
    return SimpleNamespace(
        architectures=["LlamaForCausalLM"],
        max_position_embeddings=8192,
    )


def _config(tmp_path, monkeypatch, **kwargs):
    monkeypatch.setattr(config_module.AutoConfig, "from_pretrained", lambda _: _hf())
    return Config(str(tmp_path), **kwargs)


def test_active_eviction_config_uses_retention_floor_and_pressure_defaults(tmp_path, monkeypatch):
    config = _config(
        tmp_path,
        monkeypatch,
        kv_eviction_min_retained_tokens=2048,
    )

    assert config.kv_eviction_min_retained_tokens == 2048
    assert config.kv_eviction_high_watermark == 0.95
    assert config.kv_eviction_low_watermark == 0.90
    assert config.kv_eviction_preemption_window == 32
    assert config.kv_eviction_preemption_threshold == 2
    assert config.kv_eviction_recent_window == 32
    assert config.kv_eviction_strategy == "score"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"kv_eviction_min_retained_tokens": 2001}, "block size"),
        (
            {
                "kv_eviction_min_retained_tokens": 2048,
                "kv_eviction_low_watermark": 0.96,
            },
            "watermark",
        ),
        (
            {
                "kv_eviction_min_retained_tokens": 2048,
                "kv_eviction_high_watermark": 1.01,
            },
            "watermark",
        ),
        (
            {
                "kv_eviction_min_retained_tokens": 2048,
                "kv_eviction_preemption_window": 0,
            },
            "preemption window",
        ),
        (
            {
                "kv_eviction_min_retained_tokens": 2048,
                "kv_eviction_preemption_threshold": 0,
            },
            "preemption threshold",
        ),
        (
            {
                "kv_eviction_min_retained_tokens": 2048,
                "kv_eviction_strategy": "oldest",
            },
            "score",
        ),
    ],
)
def test_active_eviction_config_rejects_invalid_contract(tmp_path, monkeypatch, kwargs, message):
    with pytest.raises((AssertionError, ValueError), match=message):
        _config(tmp_path, monkeypatch, **kwargs)


def test_active_eviction_still_rejects_tensor_parallelism(tmp_path, monkeypatch):
    with pytest.raises(AssertionError, match="tp=1"):
        _config(
            tmp_path,
            monkeypatch,
            kv_eviction_min_retained_tokens=2048,
            tensor_parallel_size=2,
        )
