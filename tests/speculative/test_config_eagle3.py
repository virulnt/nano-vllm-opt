import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest

from myvllm.config import Config

MODEL = os.environ.get("MYVLLM_TEST_MODEL", os.path.expanduser("~/huggingface/Qwen3-0.6B"))

pytestmark = [
    pytest.mark.optional,
    pytest.mark.skipif(not os.path.isdir(MODEL), reason="需要 MYVLLM_TEST_MODEL 指向本地模型目录"),
]


def test_eagle3_method_without_model_dir_rejected():
    with pytest.raises(AssertionError, match="eagle3_model"):
        Config(MODEL, speculative_method="eagle3", eagle3_model=None)


def test_eagle3_method_with_missing_dir_rejected(tmp_path):
    missing = tmp_path / "does-not-exist"
    with pytest.raises(AssertionError, match="eagle3_model"):
        Config(MODEL, speculative_method="eagle3", eagle3_model=str(missing))


def test_eagle3_checkpoint_shape_mismatch_rejected(tmp_path):
    # hidden_size 故意与目标模型（1024）不一致
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "hidden_size": 999,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "head_dim": 128,
            }
        )
    )
    with pytest.raises(AssertionError, match="hidden_size"):
        Config(MODEL, speculative_method="eagle3", eagle3_model=str(tmp_path))


def test_eagle3_checkpoint_matching_shape_accepted(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "hidden_size": 1024,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "head_dim": 128,
            }
        )
    )
    config = Config(MODEL, speculative_method="eagle3", eagle3_model=str(tmp_path))
    assert config.eagle3_model == str(tmp_path)
    for kvcache_dtype in ("int8", "fp8_per_token_head"):
        combined = Config(
            MODEL,
            speculative=True,
            speculative_method="eagle3",
            eagle3_model=str(tmp_path),
            kvcache_dtype=kvcache_dtype,
            kv_eviction_min_retained_tokens=2048,
        )
        assert combined.speculative
        assert combined.tensor_parallel_size == 1


def test_default_ngram_method_unaffected():
    # 默认 speculative_method="ngram" 时不触碰 eagle3_model 分支，既有行为不变。
    config = Config(MODEL)
    assert config.speculative_method == "ngram"
    assert config.eagle3_model is None
    # ngram 路径不需要 draft KV 预算，字段保持未设置值，不应被 eagle3 分支的
    # 默认回填逻辑意外触碰。
    assert config.eagle3_draft_kv_max_tokens is None


def test_eagle3_draft_kv_max_tokens_defaults_to_max_model_len(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "hidden_size": 1024,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "head_dim": 128,
            }
        )
    )
    config = Config(
        MODEL,
        speculative_method="eagle3",
        eagle3_model=str(tmp_path),
        max_model_len=2048,
    )
    assert config.eagle3_draft_kv_max_tokens == config.max_model_len


def test_eagle3_draft_kv_max_tokens_explicit_value_kept(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "hidden_size": 1024,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "head_dim": 128,
            }
        )
    )
    config = Config(
        MODEL,
        speculative_method="eagle3",
        eagle3_model=str(tmp_path),
        eagle3_draft_kv_max_tokens=512,
    )
    assert config.eagle3_draft_kv_max_tokens == 512


def test_eagle3_draft_kv_max_tokens_zero_rejected(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "hidden_size": 1024,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "head_dim": 128,
            }
        )
    )
    with pytest.raises(AssertionError):
        Config(
            MODEL,
            speculative_method="eagle3",
            eagle3_model=str(tmp_path),
            eagle3_draft_kv_max_tokens=0,
        )
