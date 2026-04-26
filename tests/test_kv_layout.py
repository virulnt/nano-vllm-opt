import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from types import SimpleNamespace

import pytest
import torch

from myvllm.engine.kv_layout import (
    bind_kv_cache_to_modules,
    build_kv_cache,
    kv_block_bytes,
)


def make_hf():
    # Qwen3-4B 形状近似：28 层、8 KV head、head_dim=128、fp16(2B)
    # dtype 用真实 torch dtype：.itemsize==2 且可直接传给 torch.empty
    return SimpleNamespace(
        num_hidden_layers=28,
        num_key_value_heads=8,
        num_attention_heads=32,
        hidden_size=4096,
        head_dim=128,
        dtype=torch.float16,
    )


def test_fp16_block_bytes_matches_legacy_formula():
    hf = make_hf()
    bs = 256
    expect = 2 * 28 * bs * 8 * 128 * 2  # 2=K/V, itemsize=2, 无 scale
    assert kv_block_bytes(hf, bs, "fp16") == expect


def test_int8_block_bytes_is_payload_plus_qparams_plus_score():
    hf = make_hf()
    bs = 256
    payload = 2 * 28 * bs * 8 * 128
    qparams = 2 * 28 * bs * 8 * 2 * 2
    score = 4  # 每物理块 1 个 float32 驱逐分数
    assert kv_block_bytes(hf, bs, "int8") == payload + qparams + score


def test_int8_payload_is_half_of_fp16_payload():
    hf = make_hf()
    bs = 256
    fp16 = kv_block_bytes(hf, bs, "fp16")
    int8_payload = fp16 // 2
    # INT8 总量 = 半个 FP16 payload + K/V 各自的 [scale, zero] + 块驱逐分数。
    assert kv_block_bytes(hf, bs, "int8") == (
        int8_payload + 2 * 28 * bs * 8 * 2 * 2 + 4
    )


def test_block_bytes_rejects_unknown_dtype():
    with pytest.raises(ValueError):
        kv_block_bytes(make_hf(), 256, "fp8")


def test_build_fp16_returns_no_qparams():
    hf = make_hf()
    payload, qparams, score_sum = build_kv_cache(
        hf, num_blocks=4, block_size=256, kvcache_dtype="fp16", device="cpu"
    )
    assert qparams is None
    assert score_sum is None
    assert payload.shape == (2, 28, 4, 256, 8, 128)
    assert payload.dtype == torch.float16


def test_build_int8_payload_and_qparams_share_block_dim():
    hf = make_hf()
    payload, qparams, score_sum = build_kv_cache(
        hf, num_blocks=4, block_size=256, kvcache_dtype="int8", device="cpu"
    )
    assert payload.dtype == torch.uint8
    assert payload.shape == (2, 28, 4, 256, 8, 128)
    assert qparams is not None
    assert qparams.shape == (2, 28, 4, 256, 8, 2)
    assert qparams.dtype == torch.float16
    # 同一 (layer, block) 索引同时命中 payload 与 qparams。
    layer, block = 3, 2
    assert payload[0, layer, block].shape == (256, 8, 128)
    assert qparams[0, layer, block].shape == (256, 8, 2)
    # 驱逐分数按物理块旁挂，初始为零。
    assert score_sum is not None
    assert score_sum.shape == (4,)
    assert score_sum.dtype == torch.float32
    assert torch.equal(score_sum, torch.zeros(4))


def test_build_rejects_unknown_dtype():
    with pytest.raises(ValueError):
        build_kv_cache(
            make_hf(), num_blocks=4, block_size=256, kvcache_dtype="fp8", device="cpu"
        )


def test_bind_places_qparams_on_modules_under_same_index():
    hf = make_hf()

    class FakeAttn:
        def __init__(self):
            self.k_cache = torch.tensor([])
            self.v_cache = torch.tensor([])

    class FakeModel:
        def __init__(self, n):
            self._attns = [FakeAttn() for _ in range(n)]

        def modules(self):
            return iter(self._attns)

    model = FakeModel(28)
    payload, qparams, score_sum = build_kv_cache(
        hf, num_blocks=4, block_size=256, kvcache_dtype="int8", device="cpu"
    )
    bound = bind_kv_cache_to_modules(model, payload, qparams, score_sum)
    assert bound == 28
    for i, attn in enumerate(model._attns):
        assert attn.k_cache.data_ptr() == payload[0, i].data_ptr()
        assert attn.v_cache.data_ptr() == payload[1, i].data_ptr()
        assert attn.k_qparams.data_ptr() == qparams[0, i].data_ptr()
        assert attn.v_qparams.data_ptr() == qparams[1, i].data_ptr()
        # 全层共享同一驱逐分数张量
        assert attn.kv_score_sum.data_ptr() == score_sum.data_ptr()


def test_bind_fp16_leaves_no_qparams_attr():
    hf = make_hf()

    class FakeAttn:
        def __init__(self):
            self.k_cache = torch.tensor([])
            self.v_cache = torch.tensor([])

    class FakeModel:
        def __init__(self, n):
            self._attns = [FakeAttn() for _ in range(n)]

        def modules(self):
            return iter(self._attns)

    model = FakeModel(2)
    payload, qparams, score_sum = build_kv_cache(
        hf, num_blocks=4, block_size=256, kvcache_dtype="fp16", device="cpu"
    )
    bind_kv_cache_to_modules(model, payload, qparams, score_sum)
    assert not hasattr(model._attns[0], "k_qparams")
    assert not hasattr(model._attns[0], "kv_score_sum")


def test_config_has_kvcache_dtype_default_fp16():
    from dataclasses import fields

    from myvllm.config import Config

    f = {x.name: x for x in fields(Config)}
    assert "kvcache_dtype" in f
    assert f["kvcache_dtype"].default == "fp16"


def test_attention_declares_empty_qparams_without_legacy_scale():
    from myvllm.layers.attention import Attention

    attn = Attention(num_heads=32, head_dim=128, scale=0.1, num_kv_heads=8)
    assert attn.k_qparams.numel() == 0
    assert attn.v_qparams.numel() == 0
    assert not hasattr(attn, "k_scale")
    assert not hasattr(attn, "v_scale")
