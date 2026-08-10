import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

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


def test_fp16_block_bytes_include_score_sidecar_only_when_enabled():
    hf = make_hf()
    bs = 256
    payload = 2 * 28 * bs * 8 * 128 * 2  # 2=K/V, itemsize=2, 无 scale
    score = bs * 8 * torch.float32.itemsize
    assert kv_block_bytes(hf, bs, "fp16", enable_eviction_score=False) == payload
    assert kv_block_bytes(hf, bs, "fp16", enable_eviction_score=True) == payload + score


def test_int8_block_bytes_is_payload_plus_scale_page_plus_score():
    hf = make_hf()
    bs = 256
    payload = 2 * 28 * bs * 8 * 128        # int8，1 B/元素
    scales = 2 * 28 * bs * 8 * 4           # 每 (token, kv_head) 一个 FP32
    score = bs * 8 * 4                     # 每物理槽、每 KV head 一个 FP32 分数
    assert kv_block_bytes(hf, bs, "int8") == payload + scales + score


def test_symmetric_layout_costs_exactly_as_many_bytes_as_asymmetric_baseline():
    """scale-only 契约没有显存收益：FP32 单 scale 与旧的 BF16 [scale, zero] 同为 4 B。

    这是 spec §2.1 的硬校验点——block_bytes 一旦与基线不同就是布局算错了，
    对外叙事也不得把本次重构写成"元数据减半"。
    """
    hf = make_hf()
    bs = 256
    legacy_meta = 2 * 28 * bs * 8 * 2 * hf.dtype.itemsize  # 旧 [scale, zero] 各 2 B
    payload = 2 * 28 * bs * 8 * 128
    assert kv_block_bytes(hf, bs, "int8") == payload + legacy_meta + bs * 8 * 4


def test_int8_payload_is_half_of_fp16_payload():
    hf = make_hf()
    bs = 256
    fp16_payload = kv_block_bytes(hf, bs, "fp16", enable_eviction_score=False)
    int8_payload = fp16_payload // 2
    # INT8 总量 = 半个 FP16 payload + K/V 各自的 FP32 缩放页 + token-head 分数页。
    assert kv_block_bytes(hf, bs, "int8") == (
        int8_payload + 2 * 28 * bs * 8 * 4 + bs * 8 * 4
    )


def test_block_bytes_rejects_unknown_dtype():
    with pytest.raises(ValueError):
        kv_block_bytes(make_hf(), 256, "fp8")


def test_build_fp16_allocates_score_sidecar_without_scale_cache():
    hf = make_hf()
    payload, scale_cache, score_sum = build_kv_cache(
        hf, num_blocks=4, block_size=256, kvcache_dtype="fp16", device="cpu"
    )
    assert scale_cache is None
    assert score_sum is not None
    assert score_sum.shape == (4, 256, 8)
    assert score_sum.dtype == torch.float32
    assert payload.shape == (2, 28, 4, 256, 8, 128)
    assert payload.dtype == torch.float16


def test_build_int8_payload_and_scale_cache_share_block_dim():
    hf = make_hf()
    payload, scale_cache, score_sum = build_kv_cache(
        hf, num_blocks=4, block_size=256, kvcache_dtype="int8", device="cpu"
    )
    assert payload.dtype == torch.int8
    assert payload.shape == (2, 28, 4, 256, 8, 128)
    assert scale_cache is not None
    assert scale_cache.shape == (2, 28, 4, 256, 8)
    assert scale_cache.dtype == torch.float32
    # 同一 (layer, block) 索引同时命中 payload 与缩放页。
    layer, block = 3, 2
    assert payload[0, layer, block].shape == (256, 8, 128)
    assert scale_cache[0, layer, block].shape == (256, 8)
    # 驱逐分数按物理 slot/head 旁挂，初始为零。
    assert score_sum is not None
    assert score_sum.shape == (4, 256, 8)
    assert score_sum.dtype == torch.float32
    assert torch.equal(score_sum, torch.zeros(4, 256, 8))


def test_build_rejects_unknown_dtype():
    with pytest.raises(ValueError):
        build_kv_cache(
            make_hf(), num_blocks=4, block_size=256, kvcache_dtype="fp8", device="cpu"
        )


def test_bind_places_scale_cache_on_modules_under_same_index():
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
    payload, scale_cache, score_sum = build_kv_cache(
        hf, num_blocks=4, block_size=256, kvcache_dtype="int8", device="cpu"
    )
    bound = bind_kv_cache_to_modules(model, payload, scale_cache, score_sum)
    assert bound == 28
    for i, attn in enumerate(model._attns):
        assert attn.k_cache.data_ptr() == payload[0, i].data_ptr()
        assert attn.v_cache.data_ptr() == payload[1, i].data_ptr()
        assert attn.k_scale_cache.data_ptr() == scale_cache[0, i].data_ptr()
        assert attn.v_scale_cache.data_ptr() == scale_cache[1, i].data_ptr()
        # 全层共享同一驱逐分数张量，并按执行顺序绑定唯一层号。
        assert attn.kv_score_sum.data_ptr() == score_sum.data_ptr()
        assert attn.layer_id == i


def test_bind_fp16_leaves_scale_cache_empty_and_binds_score_sidecar():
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
    payload, scale_cache, score_sum = build_kv_cache(
        hf, num_blocks=4, block_size=256, kvcache_dtype="fp16", device="cpu"
    )
    bind_kv_cache_to_modules(model, payload, scale_cache, score_sum)
    # 原精度 payload 没有 scale 页，但 score 页是独立的驱逐元数据。
    assert not hasattr(model._attns[0], "k_scale_cache")
    assert model._attns[0].kv_score_sum is score_sum
    assert model._attns[0].layer_id == 0


def test_config_has_kvcache_dtype_default_fp16():
    from dataclasses import fields

    from myvllm.config import Config

    f = {x.name: x for x in fields(Config)}
    assert "kvcache_dtype" in f
    assert f["kvcache_dtype"].default == "fp16"


def test_attention_declares_empty_scale_cache_without_legacy_scale():
    from myvllm.layers.attention import Attention

    attn = Attention(num_heads=32, head_dim=128, scale=0.1, num_kv_heads=8)
    assert attn.k_scale_cache.numel() == 0
    assert attn.v_scale_cache.numel() == 0
    assert not hasattr(attn, "k_scale")
    assert not hasattr(attn, "v_scale")


def test_block_bytes_drops_score_when_eviction_disabled():
    hf = make_hf()
    bs = 256
    with_score = kv_block_bytes(hf, bs, "int8", enable_eviction_score=True)
    without = kv_block_bytes(hf, bs, "int8", enable_eviction_score=False)
    expected_score_bytes = bs * hf.num_key_value_heads * 4
    assert with_score - without == expected_score_bytes


def test_build_skips_score_table_when_eviction_disabled_for_all_payload_dtypes():
    """关驱逐时 score_sum 为 None——写入核据此把 HAS_SCORE 特化成 False。

    payload 与缩放页必须照常分配：INT8 回读不依赖驱逐，两者不是一回事。
    """
    hf = make_hf()
    payload, scale_cache, score_sum = build_kv_cache(
        hf,
        num_blocks=4,
        block_size=16,
        kvcache_dtype="int8",
        device="cpu",
        enable_eviction_score=False,
    )
    assert score_sum is None
    assert payload.shape == (2, 28, 4, 16, 8, 128)
    assert scale_cache.shape == (2, 28, 4, 16, 8)

    fp_payload, fp_scale_cache, fp_score_sum = build_kv_cache(
        hf,
        num_blocks=4,
        block_size=16,
        kvcache_dtype="fp16",
        device="cpu",
        enable_eviction_score=False,
    )
    assert fp_scale_cache is None
    assert fp_score_sum is None
    assert fp_payload.dtype == torch.float16


def test_bind_leaves_score_attribute_empty_when_table_absent():
    """score_sum=None 时不动模块属性，`Attention` 的 numel() 判空才会给出 None。"""
    from myvllm.layers.attention import Attention

    hf = make_hf()
    payload, scale_cache, score_sum = build_kv_cache(
        hf,
        num_blocks=4,
        block_size=16,
        kvcache_dtype="int8",
        device="cpu",
        enable_eviction_score=False,
    )
    assert score_sum is None

    class FakeModel:
        def __init__(self, layers):
            self._layers = layers

        def modules(self):
            return iter(self._layers)

    layers = [
        Attention(num_heads=32, head_dim=128, scale=0.1, num_kv_heads=8)
        for _ in range(hf.num_hidden_layers)
    ]
    bound = bind_kv_cache_to_modules(FakeModel(layers), payload, scale_cache, score_sum)
    assert bound == hf.num_hidden_layers
    assert all(layer.kv_score_sum.numel() == 0 for layer in layers)
    assert all(layer.k_scale_cache.numel() > 0 for layer in layers)
