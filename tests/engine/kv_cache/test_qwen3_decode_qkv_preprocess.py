import pytest
import torch
from torch import nn

import myvllm.models.qwen3 as qwen3
from myvllm.engine.kv_backend import KVCacheStorage
from myvllm.utils.context import reset_context, set_context


class _FailNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(128))
        self.eps = 1e-6

    def forward(self, _):
        raise AssertionError("fused decode 不得调用独立 Q/K norm")


class _FailRotary(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("cos_sin_cache", torch.zeros(4096, 1, 128))

    def forward(self, *_):
        raise AssertionError("fused decode 不得调用独立 RoPE")


class _CachedAttention(nn.Module):
    def __init__(self):
        super().__init__()
        shape = (1, 16, 8, 128)
        self.storage = KVCacheStorage(
            torch.zeros(shape, dtype=torch.int8),
            torch.zeros(shape, dtype=torch.int8),
            torch.ones(shape[:-1], dtype=torch.float32),
            torch.ones(shape[:-1], dtype=torch.float32),
            torch.zeros(shape[:-1], dtype=torch.float32),
            7,
        )
        self.cached_calls = []

    def _storage(self):
        return self.storage

    def decode_cached(self, query):
        self.cached_calls.append(query)
        return query

    def forward(self, *_):
        raise AssertionError("fused decode 不得调用普通 Attention.forward 双写 cache")


def _attention() -> qwen3.Qwen3Attention:
    module = qwen3.Qwen3Attention.__new__(qwen3.Qwen3Attention)
    nn.Module.__init__(module)
    module.q_size = 32 * 128
    module.kv_size = 8 * 128
    module.num_heads = 32
    module.num_kv_heads = 8
    module.head_dim = 128
    module.qkv_bias = False
    module.decode_qkv_preprocess_backend = "cuda"
    module.q_norm = _FailNorm()
    module.k_norm = _FailNorm()
    module.rotary_emb = _FailRotary()
    module.attn = _CachedAttention()
    module.o_proj = nn.Identity()
    return module


def test_qwen3_fused_decode_calls_store_then_cached_consumer_without_double_write(monkeypatch):
    module = _attention()
    qkv = torch.randn(2, 6144)
    positions = torch.tensor([15, 16], dtype=torch.int64)
    slots = torch.tensor([3, -1], dtype=torch.int32)
    calls = []

    def fake_fused(*args, **kwargs):
        calls.append((args, kwargs))
        assert args[0] is qkv
        assert args[1] is positions
        assert args[6] is slots
        assert kwargs["score_sum"] is module.attn.storage.score_sum
        assert kwargs["layer_id"] == 7
        return qkv[:, : 32 * 128].view(2, 32, 128)

    monkeypatch.setattr(qwen3, "fused_qk_norm_rope_quant_store", fake_fused)
    set_context(False, slot_mapping=slots)
    try:
        output = module._forward_qkv(positions, qkv)
    finally:
        reset_context()

    assert len(calls) == 1
    assert len(module.attn.cached_calls) == 1
    assert module.attn.cached_calls[0].untyped_storage().data_ptr() == qkv.untyped_storage().data_ptr()
    assert output.shape == (2, 4096)


def test_qwen3_preprocess_backend_setter_is_explicit():
    previous = qwen3.get_decode_qkv_preprocess_backend()
    try:
        qwen3.set_decode_qkv_preprocess_backend("cuda")
        assert qwen3.get_decode_qkv_preprocess_backend() == "cuda"
        with pytest.raises(ValueError, match="未知"):
            qwen3.set_decode_qkv_preprocess_backend("auto")
    finally:
        qwen3.set_decode_qkv_preprocess_backend(previous)
