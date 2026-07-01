"""`build_kv_backend` 的完整能力矩阵（T12，spec §3.7）逐格验证。

判据是迁移 spec §3.7 表格「本轮结束时的目标状态」：8 个 `(mode, attention_backend)`
组合 × 3 条路径（新鲜 prefill / 分页 prefill / decode），每个 ❌ 格必须抛显式异常
且异常信息指明缺哪一档，不允许静默回落到别的 backend。

形状统一用原生 CUDA v1 冻结工作点（head_dim=128, num_kv_heads=8, num_q_heads=32），
block_size 按 attention_backend 取值：cuda/triton 用 nano-vLLM 默认 16，flash_attn
用它自己的外部约束 256（`RuntimeError: Paged KV cache block size must be divisible
by 256`，与本项目的 kvcache_block_size 契约无关，是被测第三方库的独立要求）。
"""

from types import SimpleNamespace

import pytest
import torch

from myvllm.engine.kv_backend import KVCacheStorage, build_kv_backend

pytestmark = pytest.mark.gpu

NUM_Q_HEADS, NUM_KV_HEADS, HEAD_DIM = 32, 8, 128
CONTEXT_LEN = 17  # 覆盖非整块边界，不影响本文件只关心"能不能跑"的判据


def _block_size_for(attention_backend: str) -> int:
    # flash_attn 的 paged KV 要求 page size 整除 256，是外部库约束，不是本项目的
    # kvcache_block_size 契约（那个默认 16，见 CLAUDE.md）。
    return 256 if attention_backend == "flash_attn" else 16


def _fp16_storage(block_size, dtype=torch.float16):
    return KVCacheStorage(
        k_cache=torch.zeros(4, block_size, NUM_KV_HEADS, HEAD_DIM, dtype=dtype, device="cuda"),
        v_cache=torch.zeros(4, block_size, NUM_KV_HEADS, HEAD_DIM, dtype=dtype, device="cuda"),
        k_scale_cache=None,
        v_scale_cache=None,
    )


def _quantized_storage(block_size, payload_dtype):
    return KVCacheStorage(
        k_cache=torch.zeros(4, block_size, NUM_KV_HEADS, HEAD_DIM, dtype=payload_dtype, device="cuda"),
        v_cache=torch.zeros(4, block_size, NUM_KV_HEADS, HEAD_DIM, dtype=payload_dtype, device="cuda"),
        k_scale_cache=torch.ones(4, block_size, NUM_KV_HEADS, dtype=torch.float32, device="cuda"),
        v_scale_cache=torch.ones(4, block_size, NUM_KV_HEADS, dtype=torch.float32, device="cuda"),
    )


def _fresh_prefill_metadata(num_new=5):
    return SimpleNamespace(
        slot_mapping=torch.arange(num_new, dtype=torch.int32, device="cuda"),
        block_tables=None,
        cu_seqlens_q=torch.tensor([0, num_new], dtype=torch.int32, device="cuda"),
        cu_seqlens_k=torch.tensor([0, num_new], dtype=torch.int32, device="cuda"),
        max_seqlen_q=num_new,
        max_seqlen_k=num_new,
    )


def _paged_prefill_metadata(num_new=2, cached=CONTEXT_LEN - 2):
    return SimpleNamespace(
        slot_mapping=torch.arange(cached, cached + num_new, dtype=torch.int32, device="cuda"),
        block_tables=torch.tensor([[0, 1]], dtype=torch.int32, device="cuda"),
        cu_seqlens_q=torch.tensor([0, num_new], dtype=torch.int32, device="cuda"),
        cu_seqlens_k=torch.tensor([0, cached + num_new], dtype=torch.int32, device="cuda"),
        max_seqlen_q=num_new,
        max_seqlen_k=cached + num_new,
    )


def _decode_metadata(context_len=CONTEXT_LEN):
    return SimpleNamespace(
        slot_mapping=torch.tensor([context_len - 1], dtype=torch.int32, device="cuda"),
        block_tables=torch.tensor([[0, 1]], dtype=torch.int32, device="cuda"),
        context_lens=torch.tensor([context_len], dtype=torch.int32, device="cuda"),
        max_seqlen_k=context_len,
    )


def _qkv(storage_dtype, num_tokens):
    dtype = storage_dtype if storage_dtype in (torch.float16, torch.bfloat16) else torch.float16
    q = torch.randn(num_tokens, NUM_Q_HEADS, HEAD_DIM, dtype=dtype, device="cuda")
    k = torch.randn(num_tokens, NUM_KV_HEADS, HEAD_DIM, dtype=dtype, device="cuda")
    v = torch.randn_like(k)
    return q, k, v


# (kvcache_dtype, attention_backend, fresh_prefill_ok, paged_prefill_ok, decode_ok)
CAPABILITY_MATRIX = [
    ("fp16", "triton", True, True, True),
    ("fp16", "flash_attn", True, True, True),
    ("fp16", "cuda", True, True, True),
    ("int8", "triton", True, True, True),
    ("int8", "cuda", True, True, True),
    ("int8", "flash_attn", False, False, False),
    ("fp8_per_token_head", "triton", True, True, True),
    ("fp8_per_token_head", "cuda", True, True, True),
]


def _make_storage(kvcache_dtype, block_size):
    if kvcache_dtype == "fp16":
        return _fp16_storage(block_size)
    if kvcache_dtype == "int8":
        return _quantized_storage(block_size, torch.int8)
    if kvcache_dtype == "fp8_per_token_head":
        return _quantized_storage(block_size, torch.float8_e4m3fn)
    raise ValueError(kvcache_dtype)


@pytest.mark.parametrize(
    ("kvcache_dtype", "attention_backend", "fresh_ok", "paged_ok", "decode_ok"),
    CAPABILITY_MATRIX,
)
def test_capability_matrix_fresh_prefill(kvcache_dtype, attention_backend, fresh_ok, paged_ok, decode_ok):
    del paged_ok, decode_ok
    try:
        backend = build_kv_backend(kvcache_dtype, attention_backend)
    except (ValueError, NotImplementedError, ImportError):
        # 该组合在 build 期就整体不可实现（三列全 ❌ 的行），fresh_ok 自然也是 False。
        assert fresh_ok is False
        return

    storage = _make_storage(kvcache_dtype, _block_size_for(attention_backend))
    metadata = _fresh_prefill_metadata()
    q, k, v = _qkv(storage.k_cache.dtype, num_tokens=metadata.max_seqlen_q)

    if fresh_ok:
        out = backend.prefill(q, k, v, storage, metadata, 0.125)
        assert torch.isfinite(out.float()).all()
    else:
        with pytest.raises((NotImplementedError, ValueError, ImportError, RuntimeError)):
            backend.prefill(q, k, v, storage, metadata, 0.125)


@pytest.mark.parametrize(
    ("kvcache_dtype", "attention_backend", "fresh_ok", "paged_ok", "decode_ok"),
    CAPABILITY_MATRIX,
)
def test_capability_matrix_paged_prefill(kvcache_dtype, attention_backend, fresh_ok, paged_ok, decode_ok):
    del fresh_ok, decode_ok
    try:
        backend = build_kv_backend(kvcache_dtype, attention_backend)
    except (ValueError, NotImplementedError, ImportError):
        assert paged_ok is False
        return

    storage = _make_storage(kvcache_dtype, _block_size_for(attention_backend))
    # 预先写入被"缓存"的前缀部分，让分页路径读到有效数据而不是垃圾。
    seed_metadata = SimpleNamespace(slot_mapping=torch.arange(CONTEXT_LEN - 2, dtype=torch.int32, device="cuda"))
    seed_q, seed_k, seed_v = _qkv(storage.k_cache.dtype, num_tokens=CONTEXT_LEN - 2)
    backend._store(seed_k, seed_v, storage, seed_metadata)

    metadata = _paged_prefill_metadata()
    q, k, v = _qkv(storage.k_cache.dtype, num_tokens=metadata.max_seqlen_q)

    if paged_ok:
        out = backend.prefill(q, k, v, storage, metadata, 0.125)
        assert torch.isfinite(out.float()).all()
    else:
        with pytest.raises((NotImplementedError, ValueError, ImportError, RuntimeError)):
            backend.prefill(q, k, v, storage, metadata, 0.125)


@pytest.mark.parametrize(
    ("kvcache_dtype", "attention_backend", "fresh_ok", "paged_ok", "decode_ok"),
    CAPABILITY_MATRIX,
)
def test_capability_matrix_decode(kvcache_dtype, attention_backend, fresh_ok, paged_ok, decode_ok):
    del fresh_ok, paged_ok
    try:
        backend = build_kv_backend(kvcache_dtype, attention_backend)
    except (ValueError, NotImplementedError, ImportError):
        assert decode_ok is False
        return

    storage = _make_storage(kvcache_dtype, _block_size_for(attention_backend))
    seed_metadata = SimpleNamespace(slot_mapping=torch.arange(CONTEXT_LEN - 1, dtype=torch.int32, device="cuda"))
    seed_q, seed_k, seed_v = _qkv(storage.k_cache.dtype, num_tokens=CONTEXT_LEN - 1)
    backend._store(seed_k, seed_v, storage, seed_metadata)

    metadata = _decode_metadata()
    q, k, v = _qkv(storage.k_cache.dtype, num_tokens=1)

    if decode_ok:
        out = backend.decode(q, k, v, storage, metadata, 0.125)
        assert torch.isfinite(out.float()).all()
    else:
        with pytest.raises((NotImplementedError, ValueError, ImportError, RuntimeError)):
            backend.decode(q, k, v, storage, metadata, 0.125)


def test_capability_matrix_covers_every_documented_combination():
    """矩阵本身要覆盖 spec §3.7 的全部 8 行，防止有人漏填。"""
    seen = {(row[0], row[1]) for row in CAPABILITY_MATRIX}
    expected = {
        ("fp16", "triton"),
        ("fp16", "flash_attn"),
        ("fp16", "cuda"),
        ("int8", "triton"),
        ("int8", "cuda"),
        ("int8", "flash_attn"),
        ("fp8_per_token_head", "triton"),
        ("fp8_per_token_head", "cuda"),
    }
    assert seen == expected
