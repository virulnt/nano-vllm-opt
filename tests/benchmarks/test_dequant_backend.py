"""乙档引擎级 backend：与丙档（融合）写侧一致、读侧数值等价。"""
from types import SimpleNamespace

import pytest
import torch

from myvllm.engine.kv_backend import KVCacheStorage, QuantizedKVBackend
from myvllm.engine.kv_quant import KVQuantMode

pytestmark = pytest.mark.gpu

BLOCKS, BLOCK_SIZE, HEADS, DIM = 6, 256, 4, 64


def _int8_storage():
    """缩放页恒为 FP32，与模型 dtype 无关（scale-only 对称契约）。"""
    return KVCacheStorage(
        k_cache=torch.zeros(BLOCKS, BLOCK_SIZE, HEADS, DIM,
                            dtype=torch.int8, device="cuda"),
        v_cache=torch.zeros(BLOCKS, BLOCK_SIZE, HEADS, DIM,
                            dtype=torch.int8, device="cuda"),
        k_scale_cache=torch.zeros(BLOCKS, BLOCK_SIZE, HEADS,
                                  dtype=torch.float32, device="cuda"),
        v_scale_cache=torch.zeros(BLOCKS, BLOCK_SIZE, HEADS,
                                  dtype=torch.float32, device="cuda"),
    )


def _metadata(*, prefill, num_new, context_len, paged=True):
    block_ids = list(range((context_len + BLOCK_SIZE - 1) // BLOCK_SIZE))
    start = context_len - num_new
    slots = torch.tensor(
        [start + i for i in range(num_new)], dtype=torch.int32, device="cuda"
    )
    return SimpleNamespace(
        is_prefill=prefill,
        slot_mapping=slots,
        cu_seqlens_q=torch.tensor([0, num_new], dtype=torch.int32, device="cuda"),
        cu_seqlens_k=torch.tensor([0, context_len], dtype=torch.int32, device="cuda"),
        max_seqlen_q=num_new,
        max_seqlen_k=context_len,
        context_lens=torch.tensor([context_len], dtype=torch.int32, device="cuda"),
        block_tables=(
            torch.tensor([block_ids], dtype=torch.int32, device="cuda")
            if paged else None
        ),
    )


def _seed_context(storage, context_len):
    """先用融合写入核把整段上下文写进 INT8 页，两档读的是同一份数据。"""
    k = torch.randn(context_len, HEADS, DIM, dtype=torch.float16, device="cuda")
    v = torch.randn_like(k)
    meta = SimpleNamespace(
        slot_mapping=torch.arange(context_len, dtype=torch.int32, device="cuda")
    )
    QuantizedKVBackend(KVQuantMode.INT8_PER_TOKEN_HEAD)._store(k, v, storage, meta)
    return k, v


def test_decode_matches_fused_backend():
    from tests.benchmarks.dequant_backend import DequantInt8KVBackend

    torch.manual_seed(0)
    storage = _int8_storage()
    context_len = 300
    _seed_context(storage, context_len - 1)

    q = torch.randn(1, 8, DIM, dtype=torch.float16, device="cuda")
    new_k = torch.randn(1, HEADS, DIM, dtype=torch.float16, device="cuda")
    new_v = torch.randn_like(new_k)
    scale = DIM ** -0.5

    fused = QuantizedKVBackend(KVQuantMode.INT8_PER_TOKEN_HEAD).decode(
        q, new_k, new_v, storage,
        _metadata(prefill=False, num_new=1, context_len=context_len), scale,
    )
    tier_b = DequantInt8KVBackend().decode(
        q, new_k, new_v, storage,
        _metadata(prefill=False, num_new=1, context_len=context_len), scale,
    )
    # 两档读的是同一批已量化的字节，差异只来自累加顺序与中间精度。
    torch.testing.assert_close(tier_b, fused, rtol=2e-2, atol=2e-2)


def test_paged_prefill_matches_fused_backend():
    from tests.benchmarks.dequant_backend import DequantInt8KVBackend

    torch.manual_seed(1)
    storage = _int8_storage()
    context_len, num_new = 512, 128
    _seed_context(storage, context_len - num_new)

    q = torch.randn(num_new, 8, DIM, dtype=torch.float16, device="cuda")
    new_k = torch.randn(num_new, HEADS, DIM, dtype=torch.float16, device="cuda")
    new_v = torch.randn_like(new_k)
    scale = DIM ** -0.5

    fused = QuantizedKVBackend(KVQuantMode.INT8_PER_TOKEN_HEAD).prefill(
        q, new_k, new_v, storage,
        _metadata(prefill=True, num_new=num_new, context_len=context_len), scale,
    )
    tier_b = DequantInt8KVBackend().prefill(
        q, new_k, new_v, storage,
        _metadata(prefill=True, num_new=num_new, context_len=context_len), scale,
    )
    torch.testing.assert_close(tier_b, fused, rtol=2e-2, atol=2e-2)


def test_fresh_prefill_takes_raw_high_precision_path_like_fused():
    """block_tables 为 None 时两档都直接用 raw K/V，不经量化往返。"""
    from tests.benchmarks.dequant_backend import DequantInt8KVBackend

    torch.manual_seed(2)
    storage = _int8_storage()
    num_new = 64
    q = torch.randn(num_new, 8, DIM, dtype=torch.float16, device="cuda")
    k = torch.randn(num_new, HEADS, DIM, dtype=torch.float16, device="cuda")
    v = torch.randn_like(k)
    meta = _metadata(prefill=True, num_new=num_new, context_len=num_new, paged=False)
    scale = DIM ** -0.5

    fused = QuantizedKVBackend(KVQuantMode.INT8_PER_TOKEN_HEAD).prefill(q, k, v, storage, meta, scale)
    tier_b = DequantInt8KVBackend().prefill(q, k, v, storage, meta, scale)
    torch.testing.assert_close(tier_b, fused, rtol=0, atol=0)


def test_backend_not_reachable_from_build_kv_backend():
    """乙档不进正式配置面：build_kv_backend 只认 fp16 与 int8（融合）。"""
    from myvllm.engine.kv_backend import build_kv_backend
    from tests.benchmarks.dequant_backend import DequantInt8KVBackend

    assert not isinstance(build_kv_backend("int8"), DequantInt8KVBackend)
    assert isinstance(build_kv_backend("int8"), QuantizedKVBackend)
    with pytest.raises(ValueError):
        build_kv_backend("dequant_int8")


def test_materialized_bytes_recorded_for_byte_account():
    from tests.benchmarks.dequant_backend import DequantInt8KVBackend

    torch.manual_seed(3)
    storage = _int8_storage()
    context_len = 512
    _seed_context(storage, context_len - 1)
    backend = DequantInt8KVBackend()
    q = torch.randn(1, 8, DIM, dtype=torch.float16, device="cuda")
    new_k = torch.randn(1, HEADS, DIM, dtype=torch.float16, device="cuda")
    backend.decode(
        q, new_k, torch.randn_like(new_k), storage,
        _metadata(prefill=False, num_new=1, context_len=context_len), DIM ** -0.5,
    )
    # 2 块 × 256 token × 4 头 × 64 维 × 2 字节 × K/V 两路
    assert backend.last_materialized_bytes == 2 * 2 * 256 * 4 * 64 * 2
