"""KV backend 抽象的调用顺序与 Attention 接线测试。"""

from types import SimpleNamespace

import pytest
import torch

import myvllm.engine.kv_backend as kv_backend
import operators.kv_cache.triton as triton_kv
from myvllm.engine.kv_backend import (
    Fp16KVBackend,
    KVCacheStorage,
    QuantizedKVBackend,
    TorchReferenceKVBackend,
    build_kv_backend,
    get_kv_backend,
    set_kv_backend,
)
from myvllm.engine.kv_quant import KVQuantMode
from myvllm.layers.attention import Attention
from myvllm.utils.context import PrefillGroup, reset_context, set_context
from operators.kv_cache.pytorch import (
    paged_attention_int8_reference,
    paged_prefill_attention_int8_reference,
    scatter_int8_reference,
)


def _storage(dtype=torch.float16):
    return KVCacheStorage(
        k_cache=torch.empty(3, 256, 2, 64, dtype=dtype),
        v_cache=torch.empty(3, 256, 2, 64, dtype=dtype),
        k_scale_cache=None,
        v_scale_cache=None,
    )


def _metadata(*, prefill, paged):
    return SimpleNamespace(
        is_prefill=prefill,
        slot_mapping=torch.tensor([0, 1], dtype=torch.int32),
        cu_seqlens_q=torch.tensor([0, 2], dtype=torch.int32),
        cu_seqlens_k=torch.tensor([0, 2], dtype=torch.int32),
        max_seqlen_q=2,
        max_seqlen_k=2,
        context_lens=torch.tensor([2], dtype=torch.int32),
        block_tables=(torch.tensor([[0]], dtype=torch.int32) if paged else None),
    )


@pytest.mark.parametrize(
    ("method", "paged", "kernel_name"),
    [
        ("prefill", False, "varlen_prefill_triton"),
        ("prefill", True, "paged_prefill_triton"),
        ("decode", True, "paged_decode_triton"),
    ],
)
def test_fp16_backend_preserves_store_then_kernel_order(monkeypatch, method, paged, kernel_name):
    calls = []
    expected = torch.randn(2, 4, 64)

    monkeypatch.setattr(
        kv_backend,
        "store_kvcache",
        lambda *args, **kwargs: calls.append("store"),
    )

    def fake_kernel(*args, **kwargs):
        calls.append(kernel_name)
        return expected

    monkeypatch.setattr(kv_backend, kernel_name, fake_kernel)
    backend = Fp16KVBackend("triton")
    q = torch.randn(2, 4, 64)
    k = torch.randn(2, 2, 64)
    v = torch.randn_like(k)

    actual = getattr(backend, method)(q, k, v, _storage(), _metadata(prefill=method == "prefill", paged=paged), 0.125)

    assert actual is expected
    assert calls == ["store", kernel_name]


def test_decode_cached_consumes_without_store(monkeypatch):
    calls = []
    expected = torch.randn(2, 4, 64)
    monkeypatch.setattr(kv_backend, "store_kvcache", lambda *args: calls.append("store"))
    monkeypatch.setattr(
        kv_backend,
        "paged_decode_triton",
        lambda *args, **kwargs: calls.append("consume") or expected,
    )
    backend = Fp16KVBackend("triton")

    actual = backend.decode_cached(
        torch.randn(2, 4, 64),
        _storage(),
        _metadata(prefill=False, paged=True),
        0.125,
    )

    assert actual is expected
    assert calls == ["consume"]

    with pytest.raises(RuntimeError, match="只允许 decode"):
        backend.decode_cached(
            torch.randn(2, 4, 64),
            _storage(),
            _metadata(prefill=True, paged=True),
            0.125,
        )
    assert calls == ["consume"]


def test_attention_forward_only_delegates_to_current_backend():
    class RecordingBackend:
        def __init__(self):
            self.call = None
            self.output = torch.randn(2, 4, 64)

        def prefill(self, q, k, v, storage, metadata, softmax_scale):
            self.call = ("prefill", q, k, v, storage, metadata, softmax_scale)
            return self.output

        def decode(self, q, k, v, storage, metadata, softmax_scale):
            self.call = ("decode", q, k, v, storage, metadata, softmax_scale)
            return self.output

        def decode_cached(self, q, storage, metadata, softmax_scale):
            self.call = ("decode_cached", q, storage, metadata, softmax_scale)
            return self.output

    backend = RecordingBackend()
    previous = get_kv_backend()
    set_kv_backend(backend)
    try:
        attention = Attention(4, 64, 0.125, 2)
        attention.k_cache = torch.empty(3, 256, 2, 64)
        attention.v_cache = torch.empty_like(attention.k_cache)
        q = torch.randn(2, 4, 64)
        k = torch.randn(2, 2, 64)
        v = torch.randn_like(k)
        set_context(True, slot_mapping=torch.tensor([0, 1], dtype=torch.int32))

        actual = attention(q, k, v)

        assert actual is backend.output
        assert backend.call[0] == "prefill"
        assert backend.call[1:4] == (q, k, v)
        storage = backend.call[4]
        assert storage.k_cache is attention.k_cache
        assert storage.v_cache is attention.v_cache
        assert storage.k_scale_cache is None
        assert storage.v_scale_cache is None
        assert storage.layer_id == -1
        assert backend.call[5].is_prefill
        assert backend.call[6] == attention.scale
    finally:
        reset_context()
        set_kv_backend(previous)


def test_attention_decode_cached_delegates_and_rejects_prefill():
    class RecordingBackend:
        def __init__(self):
            self.call = None
            self.output = torch.randn(2, 4, 64)

        def decode_cached(self, q, storage, metadata, softmax_scale):
            self.call = (q, storage, metadata, softmax_scale)
            return self.output

    backend = RecordingBackend()
    previous = get_kv_backend()
    set_kv_backend(backend)
    try:
        attention = Attention(4, 64, 0.125, 2)
        attention.k_cache = torch.empty(3, 256, 2, 64)
        attention.v_cache = torch.empty_like(attention.k_cache)
        query = torch.randn(2, 4, 64)
        set_context(False)

        assert attention.decode_cached(query) is backend.output
        assert backend.call[0] is query
        assert backend.call[1].k_cache is attention.k_cache
        assert backend.call[2].is_prefill is False

        set_context(True)
        with pytest.raises(RuntimeError, match="只允许 decode"):
            attention.decode_cached(query)
    finally:
        reset_context()
        set_kv_backend(previous)


@pytest.mark.parametrize("with_score", [False, True])
def test_fp16_store_dispatches_score_and_layer_id(monkeypatch, with_score):
    storage = _storage()
    storage.score_sum = torch.zeros(3, 256, 2, dtype=torch.float32) if with_score else None
    storage.layer_id = 3
    metadata = SimpleNamespace(slot_mapping=torch.tensor([0, 1], dtype=torch.int32))
    calls = []
    monkeypatch.setattr(
        kv_backend,
        "store_kvcache",
        lambda *args, **kwargs: calls.append(kwargs),
    )

    Fp16KVBackend("triton")._store(torch.randn(2, 2, 64), torch.randn(2, 2, 64), storage, metadata)

    assert calls[0]["score_sum"] is storage.score_sum
    assert calls[0]["layer_id"] == 3


def test_fp16_backend_rejects_unknown_attention_backend():
    with pytest.raises(ValueError, match="attention_backend"):
        Fp16KVBackend("unknown")


@pytest.mark.parametrize("with_score", [False, True])
def test_quantized_store_dispatches_idempotent_score_and_layer_id(monkeypatch, with_score):
    storage = _int8_storage(torch.float16, heads=2, head_dim=64)
    storage.score_sum = torch.zeros(2, 256, 2, dtype=torch.float32) if with_score else None
    storage.layer_id = 3
    metadata = SimpleNamespace(slot_mapping=torch.tensor([0, 1], dtype=torch.int32))
    calls = []

    monkeypatch.setattr(
        triton_kv,
        "quantize_and_scatter_per_token_head",
        lambda *args, **kwargs: calls.append(kwargs),
    )
    key = torch.randn(2, 2, 64, dtype=torch.float16)
    QuantizedKVBackend(KVQuantMode.INT8_PER_TOKEN_HEAD)._store(key, key, storage, metadata)

    assert calls[0]["score_sum"] is storage.score_sum
    assert calls[0]["layer_id"] == 3


def test_quantized_backend_rejects_unknown_attention_backend():
    with pytest.raises(ValueError, match="triton 或 cuda"):
        QuantizedKVBackend(KVQuantMode.INT8_PER_TOKEN_HEAD, "flash_attn")


def test_quantized_backend_accepts_fp8_with_cuda_attention_backend():
    """FP8 CUDA 的 store + warp 协作 decode 是显式可选路径。"""
    backend = QuantizedKVBackend(KVQuantMode.FP8_PER_TOKEN_HEAD, "cuda")
    assert backend.attention_backend == "cuda"


def test_quantized_backend_accepts_int8_with_cuda_attention_backend():
    backend = QuantizedKVBackend(KVQuantMode.INT8_PER_TOKEN_HEAD, "cuda")
    assert backend.attention_backend == "cuda"


def test_quantized_backend_rejects_unsupported_mode():
    with pytest.raises(ValueError, match="KV 量化模式"):
        QuantizedKVBackend(KVQuantMode.NONE)


def _int8_storage(dtype, *, device="cpu", blocks=2, heads=2, head_dim=64, payload_dtype=torch.int8):
    """dtype 只决定 K/V 输入精度；payload 可为 INT8/FP8，缩放页恒为 FP32。"""
    return KVCacheStorage(
        k_cache=torch.zeros(blocks, 256, heads, head_dim, dtype=payload_dtype, device=device),
        v_cache=torch.zeros(blocks, 256, heads, head_dim, dtype=payload_dtype, device=device),
        k_scale_cache=torch.ones(blocks, 256, heads, dtype=torch.float32, device=device),
        v_scale_cache=torch.ones(blocks, 256, heads, dtype=torch.float32, device=device),
    )


def test_quantized_backend_binds_store_and_consumer_at_construction(monkeypatch):
    calls = []
    expected = torch.randn(2, 2, 64)
    monkeypatch.setattr(
        triton_kv,
        "quantize_and_scatter_per_token_head",
        lambda *args, **kwargs: calls.append("store"),
    )
    monkeypatch.setattr(
        kv_backend,
        "varlen_prefill_triton",
        lambda *args, **kwargs: calls.append("fresh") or expected,
    )
    backend = QuantizedKVBackend(KVQuantMode.INT8_PER_TOKEN_HEAD, "triton")
    monkeypatch.setattr(
        triton_kv,
        "quantize_and_scatter_per_token_head",
        lambda *args, **kwargs: pytest.fail("store 不应在热路径重新选择"),
    )
    monkeypatch.setattr(
        kv_backend,
        "varlen_prefill_triton",
        lambda *args, **kwargs: pytest.fail("consumer 不应在热路径重新选择"),
    )
    q = torch.randn(2, 2, 64)

    actual = backend.prefill(q, q, q, _int8_storage(torch.float16), _metadata(prefill=True, paged=False), 0.125)

    assert actual is expected
    assert calls == ["store", "fresh"]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_reference_backend_regular_prefill_uses_fresh_high_precision_kv(dtype):
    torch.manual_seed(11)
    storage = _int8_storage(dtype)
    q = torch.randn(3, 4, 64, dtype=dtype)
    k = torch.randn(3, 2, 64, dtype=dtype)
    v = torch.randn_like(k)
    metadata = SimpleNamespace(
        slot_mapping=torch.tensor([0, 1, 2], dtype=torch.int32),
        block_tables=None,
        cu_seqlens_q=torch.tensor([0, 3], dtype=torch.int32),
        cu_seqlens_k=torch.tensor([0, 3], dtype=torch.int32),
        max_seqlen_q=3,
    )
    from operators.mini_flash_attention.pytorch import varlen_attention_ref

    out = TorchReferenceKVBackend().prefill(q, k, v, storage, metadata, 0.125)
    expected = varlen_attention_ref(q, k, v, metadata.cu_seqlens_q, metadata.cu_seqlens_k, scale=0.125)

    assert torch.equal(out, expected)
    assert torch.count_nonzero(storage.k_cache[:1]) > 0
    assert torch.count_nonzero(storage.v_cache[:1]) > 0


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_reference_backend_prefix_prefill_reads_cached_and_new_int8(dtype):
    torch.manual_seed(12)
    storage = _int8_storage(dtype)
    past_k = torch.randn(2, 2, 64, dtype=dtype)
    past_v = torch.randn_like(past_k)
    scatter_int8_reference(
        past_k,
        past_v,
        torch.tensor([0, 1], dtype=torch.int32),
        storage.k_cache,
        storage.v_cache,
        storage.k_scale_cache,
        storage.v_scale_cache,
    )
    q = torch.randn(2, 4, 64, dtype=dtype)
    k = torch.randn(2, 2, 64, dtype=dtype)
    v = torch.randn_like(k)
    metadata = SimpleNamespace(
        slot_mapping=torch.tensor([2, 3], dtype=torch.int32),
        block_tables=torch.tensor([[0]], dtype=torch.int32),
        cu_seqlens_q=torch.tensor([0, 2], dtype=torch.int32),
        cu_seqlens_k=torch.tensor([0, 4], dtype=torch.int32),
        max_seqlen_q=2,
    )
    expected_storage = KVCacheStorage(
        *(
            tensor.clone()
            for tensor in (
                storage.k_cache,
                storage.v_cache,
                storage.k_scale_cache,
                storage.v_scale_cache,
            )
        )
    )
    scatter_int8_reference(
        k,
        v,
        metadata.slot_mapping,
        expected_storage.k_cache,
        expected_storage.v_cache,
        expected_storage.k_scale_cache,
        expected_storage.v_scale_cache,
    )
    expected = paged_prefill_attention_int8_reference(
        q,
        expected_storage.k_cache,
        expected_storage.v_cache,
        expected_storage.k_scale_cache,
        expected_storage.v_scale_cache,
        metadata.block_tables,
        metadata.cu_seqlens_q,
        metadata.cu_seqlens_k,
        scale=0.125,
    )

    out = TorchReferenceKVBackend().prefill(q, k, v, storage, metadata, 0.125)

    assert torch.equal(out, expected)
    assert torch.equal(storage.k_cache, expected_storage.k_cache)
    assert torch.equal(storage.v_scale_cache, expected_storage.v_scale_cache)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_reference_backend_decode_writes_current_token_before_attention(dtype):
    torch.manual_seed(13)
    storage = _int8_storage(dtype)
    past_k = torch.randn(2, 2, 64, dtype=dtype)
    past_v = torch.randn_like(past_k)
    scatter_int8_reference(
        past_k,
        past_v,
        torch.tensor([0, 1], dtype=torch.int32),
        storage.k_cache,
        storage.v_cache,
        storage.k_scale_cache,
        storage.v_scale_cache,
    )
    q = torch.randn(1, 4, 64, dtype=dtype)
    current_k = torch.randn(1, 2, 64, dtype=dtype)
    current_v = torch.randn_like(current_k)
    metadata = SimpleNamespace(
        slot_mapping=torch.tensor([2], dtype=torch.int32),
        block_tables=torch.tensor([[0]], dtype=torch.int32),
        context_lens=torch.tensor([3], dtype=torch.int32),
    )
    expected_storage = KVCacheStorage(
        *(
            tensor.clone()
            for tensor in (
                storage.k_cache,
                storage.v_cache,
                storage.k_scale_cache,
                storage.v_scale_cache,
            )
        )
    )
    scatter_int8_reference(
        current_k,
        current_v,
        metadata.slot_mapping,
        expected_storage.k_cache,
        expected_storage.v_cache,
        expected_storage.k_scale_cache,
        expected_storage.v_scale_cache,
    )
    expected = paged_attention_int8_reference(
        q,
        expected_storage.k_cache,
        expected_storage.v_cache,
        expected_storage.k_scale_cache,
        expected_storage.v_scale_cache,
        metadata.block_tables,
        metadata.context_lens,
        scale=0.125,
    )

    out = TorchReferenceKVBackend().decode(q, current_k, current_v, storage, metadata, 0.125)

    assert torch.equal(out, expected)
    assert torch.equal(storage.k_cache[:, 2], expected_storage.k_cache[:, 2])
    assert torch.equal(storage.v_scale_cache[:, 2], expected_storage.v_scale_cache[:, 2])


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cuda_backend_write_and_reference_decode_matches_torch_backend(dtype):
    torch.manual_seed(14)
    torch_storage = _int8_storage(dtype, device="cuda")
    cuda_storage = KVCacheStorage(
        *(
            tensor.clone()
            for tensor in (
                torch_storage.k_cache,
                torch_storage.v_cache,
                torch_storage.k_scale_cache,
                torch_storage.v_scale_cache,
            )
        )
    )
    q = torch.randn(2, 4, 64, dtype=dtype, device="cuda")
    k = torch.randn(2, 2, 64, dtype=dtype, device="cuda")
    v = torch.randn_like(k)
    metadata = SimpleNamespace(
        slot_mapping=torch.tensor([0, 256], dtype=torch.int32, device="cuda"),
        block_tables=torch.tensor([[0], [1]], dtype=torch.int32, device="cuda"),
        context_lens=torch.tensor([1, 1], dtype=torch.int32, device="cuda"),
    )

    expected = TorchReferenceKVBackend().decode(q, k, v, torch_storage, metadata, 0.125)
    actual = QuantizedKVBackend(KVQuantMode.INT8_PER_TOKEN_HEAD).decode(q, k, v, cuda_storage, metadata, 0.125)

    assert torch.equal(cuda_storage.k_cache, torch_storage.k_cache)
    assert torch.equal(cuda_storage.v_cache, torch_storage.v_cache)
    assert torch.equal(cuda_storage.k_scale_cache, torch_storage.k_scale_cache)
    assert torch.equal(cuda_storage.v_scale_cache, torch_storage.v_scale_cache)
    assert torch.equal(actual, expected)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cuda_backend_regular_prefill_keeps_attention_on_fresh_kv(dtype):
    torch.manual_seed(15)
    storage = _int8_storage(dtype, device="cuda")
    q = torch.randn(5, 4, 64, dtype=dtype, device="cuda")
    k = torch.randn(5, 2, 64, dtype=dtype, device="cuda")
    v = torch.randn_like(k)
    metadata = SimpleNamespace(
        slot_mapping=torch.arange(5, dtype=torch.int32, device="cuda"),
        block_tables=None,
        cu_seqlens_q=torch.tensor([0, 5], dtype=torch.int32, device="cuda"),
        cu_seqlens_k=torch.tensor([0, 5], dtype=torch.int32, device="cuda"),
        max_seqlen_q=5,
    )
    from operators.mini_flash_attention.pytorch import varlen_attention_ref

    actual = QuantizedKVBackend(KVQuantMode.INT8_PER_TOKEN_HEAD).prefill(q, k, v, storage, metadata, 0.125)
    expected = varlen_attention_ref(q, k, v, metadata.cu_seqlens_q, metadata.cu_seqlens_k, scale=0.125)

    tolerance = 1e-2 if dtype == torch.float16 else 5e-2
    assert (actual.float() - expected.float()).abs().max().item() < tolerance
    assert torch.count_nonzero(storage.k_cache) > 0


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cuda_backend_prefix_prefill_matches_reference_backend(dtype):
    torch.manual_seed(16)
    reference_storage = _int8_storage(dtype, device="cuda")
    cuda_storage = KVCacheStorage(
        *(
            tensor.clone()
            for tensor in (
                reference_storage.k_cache,
                reference_storage.v_cache,
                reference_storage.k_scale_cache,
                reference_storage.v_scale_cache,
            )
        )
    )
    past_k = torch.randn(2, 2, 64, dtype=dtype, device="cuda")
    past_v = torch.randn_like(past_k)
    for storage in (reference_storage, cuda_storage):
        scatter_int8_reference(
            past_k,
            past_v,
            torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
            storage.k_cache,
            storage.v_cache,
            storage.k_scale_cache,
            storage.v_scale_cache,
        )
    q = torch.randn(2, 4, 64, dtype=dtype, device="cuda")
    k = torch.randn(2, 2, 64, dtype=dtype, device="cuda")
    v = torch.randn_like(k)
    metadata = SimpleNamespace(
        slot_mapping=torch.tensor([2, 3], dtype=torch.int32, device="cuda"),
        block_tables=torch.tensor([[0]], dtype=torch.int32, device="cuda"),
        cu_seqlens_q=torch.tensor([0, 2], dtype=torch.int32, device="cuda"),
        cu_seqlens_k=torch.tensor([0, 4], dtype=torch.int32, device="cuda"),
        max_seqlen_q=2,
    )

    expected = TorchReferenceKVBackend().prefill(q, k, v, reference_storage, metadata, 0.125)
    actual = QuantizedKVBackend(KVQuantMode.INT8_PER_TOKEN_HEAD).prefill(q, k, v, cuda_storage, metadata, 0.125)

    # CUDA 路径走融合 int8 prefill（tile 内反量化 + fp16 dot），与 fp32 reference
    # 在容差内一致，而非逐位相等；store 侧仍逐位对齐 reference。
    tolerance = 1e-2 if dtype == torch.float16 else 5e-2
    assert (actual.float() - expected.float()).abs().max().item() < tolerance
    assert torch.isfinite(actual).all()
    assert torch.equal(cuda_storage.k_cache, reference_storage.k_cache)
    assert torch.equal(cuda_storage.v_scale_cache, reference_storage.v_scale_cache)


def test_build_kv_backend_selects_configured_implementation():
    assert isinstance(build_kv_backend("fp16", "triton"), Fp16KVBackend)
    assert isinstance(build_kv_backend("fp16", "cuda"), Fp16KVBackend)
    assert build_kv_backend("fp16", "cuda").attention_backend == "cuda"
    assert isinstance(build_kv_backend("int8", "triton"), QuantizedKVBackend)
    with pytest.raises(ValueError, match="flash_attn"):
        build_kv_backend("int8", "flash_attn")


@pytest.mark.gpu
def test_cuda_backend_decode_dispatches_to_fused_kernel(monkeypatch):
    dtype = torch.float16
    storage = _int8_storage(dtype, device="cuda")
    q = torch.randn(1, 4, 64, dtype=dtype, device="cuda")
    k = torch.randn(1, 2, 64, dtype=dtype, device="cuda")
    v = torch.randn_like(k)
    metadata = SimpleNamespace(
        slot_mapping=torch.tensor([0], dtype=torch.int32, device="cuda"),
        block_tables=torch.tensor([[0]], dtype=torch.int32, device="cuda"),
        context_lens=torch.tensor([1], dtype=torch.int32, device="cuda"),
        max_seqlen_k=8192,
    )
    sentinel = torch.randn_like(q)
    calls = []

    def fake_decode(*args, **kwargs):
        calls.append((args, kwargs))
        return sentinel

    monkeypatch.setattr(kv_backend, "paged_decode_quantized", fake_decode, raising=False)

    actual = QuantizedKVBackend(KVQuantMode.INT8_PER_TOKEN_HEAD).decode(q, k, v, storage, metadata, 0.125)

    assert actual is sentinel
    assert len(calls) == 1
    assert calls[0][0] == (q, storage, metadata, 0.125)
    assert calls[0][1] == {}


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_quantized_backend_cuda_store_matches_triton_store(dtype):
    """T8：attention_backend='cuda' 的写入必须与 triton 逐位一致（写核生产化）。"""
    torch.manual_seed(20)
    triton_storage = _int8_storage(dtype, device="cuda")
    cuda_storage = KVCacheStorage(
        *(
            tensor.clone()
            for tensor in (
                triton_storage.k_cache,
                triton_storage.v_cache,
                triton_storage.k_scale_cache,
                triton_storage.v_scale_cache,
            )
        )
    )
    k = torch.randn(2, 2, 64, dtype=dtype, device="cuda")
    v = torch.randn_like(k)
    metadata = SimpleNamespace(slot_mapping=torch.tensor([0, 256], dtype=torch.int32, device="cuda"))

    QuantizedKVBackend(KVQuantMode.INT8_PER_TOKEN_HEAD, "triton")._store(k, v, triton_storage, metadata)
    QuantizedKVBackend(KVQuantMode.INT8_PER_TOKEN_HEAD, "cuda")._store(k, v, cuda_storage, metadata)

    assert torch.equal(cuda_storage.k_cache, triton_storage.k_cache)
    assert torch.equal(cuda_storage.v_cache, triton_storage.v_cache)
    assert torch.equal(cuda_storage.k_scale_cache, triton_storage.k_scale_cache)
    assert torch.equal(cuda_storage.v_scale_cache, triton_storage.v_scale_cache)


@pytest.mark.gpu
@pytest.mark.parametrize(("dtype", "tolerance"), [(torch.float16, 1e-2), (torch.bfloat16, 5e-2)])
def test_quantized_backend_cuda_fresh_prefill_matches_triton_backend(dtype, tolerance):
    """新鲜 prefill 用原精度 K/V，两个 backend 在数值容差内等价。

    **判据变更记录**：这条用例原先要求两个 backend 的输出**逐位相同**，依据是当时
    二者走同一条 Triton varlen kernel（T8）。之后新鲜 prefill 改为按
    ``attention_backend`` 显式派发（量化 KV 路径不再强制依赖 Triton），两个 kernel
    的累加顺序不同，逐位一致不再成立也不应再要求。

    实测差异（seed=21、5 token、4/2 head、head_dim=64）：fp16 最大绝对差 9.8e-4、
    bf16 7.8e-3，均在本用例容差内；容差取值与同族的
    ``test_quantized_backend_cuda_paged_prefill_matches_triton_backend`` 一致。
    真实 Qwen3-4B 上短 prompt 与 2304-token 长 prompt 的贪心生成逐 token 相同，
    是这次放宽的端到端依据。

    不变式本身没有放宽：新鲜 prefill 仍然只读本轮**原精度** K/V，量化 payload 不
    参与本路径——那一条由下方的 store 断言与 `test_reference_backend_*` 覆盖。
    """
    torch.manual_seed(21)
    q = torch.randn(5, 4, 64, dtype=dtype, device="cuda")
    k = torch.randn(5, 2, 64, dtype=dtype, device="cuda")
    v = torch.randn_like(k)
    metadata = SimpleNamespace(
        slot_mapping=torch.arange(5, dtype=torch.int32, device="cuda"),
        block_tables=None,
        cu_seqlens_q=torch.tensor([0, 5], dtype=torch.int32, device="cuda"),
        cu_seqlens_k=torch.tensor([0, 5], dtype=torch.int32, device="cuda"),
        max_seqlen_q=5,
        # CUDA varlen kernel 需要 max_seqlen_k；新鲜 prefill 下它恒等于 max_seqlen_q。
        max_seqlen_k=5,
    )

    triton_storage = _int8_storage(dtype, device="cuda")
    cuda_storage = KVCacheStorage(
        *(
            tensor.clone()
            for tensor in (
                triton_storage.k_cache,
                triton_storage.v_cache,
                triton_storage.k_scale_cache,
                triton_storage.v_scale_cache,
            )
        )
    )
    expected = QuantizedKVBackend(KVQuantMode.INT8_PER_TOKEN_HEAD, "triton").prefill(
        q, k, v, triton_storage, metadata, 0.125
    )
    actual = QuantizedKVBackend(KVQuantMode.INT8_PER_TOKEN_HEAD, "cuda").prefill(q, k, v, cuda_storage, metadata, 0.125)

    torch.testing.assert_close(actual.float(), expected.float(), atol=tolerance, rtol=tolerance)
    # 写入侧不受本次派发变更影响：两条路径的量化 payload 与缩放页仍必须逐位相同。
    assert torch.equal(cuda_storage.k_cache, triton_storage.k_cache)
    assert torch.equal(cuda_storage.v_cache, triton_storage.v_cache)
    assert torch.equal(cuda_storage.k_scale_cache, triton_storage.k_scale_cache)
    assert torch.equal(cuda_storage.v_scale_cache, triton_storage.v_scale_cache)


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("mode", "payload_dtype", "dtype", "tolerance"),
    [
        (KVQuantMode.INT8_PER_TOKEN_HEAD, torch.int8, torch.float16, 1e-2),
        (KVQuantMode.FP8_PER_TOKEN_HEAD, torch.float8_e4m3fn, torch.bfloat16, 5e-2),
    ],
)
def test_quantized_backend_cuda_paged_prefill_matches_triton_backend(mode, payload_dtype, dtype, tolerance):
    """INT8/FP8 × cuda 的 prefix/chunked prefill 直接消费分页 payload/scale 页。"""
    triton_storage = _int8_storage(dtype, device="cuda", payload_dtype=payload_dtype)
    cuda_storage = KVCacheStorage(
        *(
            tensor.clone()
            for tensor in (
                triton_storage.k_cache,
                triton_storage.v_cache,
                triton_storage.k_scale_cache,
                triton_storage.v_scale_cache,
            )
        )
    )
    q = torch.randn(2, 4, 64, dtype=dtype, device="cuda")
    k = torch.randn(2, 2, 64, dtype=dtype, device="cuda")
    v = torch.randn_like(k)
    metadata = SimpleNamespace(
        slot_mapping=torch.tensor([2, 3], dtype=torch.int32, device="cuda"),
        block_tables=torch.tensor([[0]], dtype=torch.int32, device="cuda"),
        cu_seqlens_q=torch.tensor([0, 2], dtype=torch.int32, device="cuda"),
        cu_seqlens_k=torch.tensor([0, 4], dtype=torch.int32, device="cuda"),
        max_seqlen_q=2,
    )
    expected = QuantizedKVBackend(mode, "triton").prefill(q, k, v, triton_storage, metadata, 0.125)
    actual = QuantizedKVBackend(mode, "cuda").prefill(q, k, v, cuda_storage, metadata, 0.125)
    assert (actual.float() - expected.float()).abs().max().item() < tolerance


@pytest.mark.gpu
def test_quantized_backend_cuda_mixed_prefill_matches_independent_oracles():
    """cache-backed 与 fresh 行在同一 forward 分组，分别对拍分页与 raw oracle。"""
    torch.manual_seed(29)
    dtype = torch.float16
    storage = _int8_storage(dtype, device="cuda", blocks=2, heads=2, head_dim=64)
    past_k = torch.randn(2, 2, 64, dtype=dtype, device="cuda")
    past_v = torch.randn_like(past_k)
    scatter_int8_reference(
        past_k,
        past_v,
        torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
        storage.k_cache,
        storage.v_cache,
        storage.k_scale_cache,
        storage.v_scale_cache,
    )
    expected_storage = KVCacheStorage(
        *(
            tensor.clone()
            for tensor in (
                storage.k_cache,
                storage.v_cache,
                storage.k_scale_cache,
                storage.v_scale_cache,
            )
        )
    )
    q = torch.randn(4, 4, 64, dtype=dtype, device="cuda")
    k = torch.randn(4, 2, 64, dtype=dtype, device="cuda")
    v = torch.randn_like(k)
    slot_mapping = torch.tensor([2, 256, 257, 258], dtype=torch.int32, device="cuda")
    scatter_int8_reference(
        k,
        v,
        slot_mapping,
        expected_storage.k_cache,
        expected_storage.v_cache,
        expected_storage.k_scale_cache,
        expected_storage.v_scale_cache,
    )
    cached_group = PrefillGroup(
        0,
        1,
        torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
        torch.tensor([0, 3], dtype=torch.int32, device="cuda"),
        1,
        3,
        torch.tensor([[0]], dtype=torch.int32, device="cuda"),
    )
    fresh_group = PrefillGroup(
        1,
        4,
        torch.tensor([0, 3], dtype=torch.int32, device="cuda"),
        torch.tensor([0, 3], dtype=torch.int32, device="cuda"),
        3,
        3,
        None,
    )
    metadata = SimpleNamespace(
        slot_mapping=slot_mapping,
        prefill_groups=(cached_group, fresh_group),
    )

    expected_cached = paged_prefill_attention_int8_reference(
        q[:1],
        expected_storage.k_cache,
        expected_storage.v_cache,
        expected_storage.k_scale_cache,
        expected_storage.v_scale_cache,
        cached_group.block_tables,
        cached_group.cu_seqlens_q,
        cached_group.cu_seqlens_k,
        scale=0.125,
    )
    from operators.mini_flash_attention.pytorch import varlen_attention_ref

    expected_fresh = varlen_attention_ref(
        q[1:],
        k[1:],
        v[1:],
        fresh_group.cu_seqlens_q,
        fresh_group.cu_seqlens_k,
        scale=0.125,
    )
    actual = QuantizedKVBackend(KVQuantMode.INT8_PER_TOKEN_HEAD, "cuda").prefill(q, k, v, storage, metadata, 0.125)

    torch.testing.assert_close(
        actual.float(),
        torch.cat((expected_cached, expected_fresh), dim=0).float(),
        atol=1e-2,
        rtol=1e-2,
    )
    assert torch.equal(storage.k_cache, expected_storage.k_cache)
    assert torch.equal(storage.v_scale_cache, expected_storage.v_scale_cache)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_quantized_backend_cuda_decode_matches_triton_backend(dtype):
    """T9：INT8×cuda 的原生 CUDA decode（v1 单核）接线后必须与 triton 消费端容差
    一致。原生 CUDA decode 内核 v1 冻结 head_dim=128/num_q_heads=32/
    num_kv_heads=8/block_size=16（Qwen3-4B 的真实形状），本用例按该形状构造。
    """
    torch.manual_seed(30)
    num_q_heads, num_kv_heads, head_dim, block_size = 32, 8, 128, 16
    blocks, context_len = 4, 17

    def make_storage():
        return KVCacheStorage(
            k_cache=torch.zeros(blocks, block_size, num_kv_heads, head_dim, dtype=torch.int8, device="cuda"),
            v_cache=torch.zeros(blocks, block_size, num_kv_heads, head_dim, dtype=torch.int8, device="cuda"),
            k_scale_cache=torch.ones(blocks, block_size, num_kv_heads, dtype=torch.float32, device="cuda"),
            v_scale_cache=torch.ones(blocks, block_size, num_kv_heads, dtype=torch.float32, device="cuda"),
        )

    triton_storage = make_storage()
    cuda_storage = KVCacheStorage(
        *(
            tensor.clone()
            for tensor in (
                triton_storage.k_cache,
                triton_storage.v_cache,
                triton_storage.k_scale_cache,
                triton_storage.v_scale_cache,
            )
        )
    )
    q = torch.randn(1, num_q_heads, head_dim, dtype=dtype, device="cuda")
    k = torch.randn(1, num_kv_heads, head_dim, dtype=dtype, device="cuda")
    v = torch.randn_like(k)
    metadata = SimpleNamespace(
        slot_mapping=torch.tensor([context_len - 1], dtype=torch.int32, device="cuda"),
        block_tables=torch.tensor([[0, 1]], dtype=torch.int32, device="cuda"),
        context_lens=torch.tensor([context_len], dtype=torch.int32, device="cuda"),
        max_seqlen_k=context_len,
    )

    expected = QuantizedKVBackend(KVQuantMode.INT8_PER_TOKEN_HEAD, "triton").decode(
        q, k, v, triton_storage, metadata, 0.125
    )
    actual = QuantizedKVBackend(KVQuantMode.INT8_PER_TOKEN_HEAD, "cuda").decode(q, k, v, cuda_storage, metadata, 0.125)

    tolerance = 8e-3 if dtype == torch.float16 else 4e-2
    error = (actual.float() - expected.float()).abs().max().item()
    assert error < tolerance
    assert torch.isfinite(actual).all()
    # 写入侧对两个 backend 必须逐位一致（T3+T7 已验证 CUDA 写核与 Triton 逐位相等）。
    assert torch.equal(cuda_storage.k_cache, triton_storage.k_cache)
    assert torch.equal(cuda_storage.v_scale_cache, triton_storage.v_scale_cache)


@pytest.mark.gpu
def test_build_kv_backend_selects_cuda_for_int8():
    backend = build_kv_backend("int8", "cuda")
    assert isinstance(backend, QuantizedKVBackend)
    assert backend.attention_backend == "cuda"
    assert backend.mode is KVQuantMode.INT8_PER_TOKEN_HEAD


def test_build_kv_backend_selects_cuda_for_fp8():
    backend = build_kv_backend("fp8_per_token_head", "cuda")
    assert isinstance(backend, QuantizedKVBackend)
    assert backend.attention_backend == "cuda"
    assert backend.mode is KVQuantMode.FP8_PER_TOKEN_HEAD


def test_materialize_symbol_not_referenced_in_production_engine():
    """`materialize_paged_quantized_kv`（乙档物化基线，见
    `operators.kv_cache.triton.materialize_quantized`）只服务 benchmark 与正确性
    对照，不进 `__all__`，生产路径禁止引用（T5，spec §3.2）。静态扫描 `myvllm/`
    源码，不靠约定；不需要 CUDA，无 marker。
    """
    import pathlib

    import operators.kv_cache.triton as triton_kv

    assert "materialize_paged_quantized_kv" not in triton_kv.__all__

    repo_root = pathlib.Path(__file__).resolve().parents[3]
    myvllm_root = repo_root / "myvllm"
    offenders = [
        path
        for path in myvllm_root.rglob("*.py")
        if "materialize_paged_quantized_kv" in path.read_text(encoding="utf-8")
    ]
    assert not offenders, f"生产路径引用了评测专用符号: {offenders}"


# --- 新鲜 prefill 的 backend 派发（P5） ---------------------------------------


def _fresh_prefill_metadata(num_new=2):
    """block_tables=None 即新鲜 prefill：K/V 全新，seqlen_k == seqlen_q。"""
    return SimpleNamespace(
        slot_mapping=torch.arange(num_new, dtype=torch.int32),
        cu_seqlens_q=torch.tensor([0, num_new], dtype=torch.int32),
        cu_seqlens_k=torch.tensor([0, num_new], dtype=torch.int32),
        max_seqlen_q=num_new,
        max_seqlen_k=num_new,
        block_tables=None,
        is_prefill=True,
    )


def test_quantized_mixed_prefill_splits_fresh_from_cache_backed(monkeypatch):
    """mixed forward 只写一次 cache，并按组选择 paged/fresh consumer。"""
    storage = _int8_storage(torch.float16, heads=2, head_dim=64)
    groups = (
        PrefillGroup(
            0,
            2,
            torch.tensor([0, 1, 2], dtype=torch.int32),
            torch.tensor([0, 4, 9], dtype=torch.int32),
            1,
            5,
            torch.tensor([[0], [1]], dtype=torch.int32),
        ),
        PrefillGroup(
            2,
            5,
            torch.tensor([0, 3], dtype=torch.int32),
            torch.tensor([0, 3], dtype=torch.int32),
            3,
            3,
            None,
        ),
    )
    metadata = SimpleNamespace(
        slot_mapping=torch.arange(5, dtype=torch.int32),
        prefill_groups=groups,
    )
    q = torch.randn(5, 2, 64, dtype=torch.float16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    calls = []

    monkeypatch.setattr(
        triton_kv,
        "quantize_and_scatter_per_token_head",
        lambda *args, **kwargs: calls.append(("store", args[0].shape[0])),
    )
    monkeypatch.setattr(
        kv_backend,
        "paged_prefill_quantized_triton",
        lambda query, *args, **kwargs: (
            calls.append(("paged", query.shape[0])),
            torch.full_like(query, 1),
        )[1],
    )
    monkeypatch.setattr(
        kv_backend,
        "varlen_prefill_triton",
        lambda query, key, value, *args, **kwargs: (
            calls.append(("fresh", query.shape[0], key.shape[0], value.shape[0])),
            torch.full_like(query, 2),
        )[1],
    )

    out = QuantizedKVBackend(KVQuantMode.INT8_PER_TOKEN_HEAD).prefill(q, k, v, storage, metadata, 0.125)

    assert calls == [("store", 5), ("paged", 2), ("fresh", 3, 3, 3)]
    assert torch.equal(out[:2], torch.ones_like(out[:2]))
    assert torch.equal(out[2:], torch.full_like(out[2:], 2))


def test_quantized_mixed_prefill_routes_decode_rows_to_decode_kernel(monkeypatch):
    """带 context_lens 的组是混批里的 decode 行，必须走 decode kernel 而不是 paged prefill。"""
    storage = _int8_storage(torch.float16, heads=2, head_dim=64)
    groups = (
        PrefillGroup(
            0,
            2,
            torch.tensor([0, 1, 2], dtype=torch.int32),
            torch.tensor([0, 4, 9], dtype=torch.int32),
            1,
            5,
            torch.tensor([[0], [1]], dtype=torch.int32),
            context_lens=torch.tensor([4, 5], dtype=torch.int32),
        ),
        PrefillGroup(
            2,
            5,
            torch.tensor([0, 3], dtype=torch.int32),
            torch.tensor([0, 6], dtype=torch.int32),
            3,
            6,
            torch.tensor([[2]], dtype=torch.int32),
        ),
    )
    metadata = SimpleNamespace(
        slot_mapping=torch.arange(5, dtype=torch.int32),
        prefill_groups=groups,
    )
    q = torch.randn(5, 2, 64, dtype=torch.float16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    calls = []

    monkeypatch.setattr(
        triton_kv,
        "quantize_and_scatter_per_token_head",
        lambda *args, **kwargs: calls.append(("store", args[0].shape[0])),
    )
    monkeypatch.setattr(
        kv_backend,
        "paged_decode_quantized",
        lambda query, *args, **kwargs: (
            calls.append(("decode", query.shape[0])),
            torch.full_like(query, 1),
        )[1],
    )
    monkeypatch.setattr(
        kv_backend,
        "paged_prefill_quantized_triton",
        lambda query, *args, **kwargs: (
            calls.append(("paged", query.shape[0])),
            torch.full_like(query, 2),
        )[1],
    )

    out = QuantizedKVBackend(KVQuantMode.INT8_PER_TOKEN_HEAD).prefill(q, k, v, storage, metadata, 0.125)

    assert calls == [("store", 5), ("decode", 2), ("paged", 3)]
    assert torch.equal(out[:2], torch.ones_like(out[:2]))
    assert torch.equal(out[2:], torch.full_like(out[2:], 2))


def test_quantized_mixed_prefill_rejects_incomplete_groups(monkeypatch):
    storage = _int8_storage(torch.float16, heads=2, head_dim=64)
    metadata = SimpleNamespace(
        prefill_groups=(
            PrefillGroup(
                0,
                1,
                torch.tensor([0, 1], dtype=torch.int32),
                torch.tensor([0, 1], dtype=torch.int32),
                1,
                1,
                None,
            ),
        )
    )
    monkeypatch.setattr(
        triton_kv,
        "quantize_and_scatter_per_token_head",
        lambda *args, **kwargs: pytest.fail("metadata 非法时不应先写 cache"),
    )
    q = torch.randn(2, 2, 64, dtype=torch.float16)

    with pytest.raises(ValueError, match="只覆盖 1/2"):
        QuantizedKVBackend(KVQuantMode.INT8_PER_TOKEN_HEAD).prefill(q, q, q, storage, metadata, 0.125)


def test_quantized_fresh_prefill_uses_triton_varlen_by_default(monkeypatch):
    """默认 attention_backend='triton' 的新鲜 prefill 行为不变。"""
    storage = _int8_storage(torch.float16, heads=2, head_dim=64)
    metadata = _fresh_prefill_metadata()
    expected = torch.randn(2, 2, 64)
    calls = []

    monkeypatch.setattr(triton_kv, "quantize_and_scatter_per_token_head", lambda *a, **k: None)
    monkeypatch.setattr(
        kv_backend,
        "varlen_prefill_triton",
        lambda *a, **k: (calls.append("triton"), expected)[1],
    )

    q = torch.randn(2, 2, 64, dtype=torch.float16)
    out = QuantizedKVBackend(KVQuantMode.INT8_PER_TOKEN_HEAD, "triton").prefill(q, q, q, storage, metadata, 0.125)
    assert calls == ["triton"]
    assert out is expected


def test_quantized_fresh_prefill_dispatches_to_cuda_varlen(monkeypatch):
    """attention_backend='cuda' 时新鲜 prefill 走 CUDA varlen，不再无条件用 Triton。

    不变式约束的是「新鲜 prefill 读本轮原精度 K/V」这一**数值**性质，不是由哪个
    后端执行；派发错了会让 `attention_backend="cuda"` 的量化 KV 路径仍然依赖
    Triton，这正是本用例要挡住的回退。
    """
    import operators.kv_cache.cuda as kv_cuda
    import operators.mini_flash_attention.cuda as mfa_cuda

    storage = _int8_storage(torch.float16, heads=2, head_dim=64)
    metadata = _fresh_prefill_metadata()
    expected = torch.randn(2, 2, 64)
    seen = {}

    # cuda backend 的 _store 是函数内 import，必须打模块属性而不是 kv_backend 的符号。
    monkeypatch.setattr(kv_cuda, "store_int8", lambda *a, **k: None)

    def _fake_cuda_varlen(q, k, v, cu_q, cu_k, max_q, max_k, **kwargs):
        seen.update(
            max_q=max_q,
            max_k=max_k,
            block_table=kwargs.get("block_table"),
            causal=kwargs.get("causal"),
        )
        return expected

    monkeypatch.setattr(mfa_cuda, "flash_attn_varlen_func_cuda", _fake_cuda_varlen)
    monkeypatch.setattr(
        kv_backend,
        "varlen_prefill_triton",
        lambda *a, **k: pytest.fail("cuda backend 的新鲜 prefill 不应走 Triton"),
    )

    q = torch.randn(2, 2, 64, dtype=torch.float16)
    out = QuantizedKVBackend(KVQuantMode.INT8_PER_TOKEN_HEAD, "cuda").prefill(q, q, q, storage, metadata, 0.125)
    assert out is expected
    assert seen["causal"] is True
    # 新鲜 prefill 不经 block table 寻址，K/V 就是本轮张量。
    assert seen["block_table"] is None
    assert seen["max_q"] == 2 and seen["max_k"] == 2
