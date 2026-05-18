"""KV backend 抽象的调用顺序与 Attention 接线测试。"""

from types import SimpleNamespace

import pytest
import torch

import myvllm.engine.kv_backend as kv_backend
from myvllm.engine.kv_backend import (
    CudaInt8KVBackend,
    Fp16KVBackend,
    KVCacheStorage,
    TorchReferenceKVBackend,
    build_kv_backend,
    get_kv_backend,
    set_kv_backend,
)
from myvllm.layers.attention import Attention
from operators.kv_cache.pytorch import (
    paged_attention_int8_reference,
    paged_prefill_attention_int8_reference,
    scatter_int8_reference,
)
from myvllm.utils.context import reset_context, set_context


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
def test_fp16_backend_preserves_store_then_kernel_order(
    monkeypatch, method, paged, kernel_name
):
    calls = []
    expected = torch.randn(2, 4, 64)

    monkeypatch.setattr(
        kv_backend,
        "store_kvcache",
        lambda *args: calls.append("store"),
    )

    def fake_kernel(*args, **kwargs):
        calls.append(kernel_name)
        return expected

    monkeypatch.setattr(kv_backend, kernel_name, fake_kernel)
    backend = Fp16KVBackend("triton")
    q = torch.randn(2, 4, 64)
    k = torch.randn(2, 2, 64)
    v = torch.randn_like(k)

    actual = getattr(backend, method)(
        q, k, v, _storage(), _metadata(prefill=method == "prefill", paged=paged), 0.125
    )

    assert actual is expected
    assert calls == ["store", kernel_name]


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
        assert backend.call[5].is_prefill
        assert backend.call[6] == attention.scale
    finally:
        reset_context()
        set_kv_backend(previous)


def test_fp16_backend_rejects_unknown_attention_backend():
    with pytest.raises(ValueError, match="attention_backend"):
        Fp16KVBackend("unknown")


def _int8_storage(dtype, *, device="cpu", blocks=2, heads=2, head_dim=64):
    """dtype 只决定该用例的 K/V 输入精度；缩放页恒为 FP32。"""
    return KVCacheStorage(
        k_cache=torch.zeros(
            blocks, 256, heads, head_dim, dtype=torch.int8, device=device
        ),
        v_cache=torch.zeros(
            blocks, 256, heads, head_dim, dtype=torch.int8, device=device
        ),
        k_scale_cache=torch.ones(
            blocks, 256, heads, dtype=torch.float32, device=device
        ),
        v_scale_cache=torch.ones(
            blocks, 256, heads, dtype=torch.float32, device=device
        ),
    )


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
    expected = varlen_attention_ref(
        q, k, v, metadata.cu_seqlens_q, metadata.cu_seqlens_k, scale=0.125
    )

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

    out = TorchReferenceKVBackend().decode(
        q, current_k, current_v, storage, metadata, 0.125
    )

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
    actual = CudaInt8KVBackend().decode(q, k, v, cuda_storage, metadata, 0.125)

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

    actual = CudaInt8KVBackend().prefill(q, k, v, storage, metadata, 0.125)
    expected = varlen_attention_ref(
        q, k, v, metadata.cu_seqlens_q, metadata.cu_seqlens_k, scale=0.125
    )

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

    expected = TorchReferenceKVBackend().prefill(
        q, k, v, reference_storage, metadata, 0.125
    )
    actual = CudaInt8KVBackend().prefill(q, k, v, cuda_storage, metadata, 0.125)

    # CUDA 路径走融合 int8 prefill（tile 内反量化 + fp16 dot），与 fp32 reference
    # 在容差内一致，而非逐位相等；store 侧仍逐位对齐 reference。
    tolerance = 1e-2 if dtype == torch.float16 else 5e-2
    assert (actual.float() - expected.float()).abs().max().item() < tolerance
    assert torch.isfinite(actual).all()
    assert torch.equal(cuda_storage.k_cache, reference_storage.k_cache)
    assert torch.equal(cuda_storage.v_scale_cache, reference_storage.v_scale_cache)


def test_build_kv_backend_selects_configured_implementation():
    assert isinstance(build_kv_backend("fp16", "triton"), Fp16KVBackend)
    assert isinstance(build_kv_backend("int8", "triton"), CudaInt8KVBackend)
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

    monkeypatch.setattr(kv_backend, "paged_decode_int8", fake_decode, raising=False)

    actual = CudaInt8KVBackend().decode(q, k, v, storage, metadata, 0.125)

    assert actual is sentinel
    assert len(calls) == 1
    assert calls[0][0][0] is q
    assert calls[0][0][1] is storage.k_cache
    assert calls[0][0][3] is storage.k_scale_cache
    assert calls[0][1]["scale"] == 0.125
    assert calls[0][1]["max_context_len"] == 8192
