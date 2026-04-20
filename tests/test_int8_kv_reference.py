"""INT8 KV 量化数学与分页 PyTorch oracle 测试。"""

import pytest
import torch

from myvllm.kernels.int8_kv_reference import (
    dequantize_asymmetric_uint8,
    gather_paged_int8_reference,
    paged_attention_int8_reference,
    paged_prefill_attention_int8_reference,
    quantize_asymmetric_uint8,
    scatter_int8_reference,
)
from myvllm.kernels.triton_attn import reference_decode_attention
from myvllm.kernels.triton_prefill import reference_prefill_attention


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_quantize_asymmetric_uint8_shape_dtype_and_error(dtype, head_dim):
    torch.manual_seed(head_dim)
    x = torch.randn(5, 3, head_dim, dtype=dtype)

    payload, qparams = quantize_asymmetric_uint8(x)
    restored = dequantize_asymmetric_uint8(payload, qparams)

    assert payload.shape == x.shape
    assert payload.dtype == torch.uint8
    assert qparams.shape == x.shape[:-1] + (2,)
    assert qparams.dtype == dtype
    assert restored.shape == x.shape
    assert restored.dtype == dtype
    assert torch.isfinite(qparams).all()
    assert torch.isfinite(restored).all()
    # qparams 的低精度舍入会引入少量附加误差，使用一个量化步长作为稳健上界。
    error = (restored.float() - x.float()).abs().amax(dim=-1)
    assert torch.all(error <= qparams[..., 0].float() * 1.05 + 1e-6)


def test_quantize_asymmetric_uint8_known_payload_and_half_up_rounding():
    x = torch.tensor([[-1.0, -0.5, 0.5, 254.0]], dtype=torch.float16)

    payload, qparams = quantize_asymmetric_uint8(x)

    assert payload.tolist() == [[0, 1, 2, 255]]
    assert qparams.tolist() == [[1.0, 1.0]]


@pytest.mark.parametrize("value", [0.0, 3.5, -7.0])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_quantize_asymmetric_uint8_constant_vector_uses_exact_fallback(value, dtype):
    x = torch.full((2, 3, 64), value, dtype=dtype)

    payload, qparams = quantize_asymmetric_uint8(x)

    assert torch.count_nonzero(payload) == 0
    assert torch.equal(qparams[..., 0], torch.ones_like(qparams[..., 0]))
    assert torch.equal(qparams[..., 1], torch.full_like(qparams[..., 1], -value))
    assert torch.equal(dequantize_asymmetric_uint8(payload, qparams), x)


def test_quantize_asymmetric_uint8_stored_scale_underflow_uses_fallback():
    x = torch.tensor(
        [[0.0, torch.finfo(torch.float16).smallest_normal / 1024]],
        dtype=torch.float16,
    )

    payload, qparams = quantize_asymmetric_uint8(x)

    assert payload.tolist() == [[0, 0]]
    assert qparams.tolist() == [[1.0, 0.0]]


def test_quantize_asymmetric_uint8_stored_zero_overflow_uses_fallback():
    x = torch.tensor([[32768.0, 32800.0]], dtype=torch.float16)

    payload, qparams = quantize_asymmetric_uint8(x)

    assert payload.tolist() == [[0, 0]]
    assert qparams.tolist() == [[1.0, -32768.0]]
    assert torch.isfinite(qparams).all()


def test_quantize_asymmetric_uint8_bfloat16_opposite_extrema_are_finite():
    limit = torch.finfo(torch.bfloat16).max
    x = torch.tensor([[-limit, limit]], dtype=torch.bfloat16)

    payload, qparams = quantize_asymmetric_uint8(x)

    assert payload.tolist() == [[0, 255]]
    assert torch.isfinite(qparams).all()


def test_quantize_asymmetric_uint8_supports_noncontiguous_input():
    base = torch.arange(32, dtype=torch.float16).reshape(2, 16)
    x = base[:, ::2]
    assert not x.is_contiguous()

    payload, qparams = quantize_asymmetric_uint8(x)

    assert torch.isfinite(dequantize_asymmetric_uint8(payload, qparams)).all()


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_quantize_asymmetric_uint8_rejects_nonfinite_input(bad):
    x = torch.tensor([[0.0, bad]], dtype=torch.float16)

    with pytest.raises(ValueError, match="NaN/Inf"):
        quantize_asymmetric_uint8(x)


def test_dequantize_asymmetric_uint8_rejects_mismatched_qparams_shape():
    payload = torch.zeros(2, 3, 64, dtype=torch.uint8)
    qparams = torch.ones(2, 3, 1, dtype=torch.float16)

    with pytest.raises(ValueError, match="qparams"):
        dequantize_asymmetric_uint8(payload, qparams)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_scatter_int8_reference_matches_quantization_and_slot_addresses(dtype):
    torch.manual_seed(3)
    key = torch.randn(5, 2, 64, dtype=dtype)
    value = torch.randn_like(key)
    slot_mapping = torch.tensor([0, 257, -1, 511, 768], dtype=torch.int32)
    k_cache = torch.full((4, 256, 2, 64), 13, dtype=torch.uint8)
    v_cache = torch.full_like(k_cache, 17)
    k_qparams = torch.full((4, 256, 2, 2), -2, dtype=dtype)
    v_qparams = torch.full_like(k_qparams, 3)
    expected_k, expected_kq = quantize_asymmetric_uint8(key)
    expected_v, expected_vq = quantize_asymmetric_uint8(value)

    scatter_int8_reference(
        key,
        value,
        slot_mapping,
        k_cache,
        v_cache,
        k_qparams,
        v_qparams,
    )

    for token, slot in enumerate(slot_mapping.tolist()):
        if slot == -1:
            continue
        block, offset = divmod(slot, 256)
        assert torch.equal(k_cache[block, offset], expected_k[token])
        assert torch.equal(v_cache[block, offset], expected_v[token])
        assert torch.equal(k_qparams[block, offset], expected_kq[token])
        assert torch.equal(v_qparams[block, offset], expected_vq[token])
    # padding token 不得写入任意 cache slot。
    assert torch.count_nonzero(k_cache == 13) > 0
    assert torch.count_nonzero(v_cache == 17) > 0


def test_scatter_int8_reference_validates_all_slots_before_writing():
    key = torch.randn(2, 1, 4, dtype=torch.float16)
    value = torch.randn_like(key)
    k_cache = torch.full((1, 2, 1, 4), 13, dtype=torch.uint8)
    v_cache = torch.full_like(k_cache, 17)
    k_qparams = torch.full((1, 2, 1, 2), -2, dtype=torch.float16)
    v_qparams = torch.full_like(k_qparams, 3)
    before = tuple(
        tensor.clone() for tensor in (k_cache, v_cache, k_qparams, v_qparams)
    )

    with pytest.raises(IndexError, match="physical slot"):
        scatter_int8_reference(
            key,
            value,
            torch.tensor([0, 2], dtype=torch.int32),
            k_cache,
            v_cache,
            k_qparams,
            v_qparams,
        )

    for actual, expected in zip((k_cache, v_cache, k_qparams, v_qparams), before):
        assert torch.equal(actual, expected)


def _build_paged_reference_case(dtype, lengths, num_kv_heads=2, head_dim=64):
    block_size = 256
    physical_order = [7, 2, 11, 5, 1, 9, 3, 13, 0, 12, 4, 10, 6, 8]
    block_rows = []
    cursor = 0
    for length in lengths:
        count = (length + block_size - 1) // block_size
        block_rows.append(physical_order[cursor : cursor + count])
        cursor += count
    max_blocks = max(len(row) for row in block_rows)
    block_tables = torch.tensor(
        [row + [-1] * (max_blocks - len(row)) for row in block_rows],
        dtype=torch.int32,
    )
    k_cache = torch.zeros(14, block_size, num_kv_heads, head_dim, dtype=torch.uint8)
    v_cache = torch.zeros_like(k_cache)
    k_qparams = torch.zeros(14, block_size, num_kv_heads, 2, dtype=dtype)
    v_qparams = torch.zeros_like(k_qparams)
    original = []
    for seq, (length, blocks) in enumerate(zip(lengths, block_rows)):
        torch.manual_seed(100 + seq)
        key = torch.randn(length, num_kv_heads, head_dim, dtype=dtype)
        value = torch.randn_like(key)
        slots = []
        for position in range(length):
            logical_block, offset = divmod(position, block_size)
            slots.append(blocks[logical_block] * block_size + offset)
        scatter_int8_reference(
            key,
            value,
            torch.tensor(slots, dtype=torch.int32),
            k_cache,
            v_cache,
            k_qparams,
            v_qparams,
        )
        original.append((key, value))
    return (
        k_cache,
        v_cache,
        k_qparams,
        v_qparams,
        block_tables,
        original,
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_paged_attention_int8_reference_covers_boundaries_gqa_and_sparse_blocks(dtype):
    lengths = [1, 255, 256, 257, 513]
    kc, vc, ks, vs, block_tables, _ = _build_paged_reference_case(dtype, lengths)
    context_lens = torch.tensor(lengths, dtype=torch.int32)
    torch.manual_seed(9)
    q = torch.randn(len(lengths), 4, 64, dtype=dtype)

    out = paged_attention_int8_reference(q, kc, vc, ks, vs, block_tables, context_lens)
    packed_k, packed_v, cu_k = gather_paged_int8_reference(
        kc, vc, ks, vs, block_tables, context_lens
    )
    rows = []
    for seq, length in enumerate(lengths):
        start, end = cu_k[seq].item(), cu_k[seq + 1].item()
        rows.append(
            reference_decode_attention(
                q[seq : seq + 1].unsqueeze(1),
                packed_k[start:end].unsqueeze(0),
                packed_v[start:end].unsqueeze(0),
            ).squeeze(1)
        )
    expected = torch.cat(rows)

    assert torch.equal(out, expected)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_paged_prefill_int8_reference_materializes_only_batch_context(dtype):
    # 两条序列分别覆盖 chunked prefill 与 fresh prefill；全局 cache 还留有无关 block。
    full_lengths = [259, 5]
    new_lengths = [3, 5]
    kc, vc, ks, vs, block_tables, _ = _build_paged_reference_case(dtype, full_lengths)
    cu_q = torch.tensor([0, 3, 8], dtype=torch.int32)
    cu_k = torch.tensor([0, 259, 264], dtype=torch.int32)
    q = torch.randn(sum(new_lengths), 4, 64, dtype=dtype)

    out = paged_prefill_attention_int8_reference(
        q, kc, vc, ks, vs, block_tables, cu_q, cu_k
    )
    packed_k, packed_v, gathered_cu = gather_paged_int8_reference(
        kc,
        vc,
        ks,
        vs,
        block_tables,
        torch.tensor(full_lengths, dtype=torch.int32),
    )
    expected = reference_prefill_attention(q, packed_k, packed_v, cu_q, gathered_cu)

    assert torch.equal(gathered_cu, cu_k)
    assert packed_k.shape[0] == sum(full_lengths)
    assert packed_v.shape[0] == sum(full_lengths)
    assert torch.equal(out, expected)


def test_gather_paged_int8_reference_rejects_invalid_block_table():
    kc, vc, ks, vs, block_tables, _ = _build_paged_reference_case(torch.float16, [1])
    block_tables[0, 0] = kc.shape[0]

    with pytest.raises(IndexError, match="physical block"):
        gather_paged_int8_reference(
            kc,
            vc,
            ks,
            vs,
            block_tables,
            torch.tensor([1], dtype=torch.int32),
        )


def test_gather_paged_int8_reference_rejects_short_block_table():
    kc, vc, ks, vs, _, _ = _build_paged_reference_case(torch.float16, [257])

    with pytest.raises(IndexError, match="不足"):
        gather_paged_int8_reference(
            kc,
            vc,
            ks,
            vs,
            torch.tensor([[7]], dtype=torch.int32),
            torch.tensor([257], dtype=torch.int32),
        )
