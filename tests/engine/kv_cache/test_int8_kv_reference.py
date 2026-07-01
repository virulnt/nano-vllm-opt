"""INT8 KV 量化数学与分页 PyTorch oracle 测试（scale-only 对称契约）。"""

import pytest
import torch

from operators.mini_flash_attention.pytorch import decode_attention_ref
from operators.mini_flash_attention.pytorch import varlen_attention_ref
from operators.kv_cache.pytorch import (
    dequantize_symmetric_int8,
    gather_paged_int8_reference,
    paged_attention_int8_reference,
    paged_prefill_attention_int8_reference,
    quantize_symmetric_int8,
    scatter_int8_reference,
)
from operators.kv_cache.triton.store_int8 import KV_SCALE_MIN


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_quantize_symmetric_int8_shape_dtype_and_error(dtype, head_dim):
    torch.manual_seed(head_dim)
    x = torch.randn(5, 3, head_dim, dtype=dtype)

    payload, scales = quantize_symmetric_int8(x)
    restored = dequantize_symmetric_int8(payload, scales, dtype)

    assert payload.shape == x.shape
    assert payload.dtype == torch.int8
    assert scales.shape == x.shape[:-1]
    assert scales.dtype == torch.float32
    assert restored.shape == x.shape
    assert restored.dtype == dtype
    assert torch.isfinite(scales).all()
    assert torch.isfinite(restored).all()
    # round-half-up 的量化误差 <= scale/2，再叠加回写模型 dtype 的舍入；
    # 取一个完整量化步长作为稳健上界（bf16 的 2^-9 相对误差已含在内）。
    error = (restored.float() - x.float()).abs().amax(dim=-1)
    assert torch.all(error <= scales * 1.05 + 1e-6)


def test_quantize_symmetric_int8_known_payload_and_half_up_rounding():
    """三个样本都落在 .5 边界上，用来钉死 round-half-up 而非 round-half-even。

    absmax=254 ⇒ scale=2.0；5.0/2=2.5、-7.0/2=-3.5、1.0/2=0.5 三处的
    half-even 结果分别是 2、-4、0，与下面的期望值都不同。"""
    x = torch.tensor([[5.0, -7.0, 1.0, 254.0]], dtype=torch.float16)

    payload, scales = quantize_symmetric_int8(x)

    assert payload.tolist() == [[3, -3, 1, 127]]
    assert scales.tolist() == [2.0]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_quantize_symmetric_int8_zero_vector_is_the_only_degenerate_case(dtype):
    """absmax=0 是 scale-only 契约里唯一的退化情形：scale 被下限钳住、payload 全 0。"""
    x = torch.zeros(2, 3, 64, dtype=dtype)

    payload, scales = quantize_symmetric_int8(x)

    assert torch.count_nonzero(payload) == 0
    assert torch.equal(scales, torch.full_like(scales, KV_SCALE_MIN))
    assert torch.equal(dequantize_symmetric_int8(payload, scales, dtype), x)


@pytest.mark.parametrize("value", [3.5, -7.0])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_quantize_symmetric_int8_constant_vector_saturates_one_end(value, dtype):
    """常量向量在对称契约下不再退化：全部落到 ±127 这一个格点上。

    这正是 spec §2.2 说的"用精度换契约统一"——旧非对称契约对常量向量是精确的。"""
    x = torch.full((2, 3, 64), value, dtype=dtype)

    payload, scales = quantize_symmetric_int8(x)
    restored = dequantize_symmetric_int8(payload, scales, dtype)

    assert torch.all(payload == (127 if value > 0 else -127))
    torch.testing.assert_close(restored, x, rtol=1e-2, atol=1e-2)


def test_quantize_symmetric_int8_tiny_absmax_clamps_to_scale_floor():
    """absmax 远小于下限时 scale 被钳到 KV_SCALE_MIN，payload 归零而不是放大舍入。"""
    x = torch.tensor(
        [[0.0, torch.finfo(torch.float16).smallest_normal / 1024]],
        dtype=torch.float16,
    )

    payload, scales = quantize_symmetric_int8(x)

    assert payload.tolist() == [[0, 0]]
    # 逐位比较会栽在 fp32(1e-6) != python float 1e-6 上，这里比的是"钳到了下限"。
    assert scales.tolist() == pytest.approx([KV_SCALE_MIN])


def test_quantize_symmetric_int8_model_dtype_extrema_need_no_fallback():
    """FP16 极值不再触发退化编码：FP32 缩放页装得下 amax/127（spec §2.5）。"""
    x = torch.tensor([[32768.0, 32800.0]], dtype=torch.float16)

    payload, scales = quantize_symmetric_int8(x)

    assert payload.tolist() == [[127, 127]]
    assert torch.isfinite(scales).all()
    assert scales.item() == pytest.approx(32800.0 / 127.0, rel=1e-6)


def test_quantize_symmetric_int8_bfloat16_opposite_extrema_are_finite():
    """BF16 上界 3.39e38 除以 127 仍在 FP32 内——半精度缩放页会溢出，FP32 不会。"""
    limit = torch.finfo(torch.bfloat16).max
    x = torch.tensor([[-limit, limit]], dtype=torch.bfloat16)

    payload, scales = quantize_symmetric_int8(x)

    assert payload.tolist() == [[-127, 127]]
    assert torch.isfinite(scales).all()
    assert scales.item() > torch.finfo(torch.float16).max


def test_quantize_symmetric_int8_supports_noncontiguous_input():
    base = torch.arange(32, dtype=torch.float16).reshape(2, 16)
    x = base[:, ::2]
    assert not x.is_contiguous()

    payload, scales = quantize_symmetric_int8(x)

    assert torch.isfinite(
        dequantize_symmetric_int8(payload, scales, torch.float16)
    ).all()


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_quantize_symmetric_int8_nonfinite_vector_degenerates_to_scale_one_payload_zero(bad):
    """T7：不再由主机侧拒绝非有限输入；该向量整体收敛到 scale=1, payload=0
    （§2.2），与 Triton/原生 CUDA 写核同一定义。"""
    x = torch.tensor([[0.0, bad]], dtype=torch.float16)

    payload, scales = quantize_symmetric_int8(x)

    assert payload.tolist() == [[0, 0]]
    assert scales.tolist() == [1.0]


def test_quantize_symmetric_int8_nonfinite_element_poisons_whole_vector_not_others():
    """非有限元素只污染它所在的 (token, head) 向量，同批次其它向量不受影响。"""
    x = torch.tensor([[0.5, float("nan")], [3.5, -7.0]], dtype=torch.float16)

    payload, scales = quantize_symmetric_int8(x)

    assert payload[0].tolist() == [0, 0]
    assert scales[0].item() == 1.0
    # absmax=7.0 → scale=7/127；3.5/scale=63.5 round-half-up 到 64，-7.0/scale=-127。
    assert payload[1].tolist() == [64, -127]
    assert scales[1].item() == pytest.approx(7.0 / 127.0, rel=1e-6)


def test_dequantize_symmetric_int8_rejects_mismatched_scale_shape_and_dtype():
    payload = torch.zeros(2, 3, 64, dtype=torch.int8)

    with pytest.raises(ValueError, match="scales"):
        dequantize_symmetric_int8(payload, torch.ones(2, 1), torch.float16)
    with pytest.raises(TypeError, match="float32"):
        dequantize_symmetric_int8(
            payload, torch.ones(2, 3, dtype=torch.float16), torch.float16
        )
    with pytest.raises(TypeError, match="int8"):
        dequantize_symmetric_int8(
            payload.view(torch.uint8), torch.ones(2, 3), torch.float16
        )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_scatter_int8_reference_matches_quantization_and_slot_addresses(dtype):
    torch.manual_seed(3)
    key = torch.randn(5, 2, 64, dtype=dtype)
    value = torch.randn_like(key)
    slot_mapping = torch.tensor([0, 257, -1, 511, 768], dtype=torch.int32)
    k_cache = torch.full((4, 256, 2, 64), 13, dtype=torch.int8)
    v_cache = torch.full_like(k_cache, -17)
    k_scales = torch.full((4, 256, 2), -2.0, dtype=torch.float32)
    v_scales = torch.full_like(k_scales, 3.0)
    expected_k, expected_ks = quantize_symmetric_int8(key)
    expected_v, expected_vs = quantize_symmetric_int8(value)

    scatter_int8_reference(
        key,
        value,
        slot_mapping,
        k_cache,
        v_cache,
        k_scales,
        v_scales,
    )

    for token, slot in enumerate(slot_mapping.tolist()):
        if slot == -1:
            continue
        block, offset = divmod(slot, 256)
        assert torch.equal(k_cache[block, offset], expected_k[token])
        assert torch.equal(v_cache[block, offset], expected_v[token])
        assert torch.equal(k_scales[block, offset], expected_ks[token])
        assert torch.equal(v_scales[block, offset], expected_vs[token])
    # padding token 不得写入任意 cache slot。
    assert torch.count_nonzero(k_cache == 13) > 0
    assert torch.count_nonzero(v_cache == -17) > 0


def test_scatter_int8_reference_validates_all_slots_before_writing():
    key = torch.randn(2, 1, 4, dtype=torch.float16)
    value = torch.randn_like(key)
    k_cache = torch.full((1, 2, 1, 4), 13, dtype=torch.int8)
    v_cache = torch.full_like(k_cache, -17)
    k_scales = torch.full((1, 2, 1), -2.0, dtype=torch.float32)
    v_scales = torch.full_like(k_scales, 3.0)
    before = tuple(
        tensor.clone() for tensor in (k_cache, v_cache, k_scales, v_scales)
    )

    with pytest.raises(IndexError, match="physical slot"):
        scatter_int8_reference(
            key,
            value,
            torch.tensor([0, 2], dtype=torch.int32),
            k_cache,
            v_cache,
            k_scales,
            v_scales,
        )

    for actual, expected in zip((k_cache, v_cache, k_scales, v_scales), before):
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
    k_cache = torch.zeros(14, block_size, num_kv_heads, head_dim, dtype=torch.int8)
    v_cache = torch.zeros_like(k_cache)
    k_scales = torch.zeros(14, block_size, num_kv_heads, dtype=torch.float32)
    v_scales = torch.zeros_like(k_scales)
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
            k_scales,
            v_scales,
        )
        original.append((key, value))
    return (
        k_cache,
        v_cache,
        k_scales,
        v_scales,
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
        kc, vc, ks, vs, block_tables, context_lens, dtype
    )
    rows = []
    for seq, length in enumerate(lengths):
        start, end = cu_k[seq].item(), cu_k[seq + 1].item()
        rows.append(
            decode_attention_ref(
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
        dtype,
    )
    expected = varlen_attention_ref(q, packed_k, packed_v, cu_q, gathered_cu)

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
            torch.float16,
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
            torch.float16,
        )
