"""乙档 gather+反量化核：与纯 PyTorch 反量化逐元素对拍，并守住块表语义。"""
import pytest
import torch

from operators.kv_cache.cuda import materialize_quantized
from operators.kv_cache.pytorch import (
    dequantize_symmetric_fp8,
    dequantize_symmetric_int8,
    quantize_symmetric_fp8,
    quantize_symmetric_int8,
)
from operators.kv_cache.triton import materialize_paged_quantized_kv
from operators.kv_cache.triton.materialize_quantized import dequantized_bytes

pytestmark = pytest.mark.gpu


def _make_cache(num_blocks, block_size, heads, dim, dtype=torch.float16):
    fp = torch.randn(num_blocks, block_size, heads, dim, dtype=dtype, device="cuda")
    payload, scales = quantize_symmetric_int8(fp)
    return payload, scales


@pytest.mark.parametrize("heads,dim", [(8, 128), (2, 64), (3, 128)])
def test_matches_reference_dequantization(heads, dim):
    """物化结果必须与 oracle 的 payload*scale 逐元素相等。"""
    torch.manual_seed(0)
    k_cache, k_scales = _make_cache(6, 256, heads, dim)
    v_cache, v_scales = _make_cache(6, 256, heads, dim)
    block_tables = torch.tensor([[3, 1], [0, 5]], dtype=torch.int32, device="cuda")

    fp_k, fp_v, remapped = materialize_paged_quantized_kv(
        k_cache, v_cache, k_scales, v_scales, block_tables, torch.float16
    )
    ids = block_tables.reshape(-1).long()
    expected_k = dequantize_symmetric_int8(k_cache[ids], k_scales[ids], torch.float16)
    expected_v = dequantize_symmetric_int8(v_cache[ids], v_scales[ids], torch.float16)
    torch.testing.assert_close(fp_k, expected_k, rtol=0, atol=0)
    torch.testing.assert_close(fp_v, expected_v, rtol=0, atol=0)
    assert remapped.tolist() == [[0, 1], [2, 3]]
    assert remapped.dtype == torch.int32


@pytest.mark.parametrize(
    ("payload_dtype", "quantizer", "dequantizer"),
    [
        (torch.int8, quantize_symmetric_int8, dequantize_symmetric_int8),
        (torch.float8_e4m3fn, quantize_symmetric_fp8, dequantize_symmetric_fp8),
    ],
)
def test_materializes_both_scale_only_payload_formats(
    payload_dtype, quantizer, dequantizer
):
    """乙档的 8-bit read 不能只在 INT8 时生效，FP8 也必须真实物化。"""
    torch.manual_seed(7)
    fp_k = torch.randn(4, 16, 3, 64, dtype=torch.float16, device="cuda")
    fp_v = torch.randn_like(fp_k)
    k_cache, k_scales = quantizer(fp_k)  # (blocks, block, heads, dim)
    v_cache, v_scales = quantizer(fp_v)  # (blocks, block, heads, dim)
    block_tables = torch.tensor([[3, 1]], dtype=torch.int32, device="cuda")

    got_k, got_v, remapped = materialize_paged_quantized_kv(
        k_cache, v_cache, k_scales, v_scales, block_tables, torch.float16
    )
    ids = block_tables.reshape(-1).long()
    expected_k = dequantizer(k_cache[ids], k_scales[ids], torch.float16)
    expected_v = dequantizer(v_cache[ids], v_scales[ids], torch.float16)
    torch.testing.assert_close(got_k, expected_k, rtol=0, atol=0)
    torch.testing.assert_close(got_v, expected_v, rtol=0, atol=0)
    assert k_cache.dtype == payload_dtype
    assert remapped.tolist() == [[0, 1]]


@pytest.mark.parametrize(
    ("quantizer", "dequantizer"),
    [
        (quantize_symmetric_int8, dequantize_symmetric_int8),
        (quantize_symmetric_fp8, dequantize_symmetric_fp8),
    ],
)
def test_cuda_materialize_matches_independent_payload_scale_oracle(quantizer, dequantizer):
    torch.manual_seed(41)
    fp_k = torch.randn(3, 4, 2, 32, dtype=torch.float16, device="cuda")
    fp_v = torch.randn_like(fp_k)
    k_cache, k_scales = quantizer(fp_k)
    v_cache, v_scales = quantizer(fp_v)
    block_tables = torch.tensor([[2, -1], [0, 1]], dtype=torch.int32, device="cuda")

    got_k, got_v, remapped = materialize_quantized(
        k_cache, v_cache, k_scales, v_scales, block_tables, torch.bfloat16
    )
    ids = block_tables.clamp_min(0).reshape(-1).long()
    expected_k = dequantizer(k_cache[ids], k_scales[ids], torch.bfloat16)
    expected_v = dequantizer(v_cache[ids], v_scales[ids], torch.bfloat16)
    torch.testing.assert_close(got_k, expected_k, rtol=0, atol=0)
    torch.testing.assert_close(got_v, expected_v, rtol=0, atol=0)
    assert remapped.tolist() == [[0, 1], [2, 3]]


def test_remapped_table_feeds_fp16_paged_decode():
    """物化 + 重映射块表后，既有 FP16 分页解码核的输出应与 INT8 oracle 一致。"""
    from operators.kv_cache.pytorch import paged_attention_int8_reference
    from operators.mini_flash_attention.triton.decode import paged_decode_triton

    torch.manual_seed(1)
    heads, dim, block_size = 8, 128, 256
    k_cache, k_scales = _make_cache(8, block_size, heads, dim)
    v_cache, v_scales = _make_cache(8, block_size, heads, dim)
    block_tables = torch.tensor([[5, 2], [1, 7]], dtype=torch.int32, device="cuda")
    lens = torch.tensor([300, 512], dtype=torch.int32, device="cuda")
    q = torch.randn(2, 16, dim, dtype=torch.float16, device="cuda")

    fp_k, fp_v, remapped = materialize_paged_quantized_kv(
        k_cache, v_cache, k_scales, v_scales, block_tables, torch.float16
    )
    tier_b = paged_decode_triton(q, fp_k, fp_v, remapped, lens)
    oracle = paged_attention_int8_reference(
        q, k_cache, v_cache, k_scales, v_scales, block_tables, lens
    )
    torch.testing.assert_close(tier_b, oracle, rtol=2e-2, atol=2e-2)


def test_padding_entries_do_not_index_out_of_range():
    """-1 padding 归到物理块 0：不越界、不报错，其内容不参与注意力。"""
    torch.manual_seed(2)
    k_cache, k_scales = _make_cache(3, 256, 4, 64)
    v_cache, v_scales = _make_cache(3, 256, 4, 64)
    block_tables = torch.tensor([[2, -1]], dtype=torch.int32, device="cuda")
    fp_k, _, _ = materialize_paged_quantized_kv(
        k_cache, v_cache, k_scales, v_scales, block_tables, torch.float16
    )
    expected_pad = dequantize_symmetric_int8(k_cache[0], k_scales[0], torch.float16)
    torch.testing.assert_close(fp_k[1], expected_pad, rtol=0, atol=0)


def test_output_shape_is_full_materialization():
    """按块表整表物化：输出块数 = num_seqs × max_blocks，不做去重、不做流式。"""
    k_cache, k_scales = _make_cache(16, 256, 8, 128)
    v_cache, v_scales = _make_cache(16, 256, 8, 128)
    block_tables = torch.zeros(4, 3, dtype=torch.int32, device="cuda")
    fp_k, fp_v, remapped = materialize_paged_quantized_kv(
        k_cache, v_cache, k_scales, v_scales, block_tables, torch.float16
    )
    assert fp_k.shape == (12, 256, 8, 128)
    assert fp_v.shape == fp_k.shape
    assert remapped.shape == (4, 3)


def test_rejects_unsigned_payload_and_shape_mismatch():
    k_cache, k_scales = _make_cache(2, 256, 4, 64)
    v_cache, v_scales = _make_cache(2, 256, 4, 64)
    bt = torch.zeros(1, 1, dtype=torch.int32, device="cuda")
    with pytest.raises(TypeError):
        materialize_paged_quantized_kv(
            k_cache.view(torch.uint8), v_cache, k_scales, v_scales, bt, torch.float16
        )
    with pytest.raises(TypeError):
        materialize_paged_quantized_kv(
            k_cache, v_cache, k_scales.half(), v_scales, bt, torch.float16
        )
    with pytest.raises(ValueError):
        materialize_paged_quantized_kv(
            k_cache, v_cache, k_scales[:, :, :1], v_scales, bt, torch.float16
        )
    with pytest.raises(ValueError):
        materialize_paged_quantized_kv(
            k_cache, v_cache, k_scales, v_scales, bt.to(torch.int64), torch.float16
        )


def test_bytes_accounting_counts_read_and_write():
    """一次物化 = 读 int8 payload + FP32 缩放页，写 FP16 KV。"""
    # 1 块 × 256 token × 8 头 × 128 维，K/V 两路；缩放页固定 4 B，与模型 dtype 无关
    slots = 2 * 1 * 256 * 8
    expected = slots * (128 + 4) + slots * 128 * 2
    assert dequantized_bytes(1, 256, 8, 128, 2) == expected
