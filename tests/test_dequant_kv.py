"""乙档 gather+反量化核：与纯 PyTorch 反量化逐元素对拍，并守住块表语义。"""
import pytest
import torch

from myvllm.kernels.dequant_kv import dequantize_paged_kv, dequantized_bytes
from myvllm.kernels.int8_kv_reference import (
    dequantize_asymmetric_uint8,
    quantize_asymmetric_uint8,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="需要 CUDA"
)


def _make_cache(num_blocks, block_size, heads, dim, dtype=torch.float16):
    fp = torch.randn(num_blocks, block_size, heads, dim, dtype=dtype, device="cuda")
    payload, qparams = quantize_asymmetric_uint8(fp)
    return payload, qparams


@pytest.mark.parametrize("heads,dim", [(8, 128), (2, 64), (3, 128)])
def test_matches_reference_dequantization(heads, dim):
    """物化结果必须与 oracle 的 (payload-zero)*scale 逐元素相等。"""
    torch.manual_seed(0)
    k_cache, k_qparams = _make_cache(6, 256, heads, dim)
    v_cache, v_qparams = _make_cache(6, 256, heads, dim)
    block_tables = torch.tensor([[3, 1], [0, 5]], dtype=torch.int32, device="cuda")

    fp_k, fp_v, remapped = dequantize_paged_kv(
        k_cache, v_cache, k_qparams, v_qparams, block_tables
    )
    ids = block_tables.reshape(-1).long()
    expected_k = dequantize_asymmetric_uint8(k_cache[ids], k_qparams[ids])
    expected_v = dequantize_asymmetric_uint8(v_cache[ids], v_qparams[ids])
    torch.testing.assert_close(fp_k, expected_k, rtol=0, atol=0)
    torch.testing.assert_close(fp_v, expected_v, rtol=0, atol=0)
    assert remapped.tolist() == [[0, 1], [2, 3]]
    assert remapped.dtype == torch.int32


def test_remapped_table_feeds_fp16_paged_decode():
    """物化 + 重映射块表后，既有 FP16 分页解码核的输出应与 INT8 oracle 一致。"""
    from myvllm.kernels.int8_kv_reference import paged_attention_int8_reference
    from myvllm.kernels.triton_attn import paged_decode_triton

    torch.manual_seed(1)
    heads, dim, block_size = 8, 128, 256
    k_cache, k_qparams = _make_cache(8, block_size, heads, dim)
    v_cache, v_qparams = _make_cache(8, block_size, heads, dim)
    block_tables = torch.tensor([[5, 2], [1, 7]], dtype=torch.int32, device="cuda")
    lens = torch.tensor([300, 512], dtype=torch.int32, device="cuda")
    q = torch.randn(2, 16, dim, dtype=torch.float16, device="cuda")

    fp_k, fp_v, remapped = dequantize_paged_kv(
        k_cache, v_cache, k_qparams, v_qparams, block_tables
    )
    tier_b = paged_decode_triton(q, fp_k, fp_v, remapped, lens)
    oracle = paged_attention_int8_reference(
        q, k_cache, v_cache, k_qparams, v_qparams, block_tables, lens
    )
    torch.testing.assert_close(tier_b, oracle, rtol=2e-2, atol=2e-2)


def test_padding_entries_do_not_index_out_of_range():
    """-1 padding 归到物理块 0：不越界、不报错，其内容不参与注意力。"""
    torch.manual_seed(2)
    k_cache, k_qparams = _make_cache(3, 256, 4, 64)
    v_cache, v_qparams = _make_cache(3, 256, 4, 64)
    block_tables = torch.tensor([[2, -1]], dtype=torch.int32, device="cuda")
    fp_k, _, _ = dequantize_paged_kv(
        k_cache, v_cache, k_qparams, v_qparams, block_tables
    )
    expected_pad = dequantize_asymmetric_uint8(k_cache[0], k_qparams[0])
    torch.testing.assert_close(fp_k[1], expected_pad, rtol=0, atol=0)


def test_output_shape_is_full_materialization():
    """按块表整表物化：输出块数 = num_seqs × max_blocks，不做去重、不做流式。"""
    k_cache, k_qparams = _make_cache(16, 256, 8, 128)
    v_cache, v_qparams = _make_cache(16, 256, 8, 128)
    block_tables = torch.zeros(4, 3, dtype=torch.int32, device="cuda")
    fp_k, fp_v, remapped = dequantize_paged_kv(
        k_cache, v_cache, k_qparams, v_qparams, block_tables
    )
    assert fp_k.shape == (12, 256, 8, 128)
    assert fp_v.shape == fp_k.shape
    assert remapped.shape == (4, 3)


def test_rejects_signed_int8_and_shape_mismatch():
    k_cache, k_qparams = _make_cache(2, 256, 4, 64)
    v_cache, v_qparams = _make_cache(2, 256, 4, 64)
    bt = torch.zeros(1, 1, dtype=torch.int32, device="cuda")
    with pytest.raises(TypeError):
        dequantize_paged_kv(
            k_cache.view(torch.int8), v_cache, k_qparams, v_qparams, bt
        )
    with pytest.raises(ValueError):
        dequantize_paged_kv(k_cache, v_cache, k_qparams[:, :, :, :1], v_qparams, bt)
    with pytest.raises(ValueError):
        dequantize_paged_kv(
            k_cache, v_cache, k_qparams, v_qparams, bt.to(torch.int64)
        )


def test_bytes_accounting_counts_read_and_write():
    """一次物化 = 读 uint8 payload + qparams，写 FP16 KV。"""
    # 1 块 × 256 token × 8 头 × 128 维，K/V 两路，fp16 qparams
    slots = 2 * 1 * 256 * 8
    expected = slots * (128 + 4) + slots * 128 * 2
    assert dequantized_bytes(1, 256, 8, 128, 2) == expected
