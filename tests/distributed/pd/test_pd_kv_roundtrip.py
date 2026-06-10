import torch
from myvllm.engine.pd_engine import blocks_needed, extract_kv, scatter_kv


def _gather_tokens(cache, blocks):
    # [2, L, nb*bs, H, D]
    return torch.cat([cache[:, :, b] for b in blocks], dim=2)


def test_blocks_needed():
    assert blocks_needed(6, 4) == 2
    assert blocks_needed(8, 4) == 2
    assert blocks_needed(9, 4) == 3


def test_kv_roundtrip_tail_block():
    torch.manual_seed(0)
    L, bs, H, D, N = 2, 4, 2, 3, 8
    src = torch.randn(2, L, N, bs, H, D)
    dst = torch.zeros(2, L, N, bs, H, D)
    seq_len = 6                      # 6 % 4 != 0 -> 尾块部分有效
    nb = blocks_needed(seq_len, bs)  # 2
    src_blocks = [1, 3]
    dst_blocks = [5, 2]
    payload = extract_kv(src, src_blocks)
    assert payload.shape == (2, L, nb, bs, H, D)
    scatter_kv(dst, dst_blocks, payload)
    # 只比 seq_len 范围内，尾块垃圾忽略
    s = _gather_tokens(src, src_blocks)[:, :, :seq_len]
    d = _gather_tokens(dst, dst_blocks)[:, :, :seq_len]
    assert torch.equal(s, d)
