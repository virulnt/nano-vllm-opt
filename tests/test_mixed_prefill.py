import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
import torch

from myvllm.kernels.triton_prefill import paged_prefill_triton, reference_prefill_attention


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")
def test_mixed_qlen_paged_prefill():
    torch.manual_seed(0)
    device, dtype = "cuda", torch.float16
    num_q_heads, num_kv_heads, head_dim = 16, 8, 128
    block_size = 256
    # (q_len, k_len): 混排 decode(1,300)、fresh prefill(200,200)、prefix-prefill(50,400)
    specs = [(1, 300), (200, 200), (50, 400)]

    max_blocks = max((kl + block_size - 1) // block_size for _, kl in specs)
    total_blocks = len(specs) * max_blocks + 3
    k_cache = torch.randn(total_blocks, block_size, num_kv_heads, head_dim, dtype=dtype, device=device)
    v_cache = torch.randn_like(k_cache)
    perm = torch.randperm(total_blocks, device=device, dtype=torch.int32)
    block_tables = perm[: len(specs) * max_blocks].reshape(len(specs), max_blocks).contiguous()

    q_list, k_list, v_list, cu_q, cu_k = [], [], [], [0], [0]
    for i, (ql, kl) in enumerate(specs):
        q_list.append(torch.randn(ql, num_q_heads, head_dim, dtype=dtype, device=device))
        ks, vs = [], []
        for b in range((kl + block_size - 1) // block_size):
            phys = int(block_tables[i, b].item())
            n = min(block_size, kl - b * block_size)
            ks.append(k_cache[phys, :n])
            vs.append(v_cache[phys, :n])
        k_list.append(torch.cat(ks, 0))
        v_list.append(torch.cat(vs, 0))
        cu_q.append(cu_q[-1] + ql)
        cu_k.append(cu_k[-1] + kl)

    q = torch.cat(q_list, 0)
    k = torch.cat(k_list, 0)
    v = torch.cat(v_list, 0)
    cu_seqlens_q = torch.tensor(cu_q, dtype=torch.int32, device=device)
    cu_seqlens_k = torch.tensor(cu_k, dtype=torch.int32, device=device)
    max_seqlen_q = max(ql for ql, _ in specs)

    out = paged_prefill_triton(q, k_cache, v_cache, block_tables,
                               cu_seqlens_q, cu_seqlens_k, max_seqlen_q)
    ref = reference_prefill_attention(q, k, v, cu_seqlens_q, cu_seqlens_k)

    diff = (out.float() - ref.float()).abs().max().item()
    assert diff < 1e-2, f"混排 paged prefill 与参考不符：max_diff={diff:.2e}"
