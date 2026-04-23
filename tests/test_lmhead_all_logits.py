import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
import torch
import torch.distributed as dist

from myvllm.utils.context import set_context, reset_context


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")
def test_return_all_logits_keeps_every_row():
    created_pg = not dist.is_initialized()
    if created_pg:
        dist.init_process_group("nccl", "tcp://localhost:2555", world_size=1, rank=0)
    torch.cuda.set_device(0)
    torch.set_default_device("cuda")
    torch.set_default_dtype(torch.float16)
    try:
        from myvllm.layers.embed_head import ParallelLMHead
        head = ParallelLMHead(num_embeddings=32, embedding_dim=8)
        x = torch.randn(5, 8)                       # 5 个 query 行（1 个序列）
        cu_q = torch.tensor([0, 5], dtype=torch.int32)

        set_context(True, cu_seqlens_q=cu_q, logits_indices=torch.arange(5))
        all_logits = head(x)
        reset_context()
        assert all_logits.shape[0] == 5             # 保留全部 5 行

        set_context(True, cu_seqlens_q=cu_q, logits_indices=None)
        last_logits = head(x)
        reset_context()
        assert last_logits.shape[0] == 1            # 仅末位
        assert torch.allclose(last_logits[0], all_logits[-1], atol=1e-2)
    finally:
        torch.set_default_device("cpu")
        torch.set_default_dtype(torch.float32)
        if created_pg:
            dist.destroy_process_group()
