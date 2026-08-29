"""分页量化 KV 上的 attention oracle：先用 KV oracle gather + 反量化，再走同一份 attention 公式。
只作 correctness 判据，不进生产路径。"""

import torch

from operators.attention.pytorch.baseline import decode_attention_ref, varlen_attention_ref
from operators.kv.pytorch.baseline import gather_paged_int8_reference


def paged_attention_int8_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    """分页 INT8 decode oracle；逐序列只物化其有效上下文。"""
    if q.shape[0] != context_lens.numel():
        raise ValueError("q batch 必须等于 context_lens 长度")
    keys, values, cu = gather_paged_int8_reference(
        k_cache,
        v_cache,
        k_scales,
        v_scales,
        block_tables,
        context_lens,
        q.dtype,
    )
    rows = []
    for sequence in range(q.shape[0]):
        start = int(cu[sequence].item())
        end = int(cu[sequence + 1].item())
        rows.append(
            decode_attention_ref(
                q[sequence : sequence + 1].unsqueeze(1),
                keys[start:end].unsqueeze(0),
                values[start:end].unsqueeze(0),
                scale=scale,
            ).squeeze(1)
        )
    return torch.cat(rows) if rows else torch.empty_like(q)


def paged_prefill_attention_int8_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    block_tables: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    """prefix/chunked prefill oracle；只物化当前 batch 的完整上下文。"""
    context_lens = cu_seqlens_k[1:] - cu_seqlens_k[:-1]
    keys, values, gathered_cu = gather_paged_int8_reference(
        k_cache,
        v_cache,
        k_scales,
        v_scales,
        block_tables,
        context_lens,
        q.dtype,
    )
    return varlen_attention_ref(
        q,
        keys,
        values,
        cu_seqlens_q,
        gathered_cu,
        scale=scale,
    )
