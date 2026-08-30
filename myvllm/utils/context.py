from dataclasses import dataclass

import torch


@dataclass(slots=True)
class PrefillGroup:
    """一段连续 query rows 的 prefill 分组。"""

    query_start: int
    query_end: int
    cu_seqlens_q: torch.Tensor
    cu_seqlens_k: torch.Tensor
    max_seqlen_q: int
    max_seqlen_k: int
    block_tables: torch.Tensor | None
    context_lens: torch.Tensor | None = None


@dataclass(slots=True)
class Context:
    """当前 model step 共享的运行时元数据。"""

    is_prefill: bool = False
    cu_seqlens_q: torch.Tensor | None = None
    cu_seqlens_k: torch.Tensor | None = None
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0
    slot_mapping: torch.Tensor | None = None
    context_lens: torch.Tensor | None = None
    block_tables: torch.Tensor | None = None

    # Speculative logits rows。
    logits_indices: torch.Tensor | None = None

    # Mixed prefill 按连续 run 分组。
    prefill_groups: tuple[PrefillGroup, ...] | None = None

    # Hybrid GDN state mapping。
    query_lengths: tuple[int, ...] | None = None
    state_slots: torch.Tensor | None = None


_CONTEXT = Context()


def get_context() -> Context:
    return _CONTEXT


def set_context(
    is_prefill,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    max_seqlen_q=0,
    max_seqlen_k=0,
    slot_mapping=None,
    context_lens=None,
    block_tables=None,
    logits_indices=None,
    prefill_groups=None,
    query_lengths=None,
    state_slots=None,
):
    global _CONTEXT
    _CONTEXT = Context(
        is_prefill=is_prefill,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        slot_mapping=slot_mapping,
        context_lens=context_lens,
        block_tables=block_tables,
        logits_indices=logits_indices,
        prefill_groups=prefill_groups,
        query_lengths=query_lengths,
        state_slots=state_slots,
    )


def reset_context():
    global _CONTEXT
    _CONTEXT = Context()
