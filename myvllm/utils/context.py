from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class GDNExportMetadata:
    """本步 prefill 前向中途写入 GDN 检查点池的导出点（``hybrid_state_materialization="in_kernel"``）。

    全部由 runner 按 host 已知的序列切分编好，层内不再做 host 侧计算。
    """

    # (NT,) int32：本批全局 64-token 块号 → 检查点槽位，-1 不导出；供 recurrence kernel 旁路写出。
    export_slot: torch.Tensor
    # (M,) int64：各导出点的检查点槽位，与 conv_rows 的分组同序。
    slots: torch.Tensor
    # (M * kernel,) int64：各导出点之前 ``kernel`` 个 token 在 packed 输入中的行号，时间升序；
    # 即该点的 conv state（卷积 history 的最后 kernel 列）。
    conv_rows: torch.Tensor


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

    # 投机验证与部分采样时只取这些行的 logits。
    logits_indices: torch.Tensor | None = None

    # 混合 prefill 按连续 run 分组的 attention metadata。
    prefill_groups: tuple[PrefillGroup, ...] | None = None

    # GDN 状态映射与前向中途导出点。
    query_lengths: tuple[int, ...] | None = None
    state_slots: torch.Tensor | None = None
    gdn_exports: GDNExportMetadata | None = None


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
    gdn_exports=None,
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
        gdn_exports=gdn_exports,
    )


def reset_context():
    global _CONTEXT
    _CONTEXT = Context()
