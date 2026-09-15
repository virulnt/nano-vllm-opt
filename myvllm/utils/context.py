from __future__ import annotations

from contextlib import contextmanager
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


@dataclass(frozen=True, slots=True)
class GDNVerifyMetadata:
    """MTP 验证步的 GDN 视图：批首 ``num_rows`` 行是各验证序列的 1+k 个位置，其余是 prefill 行。

    验证行走逐位置 kernel（第 t 个位置之后的状态写进 ``out_slots[b, t]``）；批尾 prefill 行在
    ``rest`` 这份按行重新定基的 Context 下走原有 GDN 路径。
    """

    num_rows: int
    # (B,) int64：各验证序列的已提交槽，作为初始状态只读。
    state_slots: torch.Tensor
    # (B, T_max) int64：逐位置写入槽，第 0 列就是已提交槽本身。
    out_slots: torch.Tensor
    # (B+1,) int64：验证行在批首区段内的行区间前缀和。
    verify_cu: torch.Tensor
    rest: Context | None


@dataclass(frozen=True, slots=True)
class FlashPrefillChunk:
    """量化 KV 走 flash-attn 分页 prefill 时的一次调用：一段连续行的紧凑临时页布局。

    8-bit 页要先反量化成模型 dtype 的 256-token 临时页。按行紧凑排布（每行只占自己的页），并按
    固定 token 上限分成若干次调用，临时页峰值才有界、能被运行时规划器预留；按批内最长行补齐的
    旧布局会让短行也占满长行的页数。由 runner 在 host 上按已知的 block 表切好，层内不做 host 计算。
    """

    # 本段在所属 metadata（整批或 PrefillGroup）的 query 行区间，左闭右开。
    query_start: int
    query_end: int
    cu_seqlens_q: torch.Tensor                                  # (rows + 1,) int32，本段内从 0 起
    cu_seqlens_k: torch.Tensor                                  # (rows + 1,) int32
    max_seqlen_q: int
    max_seqlen_k: int
    # (1, num_blocks) int32：各行物理 block 依次排开，每行补齐到整页，补位 -1（物化为页 0，被长度掩掉）。
    block_table: torch.Tensor
    # (rows, max_pages) int32：各行在物化结果里的页号，行尾补位指向页 0（超出 seqlen_k 不读）。
    page_table: torch.Tensor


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
    flash_chunks: tuple[FlashPrefillChunk, ...] | None = None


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
    # 不分组时整批分页 prefill 的 flash-attn 分段（见 FlashPrefillChunk）；None 表示走补齐布局。
    flash_chunks: tuple[FlashPrefillChunk, ...] | None = None

    # GDN 状态映射与前向中途导出点。
    query_lengths: tuple[int, ...] | None = None
    state_slots: torch.Tensor | None = None
    gdn_exports: GDNExportMetadata | None = None
    gdn_verify: GDNVerifyMetadata | None = None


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
    flash_chunks=None,
    query_lengths=None,
    state_slots=None,
    gdn_exports=None,
    gdn_verify=None,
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
        flash_chunks=flash_chunks,
        query_lengths=query_lengths,
        state_slots=state_slots,
        gdn_exports=gdn_exports,
        gdn_verify=gdn_verify,
    )


@contextmanager
def use_context(context: Context):
    """在块内临时把全局 Context 换成 ``context``，退出时恢复；供 GDN 层对批尾 prefill 行复用原路径。"""
    global _CONTEXT
    saved = _CONTEXT
    _CONTEXT = context
    try:
        yield context
    finally:
        _CONTEXT = saved


def reset_context():
    global _CONTEXT
    _CONTEXT = Context()
