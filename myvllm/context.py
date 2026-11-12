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
class GenericGDNExports:
    # 递归切段由 Python 驱动，只有卷积检查点的 gather/scatter 需要 device 索引。
    export_slot: tuple[int, ...]
    slots: torch.Tensor
    conv_rows: torch.Tensor


@dataclass(frozen=True, slots=True)
class GenericBatchMetadata:
    """当前批（或 attention 分组）的 host 视图，避免 eager 层从 CUDA 回读元数据。"""

    cu_q: tuple[int, ...]
    key_lengths: tuple[int, ...]
    state_slots: tuple[int, ...] | None = None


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
    attention_plan: object | None = None
    generic_batch: GenericBatchMetadata | None = None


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
    # FlashInfer plan 在 host prepare 阶段生成，所有层共享；graph manager 强引用捕获计划。
    attention_plan: object | None = None

    # 投机验证与部分采样时只取这些行的 logits。
    logits_indices: torch.Tensor | None = None

    # 混合 prefill 按连续 run 分组的 attention metadata。
    prefill_groups: tuple[PrefillGroup, ...] | None = None

    # GDN 状态映射与前向中途导出点。
    query_lengths: tuple[int, ...] | None = None
    state_slots: torch.Tensor | None = None
    gdn_exports: GDNExportMetadata | GenericGDNExports | None = None
    gdn_verify: GDNVerifyMetadata | None = None
    generic_batch: GenericBatchMetadata | None = None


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
    gdn_verify=None,
    attention_plan=None,
    generic_batch=None,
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
        gdn_verify=gdn_verify,
        attention_plan=attention_plan,
        generic_batch=generic_batch,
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
