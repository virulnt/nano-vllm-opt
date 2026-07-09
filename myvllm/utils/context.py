from dataclasses import dataclass

import torch


@dataclass(slots=True)
class PrefillGroup:
    """同一 model forward 内连续且共享 KV 读取语义的一段 query 行。

    ``query_start:query_end`` 覆盖展平 token 维；fresh 组的 ``block_tables`` 为
    ``None``，cache-backed 组携带仅属于本组序列的分页表。组内 cumulative lengths
    从 0 重新起算，可直接传给 varlen/paged prefill kernel。

    ``context_lens`` 非 ``None`` 表示本组每条序列本步只有 1 个 query token，即混批里的
    decode 行；此时组的形状同时满足 decode kernel 的入参约定（每序列一行 query），
    backend 可以直接改走 decode 路径。它是**性能提示而非语义**：``cu_seqlens_q/k`` 始终
    完整描述本组，忽略该字段走通用 paged prefill 仍然得到相同结果。
    """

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
    """一次 model step 共享的 attention、分页寻址与 logits 归约元数据。

    张量由 ``ModelRunner.prepare_*`` 在调用模型前设置，所有层只读；step 结束后
    必须 reset，避免下一个批次继承旧的 block table 或 slot mapping。
    """

    is_prefill: bool = False
    cu_seqlens_q: torch.Tensor | None = None
    cu_seqlens_k: torch.Tensor | None = None
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0
    slot_mapping: torch.Tensor | None = None
    context_lens: torch.Tensor | None = None
    block_tables: torch.Tensor | None = None
    # 投机验证：需要保留 logits 的行下标（进入 F.linear 的 query 行）。
    # None 时走默认 LMHead 归约（prefill 仅每序列末位）。
    logits_indices: torch.Tensor | None = None
    # mixed batch 同时含 fresh 与 cache-backed 序列时按连续 run 分组。None 表示
    # 全批共享现有 block_tables 语义，不增加普通 prefill/decode 的派发开销。
    prefill_groups: tuple[PrefillGroup, ...] | None = None
    # Hybrid GDN 使用同一 packed token 顺序；query_lengths 给出 host 侧分段，
    # state_slots 把每条序列映射到 persistent conv/recurrent state pool。
    query_lengths: tuple[int, ...] | None = None
    state_slots: torch.Tensor | None = None


_CONTEXT = Context()


def get_context():
    """返回当前 model step 的只读上下文视图。"""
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
    """用 runner 准备好的批次元数据替换当前上下文。"""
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
    """清空批次元数据，阻止跨 step 复用陈旧 device 张量。"""
    global _CONTEXT
    _CONTEXT = Context()
