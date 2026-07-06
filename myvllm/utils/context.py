from dataclasses import dataclass

import torch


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
    # 组合投机路径的临时 ``(query_rows,)`` FP32 分数目标；正式 block score
    # 仍由 KVCacheStorage.score_sum 持有，reset_context 会在 step 末解除引用。
    kv_score_delta: torch.Tensor | None = None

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
    kv_score_delta=None,
):
    """用 runner 准备好的批次元数据替换当前上下文。"""
    global _CONTEXT
    _CONTEXT = Context(
        is_prefill,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        slot_mapping,
        context_lens,
        block_tables,
        logits_indices,
        kv_score_delta,
    )

def reset_context():
    """清空批次元数据，阻止跨 step 复用陈旧 device 张量。"""
    global _CONTEXT
    _CONTEXT = Context()
