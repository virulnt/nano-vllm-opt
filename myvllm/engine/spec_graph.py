"""MTP 验证步的 CUDA graph：纯验证批（每条序列 1+k 行）的目标模型前向。

与 decode graph（``cudagraph.py``）分开管理：验证批是 q_len = 1+k 的 cached prefill，attention 走
paged prefill kernel，GDN 走逐位置 kernel，metadata 形状与 decode 不同。只捕获「批内全部是
验证行且每行恰好 1+k 个位置」的情形；含 prefill 行或某些行 draft 不足 k 个的步照旧 eager。

GDN 状态槽不能按 padding 行写入别的序列的槽，所以与 hybrid decode graph 一样只回放 exact bucket。
logits 不进 graph：整词表输出按 bucket 常驻会随 bucket 数线性占显存，而 lm_head 只是一次 GEMM。
"""

from __future__ import annotations

import torch

from myvllm.engine.cudagraph import HYBRID_DENSE_BUCKET_LIMIT
from myvllm.utils.context import Context, GDNVerifyMetadata, reset_context, set_context


def _pinned(values, dtype: torch.dtype) -> torch.Tensor:
    return torch.tensor(values, dtype=dtype, pin_memory=True)


class SpecVerifyGraphs:
    """按 batch 大小捕获并回放验证步目标前向；metadata 全部是持久缓冲的前缀视图。"""

    def __init__(self, config, model, block_size: int, device: torch.device) -> None:
        self.config = config
        self.model = model
        self.block_size = block_size
        self.tokens = 1 + config.num_speculative_tokens
        self.max_bs = min(config.max_num_seqs, 512)
        self.max_blocks = (config.max_model_len + block_size - 1) // block_size
        rows = self.max_bs * self.tokens
        kwargs = {"device": device}
        self.input_ids = torch.zeros(rows, dtype=torch.int64, **kwargs)
        self.positions = torch.zeros(rows, dtype=torch.int64, **kwargs)
        self.slot_mapping = torch.zeros(rows, dtype=torch.int32, **kwargs)
        self.cu_seqlens_k = torch.zeros(self.max_bs + 1, dtype=torch.int32, **kwargs)
        self.block_tables = torch.zeros(self.max_bs, self.max_blocks, dtype=torch.int32, **kwargs)
        self.state_slots = torch.zeros(self.max_bs, dtype=torch.int64, **kwargs)
        self.out_slots = torch.zeros(self.max_bs, self.tokens, dtype=torch.int64, **kwargs)
        # 每行 T 个位置固定：query 前缀和与验证行区间在任何 batch 下都是 arange * T 的前缀。
        steps = torch.arange(self.max_bs + 1, **kwargs) * self.tokens
        self.cu_seqlens_q = steps.to(torch.int32)
        self.verify_cu = steps.to(torch.int64)
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.outputs: dict[int, torch.Tensor] = {}
        self.graph_pool = None

    def bucket_sizes(self) -> list[int]:
        sparse = {bs for bs in (1, 2, 4, 8) if bs <= self.max_bs} | set(range(16, self.max_bs + 1, 16)) | {self.max_bs}
        dense = range(1, min(self.max_bs, HYBRID_DENSE_BUCKET_LIMIT) + 1)
        return sorted(set(dense) | sparse)

    def context(self, batch: int) -> Context:
        """前 ``batch`` 条序列的验证 Context，全部字段是持久缓冲的视图。"""
        rows = batch * self.tokens
        return Context(
            is_prefill=True,
            cu_seqlens_q=self.cu_seqlens_q[: batch + 1],
            cu_seqlens_k=self.cu_seqlens_k[: batch + 1],
            max_seqlen_q=self.tokens,
            # paged prefill kernel 只读 device 前缀和；host 上限按模型最大长度给出，与捕获时一致。
            max_seqlen_k=self.config.max_model_len,
            slot_mapping=self.slot_mapping[:rows],
            block_tables=self.block_tables[:batch],
            query_lengths=(self.tokens,) * batch,
            state_slots=self.state_slots[:batch],
            gdn_verify=GDNVerifyMetadata(
                num_rows=rows,
                state_slots=self.state_slots[:batch],
                out_slots=self.out_slots[:batch],
                verify_cu=self.verify_cu[: batch + 1],
                rest=None,
            ),
        )

    def _apply(self, context: Context) -> None:
        set_context(
            context.is_prefill,
            context.cu_seqlens_q,
            context.cu_seqlens_k,
            context.max_seqlen_q,
            context.max_seqlen_k,
            context.slot_mapping,
            None,
            context.block_tables,
            query_lengths=context.query_lengths,
            state_slots=context.state_slots,
            gdn_verify=context.gdn_verify,
        )

    @torch.inference_mode()
    def capture(self, state_pool) -> None:
        """在 worker 初始化、没有任何请求持有状态槽时捕获；捕获写入的槽与 block 0 内容随后会被覆盖。"""
        if state_pool is None:
            raise RuntimeError("MTP 验证 graph 只用于 Qwen3.5 hybrid 模型")
        if state_pool.free_slots != state_pool.capacity:
            raise RuntimeError("GDN state pool 仍有 slot 被持有，不能捕获 MTP 验证 graph")
        if state_pool.capacity < self.max_bs * self.tokens:
            raise RuntimeError(f"GDN state pool 容量 {state_pool.capacity} 不足以覆盖 {self.max_bs}×{self.tokens} 个验证槽")
        self.destroy()
        # 捕获用的槽互不相交：每条序列占连续 T 个槽，第 0 个作为初始槽。
        slots = torch.arange(self.max_bs * self.tokens, device=self.state_slots.device).view(self.max_bs, self.tokens)
        self.out_slots.copy_(slots)
        self.state_slots.copy_(slots[:, 0])
        self.block_tables.zero_()
        self.cu_seqlens_k.copy_(self.cu_seqlens_q)
        for batch in reversed(self.bucket_sizes()):
            rows = batch * self.tokens
            graph = torch.cuda.CUDAGraph()
            self._apply(self.context(batch))
            try:
                self.model(self.input_ids[:rows], self.positions[:rows])
                with torch.cuda.graph(graph, self.graph_pool):
                    hidden = self.model(self.input_ids[:rows], self.positions[:rows])
                if self.graph_pool is None:
                    self.graph_pool = graph.pool()
                self.graphs[batch] = graph
                self.outputs[batch] = hidden
                torch.cuda.synchronize()
            finally:
                reset_context()

    def can_replay(self, seqs) -> bool:
        return (
            len(seqs) in self.graphs
            and all(not seq.is_prefill and seq.num_scheduled_tokens == self.tokens for seq in seqs)
            and all(len(seq.block_table) <= self.max_blocks for seq in seqs)
        )

    def replay(self, seqs, state_pool) -> tuple[torch.Tensor, Context]:
        """写入本批 metadata 并回放，返回 ``(hidden [B*T, H], 本批验证 Context)``。

        返回的 Context 视图在下一次 ``replay`` 之前有效，供 MTP 首遍复用同一份 attention metadata。
        """
        batch, tokens = len(seqs), self.tokens
        input_ids, positions, slot_mapping, cu_k, block_rows, state_slots, out_slots = [], [], [], [0], [], [], []
        for seq in seqs:
            start = seq.num_cached_tokens
            input_ids.extend(seq.token_ids[start : start + tokens])
            positions.extend(range(start, start + tokens))
            slot_mapping.extend(
                seq.block_table[position // self.block_size] * self.block_size + position % self.block_size
                for position in range(start, start + tokens)
            )
            cu_k.append(cu_k[-1] + start + tokens)
            block_rows.append(seq.block_table + [0] * (self.max_blocks - len(seq.block_table)))
            state_slots.append(state_pool.slot_for(seq.seq_id))
            out_slots.append(state_pool.verify_slots(seq.seq_id)[:tokens])
        rows = batch * tokens
        self.input_ids[:rows].copy_(_pinned(input_ids, torch.int64), non_blocking=True)
        self.positions[:rows].copy_(_pinned(positions, torch.int64), non_blocking=True)
        self.slot_mapping[:rows].copy_(_pinned(slot_mapping, torch.int32), non_blocking=True)
        self.cu_seqlens_k[: batch + 1].copy_(_pinned(cu_k, torch.int32), non_blocking=True)
        self.block_tables[:batch].copy_(_pinned(block_rows, torch.int32), non_blocking=True)
        self.state_slots[:batch].copy_(_pinned(state_slots, torch.int64), non_blocking=True)
        self.out_slots[:batch].copy_(_pinned(out_slots, torch.int64), non_blocking=True)
        self.graphs[batch].replay()
        return self.outputs[batch], self.context(batch)

    def destroy(self) -> None:
        if self.graphs:
            torch.cuda.synchronize()
        self.graphs.clear()
        self.outputs.clear()
        self.graph_pool = None
