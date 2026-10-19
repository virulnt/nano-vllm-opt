"""MTP 的目标验证图与 Draft 单步递推图。

验证图每条序列固定 1+k 行，attention 走 FlashInfer paged prefill，GDN 逐位置写状态。
混有 prefill 或 draft 不足 k 时目标前向走 eager；logits 留在图外，避免每个 bucket 常驻整词表输出。

每个 bucket 一份 graph 模式的 FlashInfer 规划（固定地址的 qo / kv 索引缓冲，见 ``FlashInferRuntime``）：
捕获前按占位 metadata 规划一次，每次 replay 前在 capture 外按本批真实长度与页表重新 ``plan()``。
规划对象由本类持有到 graph 销毁。
"""

from __future__ import annotations

import torch

from myvllm.engine.cudagraph import HYBRID_DENSE_BUCKET_LIMIT
from myvllm.utils.context import Context, GDNVerifyMetadata, reset_context, set_context, use_context


def _pinned(values, dtype: torch.dtype) -> torch.Tensor:
    return torch.tensor(values, dtype=dtype, pin_memory=True)


class SpecVerifyGraphs:
    """按 batch 大小捕获并回放验证步目标前向；metadata 全部是持久缓冲的前缀视图。"""

    def __init__(self, config, model, block_size: int, device: torch.device, attention_runtime) -> None:
        if attention_runtime is None:
            raise RuntimeError("MTP 验证 graph 需要 runner 持有的 FlashInfer attention runtime")
        self.config = config
        self.model = model
        self.attention_runtime = attention_runtime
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
        self.attention_plans: dict[int, object] = {}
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
            attention_plan=self.attention_plans.get(batch),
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
            attention_plan=context.attention_plan,
        )

    def _plan(self, batch: int, key_lengths: list[int]) -> None:
        """在 capture 外规划本 bucket；页表直接读持久 device 缓冲的前 ``batch`` 行，不经 host。"""
        self.attention_plans[batch] = self.attention_runtime.prepare(
            (self.tokens,) * batch, key_lengths, self.block_tables[:batch],
            graph_batch=batch, plan_key="spec_verify",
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
            # 占位 metadata：每行只看自己的 T 个 token，全部落在物理页 0。
            self._plan(batch, [self.tokens] * batch)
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
        key_lengths = []
        for seq in seqs:
            start = seq.num_cached_tokens
            input_ids.extend(seq.token_ids[start : start + tokens])
            positions.extend(range(start, start + tokens))
            slot_mapping.extend(
                seq.block_table[position // self.block_size] * self.block_size + position % self.block_size
                for position in range(start, start + tokens)
            )
            cu_k.append(cu_k[-1] + start + tokens)
            key_lengths.append(start + tokens)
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
        # 页表 H2D 与规划里的 device 索引展开排在同一 stream，后者读到的是本批页表。
        self._plan(batch, key_lengths)
        self.graphs[batch].replay()
        return self.outputs[batch], self.context(batch)

    def destroy(self) -> None:
        if self.graphs:
            torch.cuda.synchronize()
        self.graphs.clear()
        self.outputs.clear()
        self.attention_plans.clear()
        self.graph_pool = None


class MTPDraftGraphs:
    """每个精确 batch 捕获单步 Draft；FlashInfer 规划随递推位置更新。"""

    def __init__(self, config, device: torch.device, attention_runtime, bucket_sizes: list[int]) -> None:
        self.attention_runtime = attention_runtime
        self.block_size = config.kvcache_block_size
        self.bucket_sizes = [b for b in bucket_sizes if b <= config.num_kvcache_blocks * self.block_size]
        batch = max(self.bucket_sizes)
        self.hidden = torch.zeros(batch, config.hf_config.hidden_size, dtype=config.hf_config.dtype, device=device)
        self.tokens = torch.zeros(batch, dtype=torch.int64, device=device)
        self.positions = torch.zeros_like(self.tokens)
        self.slot_mapping = torch.arange(batch, dtype=torch.int32, device=device)
        self.positions.copy_(self.slot_mapping % self.block_size)
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.outputs: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.attention_plans: dict[int, object] = {}

    def _plan(self, batch: int, positions: list[int], block_tables: list[list[int]]):
        return self.attention_runtime.prepare(
            (1,) * batch, [p + 1 for p in positions], block_tables,
            decode=True, graph_batch=batch, plan_key="mtp_draft",
        )

    @torch.inference_mode()
    def capture(self, step) -> None:
        pool = None
        for batch in reversed(self.bucket_sizes):
            # 启动时尚无请求持有页；占位行写不同 token slot，不依赖重复写的顺序。
            positions = [i % self.block_size for i in range(batch)]
            tables = [[i // self.block_size] for i in range(batch)]
            plan = self._plan(batch, positions, tables)
            context = Context(slot_mapping=self.slot_mapping[:batch], attention_plan=plan)
            args = self.hidden[:batch], self.tokens[:batch], self.positions[:batch]
            graph = torch.cuda.CUDAGraph()
            with use_context(context):
                step(*args)
                with torch.cuda.graph(graph, pool):
                    output = step(*args)
            if pool is None:
                pool = graph.pool()
            self.graphs[batch] = graph
            self.outputs[batch] = output
            self.attention_plans[batch] = plan
            torch.cuda.synchronize()

    def replay(self, hidden, tokens, positions: list[int], block_tables: list[list[int]], slot_mapping: list[int]):
        batch = len(positions)
        self.hidden[:batch].copy_(hidden)
        self.tokens[:batch].copy_(tokens)
        self.positions[:batch].copy_(_pinned(positions, torch.int64), non_blocking=True)
        self.slot_mapping[:batch].copy_(_pinned(slot_mapping, torch.int32), non_blocking=True)
        self._plan(batch, positions, block_tables)
        self.graphs[batch].replay()
        hidden_out, tokens_out = self.outputs[batch]
        # 同一 bucket 下次回放会覆写输出；已累计的 draft token 仍需保留到统一回传。
        return hidden_out, tokens_out.clone()

    def destroy(self) -> None:
        if self.graphs:
            torch.cuda.synchronize()
        self.graphs.clear()
        self.outputs.clear()
        self.attention_plans.clear()
