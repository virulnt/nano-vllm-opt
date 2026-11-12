"""普通 decode、MTP target 验证和 draft 递推的 CUDA graph。"""

from __future__ import annotations

from pathlib import Path

import torch

from myvllm.context import Context, GDNVerifyMetadata, reset_context, set_context, use_context
from myvllm.engine.metadata_buffers import DecodeMetadataBuffers, DecodeMetadataView

HYBRID_DENSE_BUCKET_LIMIT = 32



def _batch_bucket_sizes(max_bs: int, *, dense: bool) -> list[int]:
    buckets = {bs for bs in (1, 2, 4, 8) if bs <= max_bs} | set(range(16, max_bs + 1, 16)) | {max_bs}
    if dense:
        buckets.update(range(1, min(max_bs, HYBRID_DENSE_BUCKET_LIMIT) + 1))
    return sorted(buckets)


class CUDAGraphManager:
    """管理模型 CUDA graph 的 capture、replay 与 metadata 生命周期。"""

    def __init__(
        self,
        config,
        model,
        block_size: int,
        buffers: DecodeMetadataBuffers | None = None,
    ) -> None:
        self.config = config
        self.model = model
        self.block_size = block_size
        self.buffers = buffers

        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.graph_bs: list[int] = []
        self.graph_pool = None
        # 持有 capture 输出，避免共享 graph pool 复用其 storage。
        self.outputs: dict[int, torch.Tensor] = {}
        # 强引用 capture 使用的 persistent metadata views。
        self.captured_refs: dict[int, dict[str, torch.Tensor]] = {}
        self.signature: tuple[str, ...] | None = None
        self._hybrid = False
        self.attention_runtime = None
        self.attention_plans: dict[int, object] = {}
        # (config.model 原值, resolve 结果)：签名每步 decode 都要比对，resolve 要查文件系统。
        self._resolved_model: tuple[str, str] | None = None

    def bind_buffers(self, buffers: DecodeMetadataBuffers) -> None:
        """绑定 persistent metadata buffers。"""
        if self.graphs:
            raise RuntimeError("已捕获的 CUDA graph 引用旧 metadata 缓冲，换缓冲前必须先 destroy")
        self.buffers = buffers

    def current_signature(self) -> tuple[str, ...]:
        """返回影响 graph kernel 拓扑的配置签名。"""
        config = self.config
        # 只按路径字符串缓存：运行中改 config.model 仍会失配；不跟踪同一路径的 symlink 被改指向，
        # 权重在加载时已定，改指向本就不影响已加载模型。
        model = str(config.model)
        if self._resolved_model is None or self._resolved_model[0] != model:
            self._resolved_model = (model, str(Path(model).resolve()))
        return (
            self._resolved_model[1],
            config.kvcache_dtype,
            config.gdn_state_dtype,
            config.quantization,
            config.w8a8_producer_fusion,
            "qwen3-decode-qkv-preprocess-v1",
            "hybrid-exact-bucket-v1",
            "gdn-decode-frontend-v1",
            "gdn-decode-core-v2-packed-ba",
            "decode-metadata-persistent-v1",
        )

    @staticmethod
    def bucket_sizes(max_bs: int, hybrid: bool) -> list[int]:
        """返回需要 capture 的 batch buckets。"""
        return _batch_bucket_sizes(max_bs, dense=hybrid)

    def can_replay(self, batch_size: int) -> bool:
        """判断当前 batch 是否可 replay。"""
        if batch_size > 512 or not self.graphs:
            return False
        if self.signature != self.current_signature():
            raise RuntimeError("CUDA graph 捕获签名已失配；必须销毁并按当前 backend 重新捕获")

        # Hybrid GDN state 不允许 padding 到更大的 bucket。
        if self._hybrid:
            return batch_size in self.graphs
        return any(bs >= batch_size for bs in self.graph_bs)

    def padded_batch_for(self, batch_size: int) -> int:
        """返回 replay 使用的 bucket size。"""
        if self._hybrid:
            return batch_size
        return next(size for size in self.graph_bs if size >= batch_size)

    @torch.inference_mode()
    def capture(self, state_pool) -> None:
        self.destroy()

        if self.buffers is None:
            raise RuntimeError("CUDA graph capture 需要先绑定 DecodeMetadataBuffers")
        if state_pool is not None and state_pool.free_slots != state_pool.capacity:
            raise RuntimeError(
                f"GDN state pool 仍有 "
                f"{state_pool.capacity - state_pool.free_slots} 个 slot 被请求持有，"
                "不能在此时捕获 CUDA graph"
            )

        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (self.config.max_model_len + self.block_size - 1) // self.block_size

        buffers = self.buffers
        if buffers.capacity < max_bs or buffers.max_num_blocks != max_num_blocks:
            raise RuntimeError(
                f"DecodeMetadataBuffers 容量 "
                f"{buffers.capacity}×{buffers.max_num_blocks} "
                f"与 capture 需要的 {max_bs}×{max_num_blocks} 不符"
            )
        if buffers.with_state_slots != (state_pool is not None):
            raise RuntimeError("DecodeMetadataBuffers 的 state_slots 标志与模型是否 hybrid 不一致")

        current = torch.cuda.current_device()
        if buffers.device.type != "cuda" or (buffers.device.index or 0) != current:
            raise RuntimeError(f"DecodeMetadataBuffers 在 {buffers.device}，capture 在 cuda:{current}")

        self._hybrid = state_pool is not None
        self.graph_bs = self.bucket_sizes(
            max_bs,
            self._hybrid,
        )

        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            view = buffers.write_capture(bs)
            refs = self._capture_refs(view)
            # runner 在模型含 attention 层时总会建 runtime；没有 attention 层的模型（纯 GDN 测试替身）无需规划。
            if self.attention_runtime is not None:
                self.attention_plans[bs] = self.attention_runtime.prepare(
                    [1] * bs, [1] * bs, [[0] for _ in range(bs)], decode=True, graph_batch=bs,
                )
            self._set_context_from_view(view)

            try:
                self.model(
                    view.input_ids,
                    view.positions,
                )
                with torch.cuda.graph(
                    graph,
                    self.graph_pool,
                ):
                    outputs = self.model(
                        view.input_ids,
                        view.positions,
                    )

                if self.graph_pool is None:
                    self.graph_pool = graph.pool()

                self.graphs[bs] = graph
                self.captured_refs[bs] = refs
                self.outputs[bs] = outputs
                torch.cuda.synchronize()
            finally:
                reset_context()

        self.signature = self.current_signature()

    def _set_context_from_view(
        self,
        view: DecodeMetadataView,
    ) -> None:
        set_context(
            False,
            cu_seqlens_q=view.cu_seqlens_q,
            # capture 时没有请求，按模型上限给出；attention 只读 FlashInfer 规划，不读这个 host 值。
            max_seqlen_k=self.config.max_model_len,
            slot_mapping=view.slot_mapping,
            context_lens=view.context_lens,
            block_tables=view.block_tables,
            query_lengths=(1,) * view.padded_batch,
            state_slots=view.state_slots,
            attention_plan=self.attention_plans.get(view.padded_batch),
        )

    def _capture_refs(
        self,
        view: DecodeMetadataView,
    ) -> dict[str, torch.Tensor]:
        """校验并强引用 capture 使用的 metadata views。"""
        fields = {
            "input_ids": view.input_ids,
            "positions": view.positions,
            "slot_mapping": view.slot_mapping,
            "context_lens": view.context_lens,
            "block_tables": view.block_tables,
            "cu_seqlens_q": view.cu_seqlens_q,
        }
        if view.state_slots is not None:
            fields["state_slots"] = view.state_slots

        device_tensors = self.buffers.device_tensors()
        refs = {}

        for name, tensor in fields.items():
            base = device_tensors[name]
            if tensor.data_ptr() != base.data_ptr() or tensor.dtype != base.dtype or tensor.device != base.device:
                raise RuntimeError(f"capture 视图字段 {name} 不是 DecodeMetadataBuffers 的前缀视图")
            refs[name] = tensor

        return refs

    def replay(
        self,
        view: DecodeMetadataView,
    ) -> torch.Tensor:
        """回放对应 bucket 的 decode graph。"""
        if self.buffers is None or view.owner != id(self.buffers):
            raise RuntimeError("decode metadata 视图不属于本 manager 持有的 DecodeMetadataBuffers")

        if view.generation != self.buffers.generation:
            raise RuntimeError(
                f"decode metadata 视图已过期：generation {view.generation} != 最新 {self.buffers.generation}"
            )

        if self.signature != self.current_signature():
            raise RuntimeError("CUDA graph 捕获签名已失配；必须销毁并按当前 backend 重新捕获")

        graph_bs = view.padded_batch
        if graph_bs not in self.graphs or graph_bs not in self.captured_refs:
            raise RuntimeError(f"没有为 padded_batch={graph_bs} 捕获的 CUDA graph")

        if self._hybrid and (view.state_slots is None or view.batch != view.padded_batch):
            raise RuntimeError("CUDA graph GDN decode 需要与 batch 一一对应的 state_slots，且只回放 exact bucket")

        # Prefix/swap DMA 的 event 必须由调用方提前排到 compute stream。
        self.graphs[graph_bs].replay()
        return self.outputs[graph_bs][: view.batch]

    def destroy(self) -> None:
        """等待 replay 完成并释放 graph 相关资源。"""
        if self.graphs:
            torch.cuda.synchronize()

        self.graphs.clear()
        self.graph_bs.clear()
        self.graph_pool = None
        self.outputs.clear()
        self.captured_refs.clear()
        self.attention_plans.clear()
        self.signature = None
        self._hybrid = False


def _pinned(values, dtype: torch.dtype) -> torch.Tensor:
    return torch.tensor(values, dtype=dtype, pin_memory=True)


class SpecVerifyGraphs:
    """按 (batch, 实际验证宽度) 捕获 MTP target 前向，GDN 逐位置写状态。

    混有 prefill 时走 eager。Target Head 留在图外，与 eager 共用 BF16 CuTe argmax。
    每个 bucket 持有一份 FlashInfer paged prefill 规划直到 graph 销毁；capture 前用占位 metadata，
    replay 前用真实长度和页表在图外重新 plan。metadata 都是持久缓冲的前缀视图。
    """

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
        self.out_slots = torch.zeros(rows, dtype=torch.int64, **kwargs)
        steps = torch.arange(self.max_bs + 1, **kwargs)
        self.verify_cu = {t: steps * t for t in range(1, self.tokens + 1)}
        self.cu_seqlens_q = {t: cu.to(torch.int32) for t, cu in self.verify_cu.items()}
        self.graphs: dict[tuple[int, int], torch.cuda.CUDAGraph] = {}
        self.outputs: dict[tuple[int, int], torch.Tensor] = {}
        self.attention_plans: dict[tuple[int, int], object] = {}
        self.graph_pool = None

    def bucket_sizes(self) -> list[int]:
        return _batch_bucket_sizes(self.max_bs, dense=True)

    def context(self, batch: int, tokens: int) -> Context:
        """前 ``batch`` 条序列的验证 Context，全部字段是持久缓冲的视图。"""
        rows = batch * tokens
        return Context(
            is_prefill=True,
            cu_seqlens_q=self.cu_seqlens_q[tokens][: batch + 1],
            cu_seqlens_k=self.cu_seqlens_k[: batch + 1],
            max_seqlen_q=tokens,
            # paged prefill kernel 只读 device 前缀和；host 上限按模型最大长度给出，与捕获时一致。
            max_seqlen_k=self.config.max_model_len,
            slot_mapping=self.slot_mapping[:rows],
            block_tables=self.block_tables[:batch],
            query_lengths=(tokens,) * batch,
            state_slots=self.state_slots[:batch],
            attention_plan=self.attention_plans.get((batch, tokens)),
            gdn_verify=GDNVerifyMetadata(
                num_rows=rows,
                state_slots=self.state_slots[:batch],
                out_slots=self.out_slots[:rows].view(batch, tokens),
                verify_cu=self.verify_cu[tokens][: batch + 1],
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

    def _plan(self, batch: int, tokens: int, key_lengths: list[int]) -> None:
        """在 capture 外规划本 bucket；页表直接读持久 device 缓冲的前 ``batch`` 行，不经 host。"""
        prepare = (self.attention_runtime.prepare_verify_rows if self.config.mtp_causal_row_attention
                   else self.attention_runtime.prepare)
        self.attention_plans[batch, tokens] = prepare(
            (tokens,) * batch, key_lengths, self.block_tables[:batch],
            graph_batch=batch, plan_key=("spec_verify", tokens),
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
        self.state_slots.copy_(slots[:, 0])
        self.block_tables.zero_()
        for tokens in reversed(range(1, self.tokens + 1)):
            self.out_slots[:self.max_bs * tokens].view(self.max_bs, tokens).copy_(slots[:, :tokens])
            self.cu_seqlens_k.copy_(self.cu_seqlens_q[tokens])
            self._capture_width(tokens)

    def _capture_width(self, tokens: int) -> None:
        for batch in reversed(self.bucket_sizes()):
            # 短宽度只捕获 2 的幂次桶；其它组大小可拆开，无须复制全部 dense buckets。
            if tokens != self.tokens and batch & (batch - 1):
                continue
            rows = batch * tokens
            graph = torch.cuda.CUDAGraph()
            # 占位 metadata：每行只看自己的 T 个 token，全部落在物理页 0。
            self._plan(batch, tokens, [tokens] * batch)
            self._apply(self.context(batch, tokens))
            try:
                self.model(self.input_ids[:rows], self.positions[:rows])
                with torch.cuda.graph(graph, self.graph_pool):
                    hidden = self.model(self.input_ids[:rows], self.positions[:rows])
                if self.graph_pool is None:
                    self.graph_pool = graph.pool()
                self.graphs[batch, tokens] = graph
                self.outputs[batch, tokens] = hidden
                torch.cuda.synchronize()
            finally:
                reset_context()

    def can_replay(self, seqs) -> bool:
        if not seqs:
            return False
        tokens = seqs[0].num_scheduled_tokens
        return (len(seqs), tokens) in self.graphs and all(
            not seq.is_prefill and seq.num_scheduled_tokens == tokens and len(seq.block_table) <= self.max_blocks
            for seq in seqs
        )

    def replay_groups(self, seqs):
        """纯 decode 批按宽度分组，再切成已捕获桶；下标保留原请求顺序。"""
        by_width = {}
        for i, seq in enumerate(seqs):
            t = seq.num_scheduled_tokens
            if seq.is_prefill or len(seq.block_table) > self.max_blocks or (1, t) not in self.graphs:
                return []
            by_width.setdefault(t, []).append(i)
        groups = []
        for t, indices in by_width.items():
            offset = 0
            for size in sorted((b for b, width in self.graphs if width == t), reverse=True):
                while len(indices) - offset >= size:
                    groups.append(indices[offset:offset + size])
                    offset += size
        return groups

    def replay(self, seqs, state_pool) -> tuple[torch.Tensor, Context]:
        """写入本批 metadata 并回放，返回 ``(hidden [B*T, H], 本批验证 Context)``。

        返回的 Context 视图在下一次 ``replay`` 之前有效，供 MTP 首遍复用同一份 attention metadata。
        """
        batch, tokens = len(seqs), seqs[0].num_scheduled_tokens
        input_ids, positions, slot_mapping, cu_k, state_slots, out_slots = [], [], [], [0], [], []
        # 每次 replay 独占 pinned 源，异步 H2D 完成前不复用。零填充不经 Python 整数列表。
        host_tables = torch.empty(
            (batch, self.max_blocks), dtype=torch.int32, device="cpu", pin_memory=self.block_tables.is_cuda
        )
        table_rows = host_tables.numpy()
        key_lengths = []
        for index, seq in enumerate(seqs):
            start = seq.num_cached_tokens
            input_ids.extend(seq.token_ids[start : start + tokens])
            positions.extend(range(start, start + tokens))
            slot_mapping.extend(
                seq.block_table[position // self.block_size] * self.block_size + position % self.block_size
                for position in range(start, start + tokens)
            )
            cu_k.append(cu_k[-1] + start + tokens)
            key_lengths.append(start + tokens)
            count = len(seq.block_table)
            table_rows[index, :count] = seq.block_table
            table_rows[index, count:] = 0
            state_slots.append(state_pool.slot_for(seq.seq_id))
            out_slots.append(state_pool.verify_slots(seq.seq_id)[:tokens])
        rows = batch * tokens
        self.input_ids[:rows].copy_(_pinned(input_ids, torch.int64), non_blocking=True)
        self.positions[:rows].copy_(_pinned(positions, torch.int64), non_blocking=True)
        self.slot_mapping[:rows].copy_(_pinned(slot_mapping, torch.int32), non_blocking=True)
        self.cu_seqlens_k[: batch + 1].copy_(_pinned(cu_k, torch.int32), non_blocking=True)
        self.block_tables[:batch].copy_(host_tables, non_blocking=True)
        self.state_slots[:batch].copy_(_pinned(state_slots, torch.int64), non_blocking=True)
        self.out_slots[:rows].view(batch, tokens).copy_(_pinned(out_slots, torch.int64), non_blocking=True)
        # 页表 H2D 与规划里的 device 索引展开排在同一 stream，后者读到的是本批页表。
        self._plan(batch, tokens, key_lengths)
        self.graphs[batch, tokens].replay()
        return self.outputs[batch, tokens], self.context(batch, tokens)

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
