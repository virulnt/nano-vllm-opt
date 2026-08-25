from pathlib import Path

import torch

from myvllm.config import Config
from myvllm.engine.sequence import Sequence
from myvllm.engine.speculative import Eagle3Proposer, rejection_verify
from myvllm.layers.sampler import Sampler
from myvllm.models.eagle3 import load_eagle3_checkpoint
from myvllm.utils.context import PrefillGroup, get_context, reset_context, set_context


def _to_device(values, dtype: torch.dtype) -> torch.Tensor:
    return torch.tensor(values, dtype=dtype, pin_memory=True).cuda(non_blocking=True)


def _prepare_block_tables(block_tables: list[list[int]]) -> torch.Tensor:
    max_len = max(map(len, block_tables))
    return _to_device([table + [-1] * (max_len - len(table)) for table in block_tables], torch.int32)


class ModelRunner:
    """将 batch metadata 转为 device 输入，并执行 forward、sample 与 CUDA graph。

    prepare 阶段把 ``Sequence`` 的主机状态转换为 device metadata；layer 侧只通过
    全局 ``Context`` 读取本轮不可变视图。设备、模型与资源生命周期由 ``GPUWorker`` 持有。
    """

    def __init__(self, config: Config, rank: int, model) -> None:
        self.config = config
        self.model = model
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.eagle3_proposer = None
        if config.speculative and config.speculative_method == "eagle3":
            # `GPUWorker` 已在与目标模型相同的 dtype/device 上下文中加载权重；embed_tokens
            # 是目标模型词嵌入的引用，不是独立权重，且 Config 已拒绝 EAGLE-3 的 tp>1。
            eagle3_model = load_eagle3_checkpoint(
                config.eagle3_model, config.hf_config, model.model.embed_tokens
            ).eval()
            self.eagle3_proposer = Eagle3Proposer(
                eagle3_model, config.num_speculative_tokens, config.eagle3_draft_kv_max_tokens
            )
        self.sampler = Sampler()
        self.last_decode_execution: str | None = None
        self.decode_execution_counts: dict[str, int] = {"eager": 0, "graph": 0}
        # Worker 在 warmup 后绑定资源；warmup 必须能经过空 block table 分支。
        self.kv_cache = None
        self.kv_scale_cache = None
        self.kv_score_sum = None
        self.hybrid_state_pool = None
        self.hybrid_state_checkpoints = None
        self.hybrid_swap_manager = None
        self.hybrid_prefix_offload = None

    def bind_resources(self, resources) -> None:
        """绑定 worker 已分配的 KV/GDN 资源，供后续 prepare/run 路径读取。"""
        self.kv_cache = resources.kv_cache
        self.kv_scale_cache = resources.kv_scale_cache
        self.kv_score_sum = resources.kv_score_sum
        self.hybrid_state_pool = resources.hybrid_state_pool
        self.hybrid_state_checkpoints = resources.hybrid_state_checkpoints
        self.hybrid_prefix_offload = resources.hybrid_prefix_offload
        self.hybrid_swap_manager = resources.hybrid_swap_manager

    def warmup_model(self):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = (
            self.config.max_num_batched_tokens,
            self.config.max_model_len,
        )
        seq_len = min(max_num_batched_tokens, max_model_len)
        num_seqs = min(max_num_batched_tokens // seq_len, self.config.max_num_seqs)
        seqs = [Sequence([0] * seq_len) for _ in range(num_seqs)]
        for seq in seqs:
            seq.num_scheduled_tokens = seq_len
        if self.config.quantization in ("w8a8_int8", "w8a8_fp8"):
            self._startup_health_check(seqs)
        else:
            self.run(seqs, True)
        torch.cuda.empty_cache()

    @torch.inference_mode()
    def _startup_health_check(self, seqs: list[Sequence]) -> None:
        """正式量化 worker ready 前执行一次固定 token 的 eager logits 检查。"""
        try:
            input_ids, positions = self.prepare_prefill(seqs)
            logits = self.run_model(input_ids, positions, True)
            expected = (len(seqs), self.config.hf_config.vocab_size)
            if tuple(logits.shape) != expected:
                raise RuntimeError(f"W8A8 启动检查 logits 形状应为 {expected}，实际 {tuple(logits.shape)}")
            if not torch.isfinite(logits).all().item():
                raise RuntimeError("W8A8 启动检查发现非有限 logits")
            temperatures, _ = self.prepare_sample(seqs)
            self.sampler(logits, temperatures)
        finally:
            reset_context()

    def _hybrid_state_slots(self, seqs: list[Sequence]) -> "torch.Tensor | None":
        """绑定本批的 GDN active slot，并把命中的前缀检查点载入新建的 slot。

        载入必须发生在本次前向之前，且只对本次新建（``slots_for_with_new`` 已清零）
        的 slot 生效：已在跑的请求 slot 里是它自己一路算过来的历史，覆盖它等于把
        序列的状态回拨到别的前缀。
        """
        pool = getattr(self, "hybrid_state_pool", None)
        if pool is None:
            return None
        sequence_ids = [seq.seq_id for seq in seqs]
        # slot 互异是 GDN 原地写回的前提：同一 slot 出现两次时 `index_copy_` 的写入顺序
        # 未定义，两条请求会互相吃掉对方的 state。唯一性在这里按 host 侧请求身份判定，
        # 每层再用 GPU 检测就要付出 `.item()` 同步。
        if len(set(sequence_ids)) != len(sequence_ids):
            raise RuntimeError(f"同一批次出现重复请求 id：{sequence_ids}")
        slots, newly_allocated = pool.slots_for_with_new(sequence_ids)
        for seq, is_new in zip(seqs, newly_allocated, strict=True):
            checkpoint_slot = seq.gdn.load_slot
            if checkpoint_slot == -1:
                continue
            if self.hybrid_state_checkpoints is None:
                raise RuntimeError(f"seq {seq.seq_id} 命中 GDN 检查点，但本 worker 没有检查点池")
            if not is_new:
                raise RuntimeError(f"seq {seq.seq_id} 已持有 GDN state slot，不能再载入前缀检查点")
            self.hybrid_state_checkpoints.load_into(pool, seq.seq_id, checkpoint_slot)
        return slots

    def _save_hybrid_checkpoints(self, seqs: list[Sequence]) -> None:
        """把本步末尾正好落在检查点边界的请求状态写回预留槽位。

        只做设备侧拷贝；这份内容要等 Scheduler 在 postprocess 里发布哈希后才可被
        别的请求命中，中途失败的槽位由 ``HybridStateIndex.abort`` 回收。
        """
        if self.hybrid_state_checkpoints is None:
            return
        for seq in seqs:
            checkpoint_slot = seq.gdn.save_slot
            if checkpoint_slot != -1:
                self.hybrid_state_checkpoints.save_from(self.hybrid_state_pool, seq.seq_id, checkpoint_slot)

    def prepare_prefill(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        cu_seqlens_q_host = [0]
        cu_seqlens_k_host = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []
        block_table_rows = []
        query_lengths = []
        key_lengths = []
        group_keys = []
        has_cached = False
        for seq in seqs:
            start = seq.num_cached_tokens
            seqlen_q = seq.num_scheduled_tokens
            end = start + seqlen_q
            # token 内容与 RoPE 位置按真实序号；KV 可见长度与物理寻址按保留
            # 口径——混合批里被驱逐的 decode 序列块表已紧凑化，真实下标会越界。
            # prefill 序列驱逐恒为 0，两条口径自然重合。
            seqlen_k = end - seq.num_evicted_tokens
            input_ids.extend(seq[start:end])
            positions.extend(range(start, end))
            cu_seqlens_q_host.append(cu_seqlens_q_host[-1] + seqlen_q)
            cu_seqlens_k_host.append(cu_seqlens_k_host[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            query_lengths.append(seqlen_q)
            key_lengths.append(seqlen_k)
            fresh = start == 0
            # 分组键决定 attention 的读取语义：fresh 读原精度 K/V，cache-backed 读分页 cache，
            # 而 cache-backed 且本步只有 1 个 query token 的行就是混批里的 decode 序列——它们
            # 的形状满足 decode kernel 的入参约定，单独成组后可以避开 tiled paged prefill
            # 「一个 CTA 串完整条 KV」的固定开销。投机解码下 decode 行的 q_len 是 1+draft>1，
            # 不落进这一支，仍走 prefill kernel。
            group_keys.append((fresh, not fresh and seqlen_q == 1))
            has_cached |= not fresh
            block_table_rows.append(seq.block_table)
            if not seq.block_table:  # warmup
                continue
            write_start = start - seq.num_evicted_tokens
            write_end = end - seq.num_evicted_tokens
            start_block = write_start // self.block_size
            end_block = (write_end + self.block_size - 1) // self.block_size
            for i in range(start_block, end_block):
                slot_start = seq.block_table[i] * self.block_size
                if i == start_block:
                    slot_start += write_start % self.block_size
                if i != end_block - 1:
                    slot_end = seq.block_table[i] * self.block_size + self.block_size
                else:
                    slot_end = seq.block_table[i] * self.block_size + write_end - i * self.block_size
                slot_mapping.extend(range(slot_start, slot_end))
        block_tables = _prepare_block_tables(block_table_rows) if has_cached else None
        input_ids = _to_device(input_ids, torch.int64)
        positions = _to_device(positions, torch.int64)
        cu_seqlens_q = _to_device(cu_seqlens_q_host, torch.int32)
        cu_seqlens_k = _to_device(cu_seqlens_k_host, torch.int32)
        slot_mapping = _to_device(slot_mapping, torch.int32)

        # 下面按 group_keys 的连续 run 切 attention metadata；语义见其构造处的注释。
        prefill_groups = None
        if block_tables is not None and len(set(group_keys)) > 1:
            # mixed batch 仍保持一次 model forward；这里只把 attention metadata 按
            # 分组键的连续 run 切开。量化 backend 会先全批写 cache，再让 fresh run 读
            # 原精度 K/V、其余 run 读分页 payload/scale。
            groups = []
            run_start = 0
            while run_start < len(seqs):
                run_fresh, run_decode = group_keys[run_start]
                run_end = run_start + 1
                while run_end < len(seqs) and group_keys[run_end] == group_keys[run_start]:
                    run_end += 1
                q_start = cu_seqlens_q_host[run_start]
                q_end = cu_seqlens_q_host[run_end]
                local_cu_q = [
                    value - cu_seqlens_q_host[run_start] for value in cu_seqlens_q_host[run_start : run_end + 1]
                ]
                local_cu_k = [
                    value - cu_seqlens_k_host[run_start] for value in cu_seqlens_k_host[run_start : run_end + 1]
                ]
                groups.append(
                    PrefillGroup(
                        query_start=q_start,
                        query_end=q_end,
                        cu_seqlens_q=_to_device(local_cu_q, torch.int32),
                        cu_seqlens_k=_to_device(local_cu_k, torch.int32),
                        max_seqlen_q=max(query_lengths[run_start:run_end]),
                        max_seqlen_k=max(key_lengths[run_start:run_end]),
                        block_tables=(None if run_fresh else block_tables[run_start:run_end].contiguous()),
                        context_lens=(_to_device(key_lengths[run_start:run_end], torch.int32) if run_decode else None),
                    )
                )
                run_start = run_end
            prefill_groups = tuple(groups)

        state_slots = self._hybrid_state_slots(seqs)
        set_context(
            True,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            slot_mapping,
            None,
            block_tables,
            prefill_groups=prefill_groups,
            query_lengths=tuple(query_lengths),
            state_slots=state_slots,
        )
        return input_ids, positions

    def prepare_decode(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []
        block_table_rows = []
        for seq in seqs:
            input_ids.append(seq.last_token)
            # RoPE 位置按真实 token 序号增长；物理寻址（槽位、上下文长度）
            # 一律由保留长度驱动——绝对位置与保留长度分离（stage4 设计 3.6）。
            positions.append(len(seq) - 1)
            context_lens.append(seq.retained_tokens)
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1)
            block_table_rows.append(seq.block_table)
        input_ids = _to_device(input_ids, torch.int64)
        positions = _to_device(positions, torch.int64)
        # 主机侧列表求最大值，再转张量——`max()` 作用于 CUDA 张量会逐元素
        # 触发设备到主机同步（每个 decode step 同步 batch 次）。与 prepare_prefill
        # 的 max_seqlen_k 算法一致。
        max_seqlen_k = max(context_lens) if context_lens else 0
        slot_mapping = _to_device(slot_mapping, torch.int32)
        context_lens = _to_device(context_lens, torch.int32)
        block_tables = _prepare_block_tables(block_table_rows)
        cu_seqlens_q = torch.arange(len(seqs) + 1, dtype=torch.int32, device=input_ids.device)
        state_slots = self._hybrid_state_slots(seqs)
        set_context(
            False,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=1,
            max_seqlen_k=max_seqlen_k,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            query_lengths=(1,) * len(seqs),
            state_slots=state_slots,
        )
        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence]):
        temperatures = _to_device([seq.temperature for seq in seqs], torch.float32)
        if not any(seq.top_p < 1 or seq.top_k > 0 or seq.min_p > 0 for seq in seqs):
            return temperatures, None
        filters = (
            _to_device([seq.top_p for seq in seqs], torch.float32),
            _to_device([seq.top_k for seq in seqs], torch.int64),
            _to_device([seq.min_p for seq in seqs], torch.float32),
        )
        return temperatures, filters

    @staticmethod
    def apply_presence_penalty(logits: torch.Tensor, seqs: list[Sequence]) -> torch.Tensor:
        """对每条序列历史中出现过的 token 各减一次 presence penalty。"""
        if not any(seq.presence_penalty != 0 for seq in seqs):
            return logits
        adjusted = logits.float().clone()
        for row, seq in enumerate(seqs):
            if seq.presence_penalty == 0:
                continue
            token_ids = torch.tensor(list(set(seq.token_ids)), dtype=torch.int64, device=logits.device)
            adjusted[row, token_ids] -= seq.presence_penalty
        return adjusted

    def _record_decode_execution(self, mode: str) -> None:
        self.last_decode_execution = mode
        self.decode_execution_counts[mode] += 1

    def _hybrid_decode_needs_eager(self, batch_size: int) -> bool:
        """hybrid decode 没有**精确** bucket 时必须 eager，不能回放较大的图。

        GDN 层按 `Context.state_slots` 原地写 conv/recurrent state。用邻近 bucket 回放时
        `[batch_size, bucket)` 这些 padding 行携带的是上一轮（或 capture 时）留下的 slot，
        图会照常为它们算一遍并 `index_copy_` 写回，把那条请求的 state 覆盖成用陈旧
        token 算出的结果——复现见 `tests/quantization/test_gdn_frontend_cudagraph.py`。
        padding 行也无法用哨兵中和：FLA 之前的 `index_select` 不接受负下标。

        这是 hybrid 模型的图调度语义，不是 kernel 失败后的 backend fallback；非 hybrid
        模型的既有 padded graph 行为不变。
        """
        if getattr(self, "hybrid_state_pool", None) is None:
            return False
        return batch_size not in getattr(self, "graphs", {})

    @torch.inference_mode()
    def run_model(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        is_prefill: bool,
        return_eagle_features: bool = False,
    ):
        if (
            is_prefill
            or self.enforce_eager
            or input_ids.size(0) > 512
            or self._hybrid_decode_needs_eager(input_ids.size(0))
        ):
            if not is_prefill:
                self._record_decode_execution("eager")
            if return_eagle_features:
                hidden_states, fused = self.model(input_ids, positions, True)
                return self.model.compute_logits(hidden_states), fused
            return self.model.compute_logits(self.model(input_ids, positions))
        else:
            assert not return_eagle_features, (
                "EAGLE-3 特征暴露只支持 eager/prefill 路径；CUDA graph 与 W8A8 融合"
                "路径下取到的中间态不是训练时的浮点特征分布（见 Qwen3Model.forward）"
            )
            bs = input_ids.size(0)
            context = get_context()
            # hybrid 批次到这里必然精确命中（`_hybrid_decode_needs_eager` 已把其余情况
            # 送去 eager）；非 hybrid 仍取最近的不小于 bs 的 bucket。
            graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
            graph_vars = self.graph_vars
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
            graph_vars["slot_mapping"].fill_(-1)
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"].zero_()
            graph_vars["context_lens"][:bs] = context.context_lens
            graph_vars["block_tables"][:bs, : context.block_tables.size(1)] = context.block_tables
            if "state_slots" in graph_vars:
                if context.state_slots is None or context.state_slots.numel() != bs:
                    raise RuntimeError("CUDA graph GDN decode 需要与 batch 一一对应的 state_slots")
                graph_vars["state_slots"][:bs] = context.state_slots
            graph.replay()
            self._record_decode_execution("graph")
            return self.model.compute_logits(graph_vars["outputs"][:bs])

    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
        temperatures, filters = self.prepare_sample(seqs)
        logits = self.run_model(input_ids, positions, is_prefill)
        self._save_hybrid_checkpoints(seqs)
        logits = self.apply_presence_penalty(logits, seqs)
        token_ids = (
            self.sampler(logits, temperatures).tolist()
            if filters is None
            else self.sampler(logits, temperatures, *filters).tolist()
        )
        reset_context()
        return token_ids

    @torch.inference_mode()
    def prefill_logits(self, seq: Sequence) -> torch.Tensor:
        """对单个已分配 block 的序列做一次 prefill，返回全位置 logits (len, vocab)。
        供 eval harness 的 PPL 用；复用 run_speculative 的 logits_indices 模式。

        注意：整段一次性 prefill 是 fresh 路径（block_tables=None），attention 读
        raw FP16 K/V，**不经过 INT8 KV cache 读取**。要度量 KV 量化质量须用
        `prefill_logits_chunked`。"""
        input_ids, positions = self.prepare_prefill([seq])
        get_context().logits_indices = torch.arange(len(seq), device=input_ids.device)
        logits = self.run_model(input_ids, positions, True)
        reset_context()
        return logits

    def prefill_logits_chunked(self, seq: Sequence, chunk_size: int) -> torch.Tensor:
        """cache-aware 分块 teacher forcing：逐块 prefill，返回全位置 logits (len, vocab)。

        第 N 块（N>0）的 num_cached_tokens>0 触发 prepare_prefill 走 prefix 分支，
        经 block table 读取前 N-1 块已量化写入的 KV，从而让 INT8 KV 真正参与
        attention——这是与整段 fresh prefill 的关键区别，也是 KV 量化质量评测的前提。
        第 0 块为 fresh（raw FP16）并写入 cache，两配置共用同一基线，KL/PPL delta 中
        自然抵消。chunk_size=1 最接近逐 token decode，128/256/512 测 chunked prefill。"""
        assert chunk_size >= 1, "chunk_size 必须 >= 1"
        total = len(seq)
        rows = []
        start = 0
        while start < total:
            end = min(start + chunk_size, total)
            seq.num_cached_tokens = start
            seq.num_scheduled_tokens = end - start
            input_ids, positions = self.prepare_prefill([seq])
            get_context().logits_indices = torch.arange(end - start, device=input_ids.device)
            rows.append(self.run_model(input_ids, positions, True))
            reset_context()
            start = end
        return torch.cat(rows, dim=0)

    def verify_seq(self, seq: Sequence, seq_logits: torch.Tensor) -> list[int]:
        # 部分 prefill 未完成：本序列不产出 token
        if seq.is_prefill and seq.num_cached_tokens + seq.num_scheduled_tokens < seq.num_prompt_tokens:
            return []
        d = len(seq.draft_tokens)
        rows = seq_logits if d > 0 else seq_logits[-1:]
        if seq.temperature == 0:
            # 贪心验证只比较 argmax；避免把零温度送入 softmax 的除法路径。
            return rejection_verify(seq.draft_tokens, rows, self.sampler, temperature=0)
        temps = torch.full((rows.size(0),), seq.temperature, dtype=torch.float32, device=rows.device)
        probs = self.sampler.probs(rows, temps)
        return rejection_verify(seq.draft_tokens, probs, self.sampler, temperature=seq.temperature)

    @torch.inference_mode()
    def run_speculative(self, seqs: list[Sequence], dead_seq_ids: list[int] | None = None) -> list[list[int]] | None:
        """执行一步投机验证；静态驱逐分数由每层 KV store 直接幂等写入。"""
        try:
            is_eagle3 = self.eagle3_proposer is not None
            if is_eagle3:
                if dead_seq_ids:
                    self.eagle3_proposer.release(dead_seq_ids)
                for seq in seqs:
                    # k=0 的 closure step 没有占位，也不会调用 proposer。
                    if not seq.is_prefill and seq.draft_tokens:
                        assert self.eagle3_proposer.has_state(seq.seq_id), (
                            f"seq {seq.seq_id} 预留了 draft 槽位但没有 draft 状态，说明其 prefill 阶段漏了 advance()"
                        )
                        seq.fill_draft_slots(self.eagle3_proposer.propose(seq))

            input_ids, positions = self.prepare_prefill(seqs)
            logits_indices: list[int] = []
            kept: list[int] = []
            spans: list[tuple[int, int]] = []
            offset = 0
            for seq in seqs:
                q = seq.num_scheduled_tokens
                spans.append((offset, q))
                if seq.is_prefill:
                    logits_indices.append(offset + q - 1)
                    kept.append(1)
                else:
                    logits_indices.extend(range(offset, offset + q))
                    kept.append(q)
                offset += q

            context = get_context()
            context.logits_indices = torch.tensor(logits_indices, dtype=torch.int64, device=input_ids.device)
            if is_eagle3:
                logits, fused = self.run_model(input_ids, positions, True, return_eagle_features=True)
            else:
                logits = self.run_model(input_ids, positions, True)
            self._save_hybrid_checkpoints(seqs)
            chunks = torch.split(logits, kept, dim=0)
            accepted_lists = [self.verify_seq(seq, chunk) for seq, chunk in zip(seqs, chunks)]
            if is_eagle3:
                for seq, accepted, span in zip(seqs, accepted_lists, spans):
                    if seq.speculation_disabled:
                        continue
                    span_offset, query_rows = span
                    seq_fused = fused[span_offset : span_offset + query_rows]
                    if seq.is_prefill:
                        # prefill query 都是真实 token，与 verify 是否产出 next 无关。
                        start = seq.num_cached_tokens
                        tokens = seq.token_ids[start : start + query_rows]
                        self.eagle3_proposer.advance(seq.seq_id, seq_fused, start, tokens)
                    else:
                        # EAGLE 状态只接收 rejection_verify 接受前缀；最终 stop
                        # 截断仍由 scheduler 处理，不影响物理尾槽的幂等静态分数。
                        n = len(accepted)
                        tokens = [seq.last_committed_token()] + accepted[: n - 1]
                        self.eagle3_proposer.advance(
                            seq.seq_id,
                            seq_fused[:n],
                            seq.num_cached_tokens,
                            tokens,
                        )
            return accepted_lists
        finally:
            reset_context()

    def release_sequence_states(self, seq_ids: list[int]) -> None:
        """释放 finish/abort/preempt 序列拥有的 draft 与 GDN persistent state。"""
        if self.eagle3_proposer is not None:
            self.eagle3_proposer.release(seq_ids)
        if self.hybrid_state_pool is not None:
            self.hybrid_state_pool.release(seq_ids)

    @torch.inference_mode()
    def capture_cudagraph(self):
        if hasattr(self, "graphs"):
            self.destroy_cudagraph()
        pool = getattr(self, "hybrid_state_pool", None)
        if pool is not None and pool.free_slots != pool.capacity:
            # warmup 与 capture 都会以 slot 0..bs-1 真跑一遍模型并写回 state。初始化阶段
            # 无人持有 slot，这些写入随后会被 `slots_for_with_new` 的清零覆盖；一旦有活跃
            # 请求就等于用假 token 改写它的历史，只能拒绝而不是先清空请求状态。
            raise RuntimeError(
                f"GDN state pool 仍有 {pool.capacity - pool.free_slots} 个 slot 被请求持有，"
                "不能在此时捕获 CUDA graph"
            )
        config = self.config
        hf_config = config.hf_config
        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)
        # Hybrid 模型的 GDN state 按 sequence slot 读写。图内必须持有稳定地址的 slot
        # 张量，replay 前再把本轮真实 slot 拷入；直接捕获 prepare_decode 产生的临时
        # state_slots 会把首次请求的槽位永久固化到图中。
        state_slots = torch.arange(max_bs, dtype=torch.int64, device=input_ids.device) if self.hybrid_state_pool else None
        self.graph_bs = sorted({bs for bs in [1, 2, 4, 8] if bs <= max_bs} | set(range(16, max_bs + 1, 16)) | {max_bs})
        self.graphs = {}
        self.graph_pool = None

        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            set_context(
                False,
                cu_seqlens_q=torch.arange(bs + 1, dtype=torch.int32, device=input_ids.device),
                slot_mapping=slot_mapping[:bs],
                context_lens=context_lens[:bs],
                block_tables=block_tables[:bs],
                query_lengths=(1,) * bs,
                state_slots=state_slots[:bs] if state_slots is not None else None,
            )
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])  # warmup
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])  # capture
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
            **({"state_slots": state_slots} if state_slots is not None else {}),
        )
        self.cudagraph_signature = self._current_cudagraph_signature()

    def _current_cudagraph_signature(self) -> tuple[str, ...]:
        """graph 绑定 artifact、KV/preprocess/GEMM/量化 backend 与 kernel 版本。

        全部 backend 选择都必须入签名：它们在图里捕获的是不同 kernel，切后端后复用
        旧图会静默执行上一个后端的 kernel——正是不变式禁止的那类静默路径切换。
        """
        return (
            str(Path(self.config.model).resolve()),
            getattr(self.config, "kvcache_dtype", "fp16"),
            getattr(self.config, "decode_qkv_preprocess_backend", "unfused"),
            getattr(self.config, "w8a8_int8_gemm_backend", "triton"),
            getattr(self.config, "w8a8_int8_producer_backend", "triton"),
            getattr(self.config, "w8a8_fp8_producer_backend", "triton"),
            getattr(self.config, "w8a8_fp8_gemm_backend", "auto_probe"),
            "qwen3-decode-qkv-preprocess-v1",
            "hybrid-exact-bucket-v1",
            getattr(self.config, "gdn_decode_frontend_backend", "unfused"),
            "gdn-decode-frontend-v1",
        )

    def destroy_cudagraph(self) -> None:
        """切换 artifact 或 backend 前清除 runner 持有的全部旧 graph 引用。"""
        graphs = getattr(self, "graphs", None)
        if graphs is not None:
            graphs.clear()
        for name in ("graphs", "graph_pool", "graph_vars", "graph_bs"):
            if hasattr(self, name):
                delattr(self, name)
        self.cudagraph_signature = None
