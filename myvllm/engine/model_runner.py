from itertools import accumulate

import torch

from myvllm.config import Config
from myvllm.engine.cudagraph import CUDAGraphManager
from myvllm.engine.decode_metadata import DecodeMetadataBuffers, DecodeMetadataView, SamplingMetadataBuffers
from myvllm.engine.sequence import Sequence
from myvllm.engine.speculative import Eagle3Proposer, rejection_verify
from myvllm.layers.sampler import Sampler
from myvllm.models.eagle3 import load_eagle3_checkpoint
from myvllm.utils.context import GDNExportMetadata, PrefillGroup, get_context, reset_context, set_context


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
        self.cudagraphs = CUDAGraphManager(config, model, self.block_size)
        # Worker 在 warmup 后绑定 GDN state；warmup 必须能经过空 block table 分支。
        self.hybrid_state_pool = None
        self.hybrid_state_checkpoints = None
        # decode metadata 的 persistent device 缓冲在 bind_state_resources 时按是否 hybrid 建好；
        # 当前 decode 视图由 runner 持有，prefill 时丢弃。
        self.decode_metadata: DecodeMetadataBuffers | None = None
        self._decode_view: DecodeMetadataView | None = None
        # sampling 参数与 decode metadata 不同：prefill / decode 每步都要，且 warmup 早于
        # bind_state_resources，所以在构造期就按 max_num_seqs 建好（worker 已 set_device）。
        self.sampling_metadata = SamplingMetadataBuffers(
            config.max_num_seqs, torch.device("cuda", torch.cuda.current_device())
        )

    def bind_state_resources(self, state_pool, checkpoints) -> None:
        """绑定 runner 直接访问的 GDN active/checkpoint state，并建 decode metadata 缓冲。"""
        self.hybrid_state_pool = state_pool
        self.hybrid_state_checkpoints = checkpoints
        self.decode_metadata = DecodeMetadataBuffers(
            self.config.max_num_seqs,
            (self.config.max_model_len + self.block_size - 1) // self.block_size,
            torch.device("cuda", torch.cuda.current_device()),
            with_state_slots=state_pool is not None,
        )
        self.cudagraphs.bind_buffers(self.decode_metadata)

    def close(self) -> None:
        """释放 decode metadata 缓冲；worker exit 必须先销毁 graph 再调用它。"""
        if self.cudagraphs.graphs:
            raise RuntimeError("CUDA graph 仍引用 decode metadata 缓冲，close 前必须先 destroy")
        self._decode_view = None
        if self.decode_metadata is not None:
            self.decode_metadata.close()
            self.decode_metadata = None
        self.sampling_metadata.close()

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

    def _hybrid_state_slot_ids(self, seqs: list[Sequence]) -> "list[int] | None":
        """绑定本批的 GDN active slot（host 编号），并把命中的前缀检查点载入新建的 slot。

        载入必须发生在本次前向之前，且只对本次新建的 slot 生效：已在跑的请求 slot 里是它
        自己一路算过来的历史，覆盖它等于把序列的状态回拨到别的前缀。命中请求的新 slot
        会被 ``load_into`` 整片覆盖，因此分配时跳过清零。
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
        restored_ids = {seq.seq_id for seq in seqs if seq.gdn.load_slot != -1}
        if restored_ids and self.hybrid_state_checkpoints is None:
            raise RuntimeError(f"seq {sorted(restored_ids)} 命中 GDN 检查点，但本 worker 没有检查点池")
        slots, newly_allocated = pool.slot_ids_for_with_new(sequence_ids, overwritten_ids=restored_ids)
        for seq, is_new in zip(seqs, newly_allocated, strict=True):
            checkpoint_slot = seq.gdn.load_slot
            if checkpoint_slot == -1:
                continue
            if not is_new:
                raise RuntimeError(f"seq {seq.seq_id} 已持有 GDN state slot，不能再载入前缀检查点")
            self.hybrid_state_checkpoints.load_into(pool, seq.seq_id, checkpoint_slot)
        return slots

    def _hybrid_state_slots(self, seqs: list[Sequence]) -> "torch.Tensor | None":
        """`_hybrid_state_slot_ids` 的 device 物化：prefill 的变长 metadata 仍按批临时上传。"""
        slots = self._hybrid_state_slot_ids(seqs)
        return None if slots is None else _to_device(slots, torch.int64)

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

    def _gdn_export_metadata(
        self, seqs: list[Sequence], cu_seqlens_q_host: list[int], query_lengths: list[int]
    ) -> GDNExportMetadata | None:
        """把调度器预留好的前向中途导出点编成设备元数据；本步没有导出点时返回 None。

        FLA 对每条序列从本次切片起点重新按 64 分块，全局块号 = 前面各序列块数之和 + 本地块号。
        导出点落在块起点，状态是「进入该块之前」的前缀状态，所以本地块号 = (落点 - 本步起点) / 64。
        """
        if not any(seq.gdn.exports for seq in seqs):
            return None
        if self.hybrid_state_checkpoints is None:
            raise RuntimeError("本步有 GDN 导出点，但本 worker 没有检查点池")
        from myvllm.engine.hybrid.prefix import GDN_CHUNK_SIZE
        from operators.recurrent.gdn.triton.chunk_export import build_export_slot

        kernel = self.config.hf_config.linear_conv_kernel_dim
        pairs, slots, conv_rows = [], [], []
        chunk_offset = 0
        for row, (seq, length) in enumerate(zip(seqs, query_lengths, strict=True)):
            for tokens, slot in seq.gdn.export_slots():
                relative = tokens - seq.num_cached_tokens
                if not seq.is_prefill or relative <= 0 or relative >= length or relative % GDN_CHUNK_SIZE:
                    raise RuntimeError(
                        f"seq {seq.seq_id} 的导出点 {tokens} 不是本步 prefill 切片 "
                        f"[{seq.num_cached_tokens}, {seq.num_cached_tokens + length}) 内部的 64 块起点"
                    )
                pairs.append((chunk_offset + relative // GDN_CHUNK_SIZE, slot))
                slots.append(slot)
                # relative ≥ 64 > kernel：conv state 全部来自本步输入，不涉及旧 active conv state。
                token_row = cu_seqlens_q_host[row] + relative
                conv_rows.extend(range(token_row - kernel, token_row))
            chunk_offset += (length + GDN_CHUNK_SIZE - 1) // GDN_CHUNK_SIZE
        if not pairs:
            return None
        device = torch.device("cuda", torch.cuda.current_device())
        return GDNExportMetadata(
            export_slot=build_export_slot(chunk_offset, pairs, self.hybrid_state_checkpoints.capacity, device),
            slots=_to_device(slots, torch.int64),
            conv_rows=_to_device(conv_rows, torch.int64),
        )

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
        gdn_exports = self._gdn_export_metadata(seqs, cu_seqlens_q_host, query_lengths)
        # prefill 用独立的变长 metadata；上一步 decode 的 persistent 视图到此失效。
        self._decode_view = None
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
            gdn_exports=gdn_exports,
        )
        return input_ids, positions

    def _decode_replays_graph(self, batch: int) -> bool:
        return not self.enforce_eager and self.cudagraphs.can_replay(batch)

    def prepare_decode(self, seqs: list[Sequence]):
        """把本批 decode metadata 写进 persistent device 缓冲，并按视图设置 Context。

        RoPE 位置按真实 token 序号增长；物理寻址（槽位、上下文长度）一律由保留长度驱动——绝对
        位置与保留长度分离（stage4 设计 3.6）。`max_seqlen_k` 仍在主机列表上求：`max()` 作用于 CUDA
        张量会逐元素触发设备到主机同步。
        """
        if self.decode_metadata is None:
            raise RuntimeError("decode metadata 缓冲尚未建立；bind_state_resources 必须先于 decode")
        batch = len(seqs)
        state_slots = self._hybrid_state_slot_ids(seqs)
        # graph replay 用 bucket 行数（非 hybrid 会 padding）；eager 只写实际 batch。
        padded_batch = self.cudagraphs.padded_batch_for(batch) if self._decode_replays_graph(batch) else batch
        view = self.decode_metadata.write(seqs, self.block_size, state_slots, padded_batch=padded_batch)
        self._decode_view = view
        set_context(
            False,
            cu_seqlens_q=view.cu_seqlens_q,
            max_seqlen_q=1,
            max_seqlen_k=max(seq.retained_tokens for seq in seqs),
            slot_mapping=view.slot_mapping,
            context_lens=view.context_lens,
            block_tables=view.block_tables,
            query_lengths=(1,) * padded_batch,
            state_slots=view.state_slots,
        )
        return view.input_ids, view.positions

    def prepare_sample(self, seqs: list[Sequence]):
        """本批 sampling 参数的 device 视图；缓冲每步整段复用，见 `SamplingMetadataBuffers`。"""
        return self.sampling_metadata.write(seqs)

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

    @torch.inference_mode()
    def run_model(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        is_prefill: bool,
        return_eagle_features: bool = False,
    ):
        if is_prefill or not self._decode_replays_graph(input_ids.size(0)):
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
            view = self._decode_view
            if view is None or view.padded_batch != input_ids.size(0):
                raise RuntimeError("CUDA graph replay 需要 prepare_decode 刚写入的 decode metadata 视图")
            outputs = self.cudagraphs.replay(view)
            self._record_decode_execution("graph")
            return self.model.compute_logits(outputs)

    @torch.inference_mode()
    def _run_prefill_backbone(self, input_ids: torch.Tensor, positions: torch.Tensor) -> None:
        self.model(input_ids, positions)

    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int | None]:
        """执行一步并返回逐序列 token；未完成 prefill 的序列本步不产出 token，对应位置为 None。"""
        input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
        sample_rows = list(range(len(seqs)))
        if is_prefill:
            # 与 Scheduler.postprocess 同一判据。中间 chunk 的末位 logits 没有消费者，而 lm_head
            # 是整张词表的 GEMV（4070 SUPER 上 M=1 约 2.7 ms），按 checkpoint interval 切段时每段都要付一次。
            sample_rows = [
                row
                for row, seq in enumerate(seqs)
                if seq.num_cached_tokens + seq.num_scheduled_tokens >= seq.num_tokens
            ]
            if not sample_rows:
                self._run_prefill_backbone(input_ids, positions)
                self._save_hybrid_checkpoints(seqs)
                # 原先由采样结果的 tolist() 提供每步一次的同步；这里显式保留，不改变
                # 「上一步完成后才准备下一步」的执行模型。
                torch.cuda.current_stream().synchronize()
                reset_context()
                return [None] * len(seqs)
            if len(sample_rows) < len(seqs):
                query_ends = list(accumulate(seq.num_scheduled_tokens for seq in seqs))
                get_context().logits_indices = _to_device([query_ends[row] - 1 for row in sample_rows], torch.int64)

        sampled_seqs = [seqs[row] for row in sample_rows]
        logits = self.run_model(input_ids, positions, is_prefill)
        self._save_hybrid_checkpoints(seqs)
        logits = self.apply_presence_penalty(logits, sampled_seqs)
        if all(seq.temperature == 0 for seq in sampled_seqs):
            # 与 Sampler 中 temperature==0 分支取值相同，省掉整词表 softmax 与随机采样。
            sampled = logits.argmax(dim=-1).tolist()
        else:
            temperatures, filters = self.prepare_sample(sampled_seqs)
            sampled = (
                self.sampler(logits, temperatures).tolist()
                if filters is None
                else self.sampler(logits, temperatures, *filters).tolist()
            )
        reset_context()
        if len(sample_rows) == len(seqs):
            return sampled
        token_ids: list[int | None] = [None] * len(seqs)
        for row, token_id in zip(sample_rows, sampled):
            token_ids[row] = token_id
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
