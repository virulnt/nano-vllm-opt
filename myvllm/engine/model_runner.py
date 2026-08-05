from dataclasses import replace
from itertools import accumulate

import torch
import torch.nn.functional as F

from myvllm.config import Config
from myvllm.engine.cudagraph import CUDAGraphManager
from myvllm.engine.decode_metadata import DecodeMetadataBuffers, DecodeMetadataView, SamplingMetadataBuffers
from myvllm.engine.sequence import Sequence
from myvllm.engine.speculative import batched_rejection_verify, greedy_verify_tokens
from myvllm.layers.sampler import Sampler
from myvllm.quant.mtp_draft_vocab import load_draft_vocab
from myvllm.engine.kv.backend import FLASH_ATTN_PAGE_SIZE, flash_prefill_workspace_tokens
from myvllm.utils.context import (
    Context,
    FlashPrefillChunk,
    GDNExportMetadata,
    GDNVerifyMetadata,
    PrefillGroup,
    get_context,
    reset_context,
    set_context,
    use_context,
)


def _to_device(values, dtype: torch.dtype) -> torch.Tensor:
    return torch.tensor(values, dtype=dtype, pin_memory=True).cuda(non_blocking=True)


def _prepare_block_tables(block_tables: list[list[int]]) -> torch.Tensor:
    max_len = max(map(len, block_tables))
    return _to_device([table + [-1] * (max_len - len(table)) for table in block_tables], torch.int32)


def plan_flash_prefill_chunks(
    block_tables: list[list[int]],
    query_lengths: list[int],
    key_lengths: list[int],
    block_size: int,
    workspace_tokens: int,
) -> list[dict]:
    """把一段分页 prefill 行按紧凑页布局切成若干次 flash-attn 调用（纯 host 计算）。

    每行只取覆盖 ``key_lengths[r]`` 的 block，补齐到整个 256-token 页；按行顺序贪心装段，
    段内页的 token 总数不超过 ``workspace_tokens``。单行最多 ``max_model_len`` 个 key，而上限
    恰好容下一条满长序列，所以任何一行都能独占一段。

    Returns:
        每段一个 dict：``rows``（行区间）、``cu_q`` / ``cu_k``（段内前缀和）、``max_q`` / ``max_k``、
        ``block_table``（各行物理 block 依次排开，补位 -1）与 ``page_table``（各行页号，补位 0）。

    Raises:
        ValueError: 某行的 key 数超过上限，或 block 表不够覆盖 key 数。
    """
    blocks_per_page = FLASH_ATTN_PAGE_SIZE // block_size
    chunks: list[dict] = []
    current: dict | None = None
    for row, (table, seqlen_q, seqlen_k) in enumerate(zip(block_tables, query_lengths, key_lengths, strict=True)):
        needed = -(-seqlen_k // block_size)
        if needed > len(table):
            raise ValueError(f"第 {row} 行 key 数 {seqlen_k} 需要 {needed} 个 block，block 表只有 {len(table)} 个")
        pages = -(-needed // blocks_per_page)
        if pages * FLASH_ATTN_PAGE_SIZE > workspace_tokens:
            raise ValueError(f"第 {row} 行需要 {pages * FLASH_ATTN_PAGE_SIZE} token 的临时页，超过上限 {workspace_tokens}")
        if current is None or current["tokens"] + pages * FLASH_ATTN_PAGE_SIZE > workspace_tokens:
            current = {"rows": [row, row], "cu_q": [0], "cu_k": [0], "max_q": 0, "max_k": 0,
                       "block_table": [], "row_pages": [], "tokens": 0}
            chunks.append(current)
        current["rows"][1] = row + 1
        current["cu_q"].append(current["cu_q"][-1] + seqlen_q)
        current["cu_k"].append(current["cu_k"][-1] + seqlen_k)
        current["max_q"] = max(current["max_q"], seqlen_q)
        current["max_k"] = max(current["max_k"], seqlen_k)
        first_page = len(current["block_table"]) // blocks_per_page
        current["block_table"].extend(table[:needed] + [-1] * (pages * blocks_per_page - needed))
        current["row_pages"].append(list(range(first_page, first_page + pages)))
        current["tokens"] += pages * FLASH_ATTN_PAGE_SIZE
    for chunk in chunks:
        row_pages = chunk.pop("row_pages")
        width = max(map(len, row_pages))
        chunk["page_table"] = [pages + [0] * (width - len(pages)) for pages in row_pages]
        del chunk["tokens"]
    return chunks


def _flash_prefill_chunks(
    block_tables: list[list[int]],
    query_lengths: list[int],
    key_lengths: list[int],
    query_offsets: list[int],
    block_size: int,
    workspace_tokens: int,
) -> tuple[FlashPrefillChunk, ...]:
    """`plan_flash_prefill_chunks` 的结果搬上 device；``query_offsets`` 是各行在所属 q 里的起始行。"""
    result = []
    for chunk in plan_flash_prefill_chunks(block_tables, query_lengths, key_lengths, block_size, workspace_tokens):
        first, last = chunk["rows"]
        result.append(FlashPrefillChunk(
            query_start=query_offsets[first],
            query_end=query_offsets[first] + chunk["cu_q"][-1],
            cu_seqlens_q=_to_device(chunk["cu_q"], torch.int32),
            cu_seqlens_k=_to_device(chunk["cu_k"], torch.int32),
            max_seqlen_q=chunk["max_q"],
            max_seqlen_k=chunk["max_k"],
            block_table=_to_device([chunk["block_table"]], torch.int32),
            page_table=_to_device(chunk["page_table"], torch.int32),
        ))
    return tuple(result)


class ModelRunner:
    """将 batch metadata 转为 device 输入，并执行 forward、sample 与 CUDA graph。

    prepare 阶段把 ``Sequence`` 的主机状态转换为 device metadata；layer 侧只通过
    全局 ``Context`` 读取本轮不可变视图。设备、模型与资源生命周期由 ``GPUWorker`` 持有。
    """

    def __init__(self, config: Config, model, mtp=None) -> None:
        self.config = config
        self.model = model
        # MTP draft 层；None 表示不投机。它与目标模型共用 embedding / lm_head 与 block table。
        self.mtp = mtp
        # draft 子集 lm_head：(子集权重 (n, hidden)，子集 → 整词表 id (n,))。构造期就切出来，
        # 让这份拷贝早于 KV cache 按剩余显存定容。
        self._draft_head: tuple[torch.Tensor, torch.Tensor] | None = None
        if mtp is not None and config.mtp_draft_vocab is not None:
            weight = model.lm_head.weight
            ids = torch.tensor(
                load_draft_vocab(config.mtp_draft_vocab, config.hf_config.vocab_size),
                dtype=torch.int64,
                device=weight.device,
            )
            self._draft_head = (weight.index_select(0, ids).contiguous(), ids)
        # 纯验证批的目标前向 graph；由 worker 在资源就绪后按需捕获。
        self.spec_graphs = None
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        # 量化 KV 走 flash-attn 分页 prefill 时，分页行按这个 token 上限切段（见 FlashPrefillChunk）。
        self.flash_prefill_workspace_tokens = (
            flash_prefill_workspace_tokens(config.max_model_len)
            if config.quantized_prefill_backend == "flash_attn"
            else None
        )
        self.sampler = Sampler()
        self.last_decode_execution: str | None = None
        self.decode_execution_counts: dict[str, int] = {"eager": 0, "graph": 0}
        self.cudagraphs = CUDAGraphManager(config, model, self.block_size)
        # Worker 在 warmup 后绑定 GDN state；warmup 必须能经过空 block table 分支。
        self.hybrid_state_pool = None
        self.hybrid_state_checkpoints = None
        # 一次投机前向产生的逐位置物理槽；checkpoint 保存完成后立即清空，不跨 engine step 持有。
        self._speculative_verify_slots: dict[int, tuple[int, ...]] = {}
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
        pool = self.hybrid_state_pool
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
            # 「一个 CTA 串完整条 KV」的固定开销。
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
                        flash_chunks=(
                            None if run_fresh or run_decode else self._flash_chunks(
                                block_table_rows[run_start:run_end], query_lengths[run_start:run_end],
                                key_lengths[run_start:run_end], local_cu_q[:-1])
                        ),
                    )
                )
                run_start = run_end
            prefill_groups = tuple(groups)
        flash_chunks = (
            self._flash_chunks(block_table_rows, query_lengths, key_lengths, cu_seqlens_q_host[:-1])
            if block_tables is not None and prefill_groups is None
            else None
        )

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
            flash_chunks=flash_chunks,
            query_lengths=tuple(query_lengths),
            state_slots=state_slots,
            gdn_exports=gdn_exports,
        )
        return input_ids, positions

    def _flash_chunks(self, block_tables, query_lengths, key_lengths, query_offsets):
        """仅在量化 KV 走 flash-attn 分页 prefill 时切段；其他 backend 不读这个字段，返回 None。"""
        if self.flash_prefill_workspace_tokens is None:
            return None
        return _flash_prefill_chunks(
            block_tables, query_lengths, key_lengths, query_offsets, self.block_size,
            self.flash_prefill_workspace_tokens)

    def _decode_replays_graph(self, batch: int) -> bool:
        return not self.enforce_eager and self.cudagraphs.can_replay(batch)

    def prepare_decode(self, seqs: list[Sequence]):
        """把本批 decode metadata 写进 persistent device 缓冲，并按视图设置 Context。

        RoPE 位置按真实 token 序号增长；物理寻址（槽位、上下文长度）一律由保留长度驱动——绝对
        位置与保留长度分离。`max_seqlen_k` 仍在主机列表上求：`max()` 作用于 CUDA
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
        """对每条序列已生成过的 token 各减一次 presence penalty；prompt 中的 token 不计入。"""
        if not any(seq.presence_penalty != 0 for seq in seqs):
            return logits
        adjusted = logits.float().clone()
        for row, seq in enumerate(seqs):
            generated = set(seq.completion_token_ids)
            if seq.presence_penalty == 0 or not generated:
                continue
            token_ids = torch.tensor(sorted(generated), dtype=torch.int64, device=logits.device)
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
    ):
        if is_prefill or not self._decode_replays_graph(input_ids.size(0)):
            if not is_prefill:
                self._record_decode_execution("eager")
            return self.model.compute_logits(self.model(input_ids, positions))
        else:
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
            # 是整张词表的 GEMV，按 checkpoint interval 切段时每段都要付一次。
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
        供 eval harness 的 PPL 用。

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

    # ---- MTP 投机 ----------------------------------------------------------------

    def _lm_head(self, hidden: torch.Tensor) -> torch.Tensor:
        """对给定行直接算整词表 logits，不经 Context 的行选择。"""
        return F.linear(hidden, self.model.lm_head.weight)

    def _draft_argmax(self, hidden: torch.Tensor) -> torch.Tensor:
        """draft 的贪心 token；配置了子集时只在子集上算 lm_head，再映射回整词表 id。"""
        if self._draft_head is None:
            return self._lm_head(hidden).argmax(dim=-1)
        weight, ids = self._draft_head
        return ids[F.linear(hidden, weight).argmax(dim=-1)]

    def _gdn_verify_metadata(self, seqs: list[Sequence]) -> GDNVerifyMetadata | None:
        """批首验证行的逐位置状态槽，以及批尾 prefill 行按行重新定基的 GDN Context。

        调度器保证 decode（验证）行排在批首；验证行没有检查点导出点，导出点只按 prefill 子批重新编号。
        """
        pool = self.hybrid_state_pool
        num_verify = 0
        while num_verify < len(seqs) and not seqs[num_verify].is_prefill:
            num_verify += 1
        if any(not seq.is_prefill for seq in seqs[num_verify:]):
            raise RuntimeError("MTP 验证行必须连续排在批首")
        if num_verify == 0:
            return None
        if pool is None:
            raise RuntimeError("MTP 验证需要已绑定的 GDN state pool")
        verify_seqs, rest_seqs = seqs[:num_verify], seqs[num_verify:]
        lengths = [seq.num_scheduled_tokens for seq in verify_seqs]
        t_max = max(lengths)
        out_slots = [pool.verify_slots(seq.seq_id)[:t_max] for seq in verify_seqs]
        if any(len(row) < t_max for row in out_slots):
            raise RuntimeError(f"验证行数 {t_max} 超过每序列 {1 + pool.spare_slots_per_sequence} 个状态槽")
        rest = None
        if rest_seqs:
            rest_lengths = [seq.num_scheduled_tokens for seq in rest_seqs]
            rest_cu = [0, *accumulate(rest_lengths)]
            rest = Context(
                is_prefill=True,
                cu_seqlens_q=_to_device(rest_cu, torch.int32),
                query_lengths=tuple(rest_lengths),
                state_slots=_to_device([pool.slot_for(seq.seq_id) for seq in rest_seqs], torch.int64),
                gdn_exports=self._gdn_export_metadata(rest_seqs, rest_cu, rest_lengths),
            )
        return GDNVerifyMetadata(
            num_rows=sum(lengths),
            state_slots=_to_device([pool.slot_for(seq.seq_id) for seq in verify_seqs], torch.int64),
            out_slots=_to_device(out_slots, torch.int64),
            verify_cu=_to_device([0, *accumulate(lengths)], torch.int64),
            rest=rest,
        )

    @staticmethod
    def _prefill_incomplete(seq: Sequence) -> bool:
        """本步之后 prompt 仍未算完（chunked prefill 中间块）：该行不产出 token。"""
        return seq.is_prefill and seq.num_cached_tokens + seq.num_scheduled_tokens < seq.num_tokens

    @staticmethod
    def _speculative_presence_penalty(logits: torch.Tensor, seqs: list[Sequence], counts: list[int]) -> torch.Tensor:
        """按位置施加 presence penalty：第 i 个待定位置的历史是已提交的生成 token 加 ``drafts[:i]``。

        验证时 draft 已暂存进 ``seq.token_ids``；直接复用 ``apply_presence_penalty`` 会让前面的
        位置提前惩罚它之后才出现的 draft，改变目标分布。
        """
        if not any(seq.presence_penalty != 0 for seq in seqs):
            return logits
        adjusted = logits.float().clone()
        offset = 0
        for seq, count in zip(seqs, counts, strict=True):
            if seq.presence_penalty != 0:
                drafts = seq.draft_tokens
                # 与非投机路径同口径：prompt 中的 token 不计入历史。
                committed = set(seq.token_ids[seq.num_prompt_tokens : seq.num_tokens - len(drafts)])
                if committed:
                    index = torch.tensor(sorted(committed), dtype=torch.int64, device=logits.device)
                    adjusted[offset : offset + count, index] -= seq.presence_penalty
                seen = set(committed)
                for i in range(1, count):
                    seen.add(drafts[i - 1])
                    extra = [token for token in seen if token not in committed]
                    if extra:
                        adjusted[offset + i, extra] -= seq.presence_penalty
            offset += count
        return adjusted

    def _verify_sampled(self, seqs: list[Sequence], logits: torch.Tensor) -> list[list[int]]:
        """温度采样行的整批验证：与非投机同一个 ``Sampler.probs`` 构造目标分布，再拒绝采样。

        ``logits`` 按序列依次排列，每条序列 ``len(draft_tokens) + 1`` 行，已施加 presence penalty。
        """
        counts = [len(seq.draft_tokens) + 1 for seq in seqs]

        def per_row(values, dtype):
            return _to_device([value for value, count in zip(values, counts) for _ in range(count)], dtype)

        temperatures = per_row([seq.temperature for seq in seqs], torch.float32)
        filters = ()
        if any(seq.top_p < 1 or seq.top_k > 0 or seq.min_p > 0 for seq in seqs):
            filters = (
                per_row([seq.top_p for seq in seqs], torch.float32),
                per_row([seq.top_k for seq in seqs], torch.int64),
                per_row([seq.min_p for seq in seqs], torch.float32),
            )
        probs = self.sampler.probs(logits, temperatures, *filters)
        return batched_rejection_verify([seq.draft_tokens for seq in seqs], probs, self.sampler)

    @torch.inference_mode()
    def run_speculative(self, seqs: list[Sequence]) -> tuple[list[list[int]], list[list[int]]]:
        """执行一步 MTP 投机，返回每行的接受 token 与下一步的 draft。

        1. 目标模型前向：批首验证行（1+k 个位置）逐位置写 GDN 状态槽，批尾 prefill 行照常；
        2. 逐序列接受/拒绝，接受 n 个 token 的验证行把第 n-1 个位置的状态槽提升为已提交槽；
        3. MTP 首遍复用本批 attention metadata，行 r 的输入是目标隐藏态 r 与其后一个 token，
           写入 MTP 层 KV 并在「最后一个已提交位置」给出第 1 个 draft；
        4. 其余 k-1 个 draft 以单 token decode 递推。

        prefill 未完成的行没有接受 token，也没有 draft。
        """
        if self.mtp is None:
            raise RuntimeError("run_speculative 需要已加载的 MTP 层")
        if self.hybrid_state_pool is None:
            raise RuntimeError("run_speculative 需要已绑定的 GDN state pool")
        if self._speculative_verify_slots:
            raise RuntimeError("上一步投机验证槽尚未完成 checkpoint 保存")
        try:
            graphs = self.spec_graphs
            if graphs is not None and self.hybrid_state_pool is not None and graphs.can_replay(seqs):
                # 纯验证批：metadata 写进持久缓冲后回放；checkpoint 等接受边界确定后在 graph 外保存。
                hidden, context = graphs.replay(seqs, self.hybrid_state_pool)
                rows = len(seqs) * graphs.tokens
                input_ids, positions = graphs.input_ids[:rows], graphs.positions[:rows]
            else:
                input_ids, positions = self.prepare_prefill(seqs)
                context = get_context()
                context.gdn_verify = self._gdn_verify_metadata(seqs)
                hidden = self.model(input_ids, positions)
                self._save_hybrid_checkpoints(seqs)

            # 每条序列需要验证的行：验证行全部，prefill 行只看末行。
            spans, logit_rows = [], []
            offset = 0
            for seq in seqs:
                rows = seq.num_scheduled_tokens
                spans.append((offset, rows))
                logit_rows.extend(range(offset + (0 if not seq.is_prefill else rows - 1), offset + rows))
                offset += rows
            counts = [1 if seq.is_prefill else seq.num_scheduled_tokens for seq in seqs]
            # 贪心行与非投机一样，在 presence penalty 之后取 argmax。
            logits = self._speculative_presence_penalty(
                self._lm_head(hidden[_to_device(logit_rows, torch.int64)]), seqs, counts
            )
            # 贪心与采样行各自整批在 GPU 上算完、一次传回 host；逐行 ``int(argmax())`` 或
            # ``float(p[x])`` 会为每个 draft 位置插入一次 host 同步。
            greedy_tokens = logits.argmax(dim=-1).tolist() if any(seq.temperature == 0 for seq in seqs) else None
            starts = [0, *accumulate(counts)]
            # chunked prefill 中间块不能产出 token，否则会把预测值插进 prompt 中间。
            sampled = [
                index
                for index, seq in enumerate(seqs)
                if seq.temperature != 0 and not self._prefill_incomplete(seq)
            ]
            sampled_accepts = {}
            if sampled:
                rows = [row for index in sampled for row in range(starts[index], starts[index + 1])]
                sampled_logits = logits[_to_device(rows, torch.int64)]
                accepts = self._verify_sampled([seqs[index] for index in sampled], sampled_logits)
                sampled_accepts = dict(zip(sampled, accepts, strict=True))
            accepted_lists = []
            for index, seq in enumerate(seqs):
                if self._prefill_incomplete(seq):
                    accepted_lists.append([])
                elif seq.temperature == 0:
                    assert greedy_tokens is not None
                    accepted_lists.append(
                        greedy_verify_tokens(seq.draft_tokens, greedy_tokens[starts[index] : starts[index + 1]])
                    )
                else:
                    accepted_lists.append(sampled_accepts[index])

            pool = self.hybrid_state_pool
            for seq, accepted in zip(seqs, accepted_lists, strict=True):
                if not seq.is_prefill and seq.draft_tokens:
                    slots = tuple(pool.verify_slots(seq.seq_id)[: seq.num_scheduled_tokens])
                    if len(slots) != seq.num_scheduled_tokens:
                        raise RuntimeError(
                            f"seq {seq.seq_id} 的 {len(slots)} 个验证槽不足以覆盖 "
                            f"{seq.num_scheduled_tokens} 个位置"
                        )
                    self._speculative_verify_slots[seq.seq_id] = slots
                if not seq.is_prefill:
                    # 停止截断只会让请求 finish；活动请求的 accepted 不会在 scheduler 侧再缩短。
                    pool.commit_position(seq.seq_id, len(accepted) - 1)

            drafts = self._propose(seqs, spans, accepted_lists, hidden, input_ids, positions, context)
            return accepted_lists, drafts
        finally:
            reset_context()

    def _propose(self, seqs, spans, accepted_lists, hidden, input_ids, positions, context) -> list[list[int]]:
        """MTP 出 draft：首遍覆盖本批全部行（补齐 MTP 层 KV），其后单 token 递推。"""
        k = self.config.num_speculative_tokens
        next_tokens = input_ids.new_empty(input_ids.shape)
        host_next: list[int] = []
        anchors: list[tuple[int, int, int]] = []  # (seq 下标, 首遍输出行, 该行位置)
        for index, (seq, (offset, rows), accepted) in enumerate(zip(seqs, spans, accepted_lists, strict=True)):
            start = seq.num_cached_tokens
            if seq.is_prefill:
                # 行 r 的后继 token 是 token_ids[start + r + 1]；末行若 prefill 完成则是刚采样的 token。
                following = seq.token_ids[start + 1 : start + rows + 1]
                if accepted:
                    following = [*seq.token_ids[start + 1 : start + rows], accepted[0]]
                    anchors.append((index, offset + rows - 1, start + rows - 1))
                host_next.extend(following)
            else:
                # 验证行 r 的后继：接受段用 accepted[r]，其后用暂存 draft 补位（这些行的 MTP KV 下一步会被覆盖）。
                following = [*accepted, *seq.draft_tokens][:rows]
                following += [following[-1]] * (rows - len(following))
                host_next.extend(following)
                anchors.append((index, offset + len(accepted) - 1, start + len(accepted) - 1))
        next_tokens.copy_(_to_device(host_next, torch.int64))
        embeds = self.model.model.embed_tokens(next_tokens)
        # 首遍与目标前向共用同一份 attention metadata（位置、slot、block table），MTP 层写自己那一层 KV。
        with use_context(replace(context, gdn_verify=None, logits_indices=None)):
            mtp_hidden = self.mtp(embeds, positions, hidden)

        drafts: list[list[int]] = [[] for _ in seqs]
        if not anchors:
            return drafts
        rows = _to_device([row for _, row, _ in anchors], torch.int64)
        current_hidden = mtp_hidden[rows]
        current_tokens = self._draft_argmax(current_hidden)
        # 递推期间 draft 留在 device 上，结束后一次搬回 host，避免每步一次同步。
        produced = [(list(range(len(anchors))), current_tokens)]
        members = list(range(len(anchors)))
        for step in range(1, k):
            # 位置 = 锚点位置 + step；块表覆盖不到的序列停在这里（下一步 draft 变少）。
            keep = [
                i
                for i, member in enumerate(members)
                if anchors[member][2] + step < len(seqs[anchors[member][0]].block_table) * self.block_size
            ]
            if not keep:
                break
            members = [members[i] for i in keep]
            keep_index = _to_device(keep, torch.int64)
            current_hidden, current_tokens = current_hidden[keep_index], current_tokens[keep_index]
            step_positions = [anchors[member][2] + step for member in members]
            self._set_mtp_decode_context([seqs[anchors[member][0]] for member in members], step_positions)
            current_hidden = self.mtp(
                self.model.model.embed_tokens(current_tokens), _to_device(step_positions, torch.int64), current_hidden
            )
            current_tokens = self._draft_argmax(current_hidden)
            produced.append((list(members), current_tokens))
        host = torch.cat([tokens for _, tokens in produced]).tolist()
        cursor = 0
        for members_at_step, tokens in produced:
            for member, token in zip(members_at_step, host[cursor : cursor + len(members_at_step)], strict=True):
                drafts[anchors[member][0]].append(token)
            cursor += len(members_at_step)
        return drafts

    def save_speculative_checkpoints(self, seqs: list[Sequence]) -> None:
        """把 scheduler 已预留的投机边界从对应验证槽保存到 GPU checkpoint pool。

        scheduler 在验证完成后才知道边界；``save_tokens`` 是绝对 token 数，减去本步旧的
        ``num_cached_tokens`` 后定位验证位置。物理槽映射在 ``commit_position`` 轮转前已冻结。
        """
        try:
            for seq in seqs:
                slots = self._speculative_verify_slots.get(seq.seq_id)
                if slots is None or seq.gdn.save_slot == -1:
                    continue
                if self.hybrid_state_checkpoints is None:
                    raise RuntimeError("已预留 GDN checkpoint，但 runner 没有绑定 checkpoint pool")
                position = seq.gdn.save_tokens - seq.num_cached_tokens - 1
                if not 0 <= position < len(slots):
                    raise RuntimeError(
                        f"seq {seq.seq_id} 的 checkpoint 边界 {seq.gdn.save_tokens} "
                        f"不在本步 {len(slots)} 个验证位置内"
                    )
                self.hybrid_state_checkpoints.save_from_slot(
                    self.hybrid_state_pool, slots[position], seq.gdn.save_slot
                )
        finally:
            self._speculative_verify_slots.clear()

    def _set_mtp_decode_context(self, seqs: list[Sequence], positions: list[int]) -> None:
        """MTP 递推步的单 token decode metadata：位置 p 读写 block table 上的第 p 个 slot。"""
        slot_mapping = [
            seq.block_table[position // self.block_size] * self.block_size + position % self.block_size
            for seq, position in zip(seqs, positions, strict=True)
        ]
        set_context(
            False,
            cu_seqlens_q=_to_device(list(range(len(seqs) + 1)), torch.int32),
            max_seqlen_q=1,
            max_seqlen_k=max(positions) + 1,
            slot_mapping=_to_device(slot_mapping, torch.int32),
            context_lens=_to_device([position + 1 for position in positions], torch.int32),
            block_tables=_prepare_block_tables([seq.block_table for seq in seqs]),
            query_lengths=(1,) * len(seqs),
        )
    def release_sequence_states(self, seq_ids: list[int]) -> None:
        """释放 finish/abort/preempt 序列拥有的 GDN persistent state。"""
        if self.hybrid_state_pool is not None:
            self.hybrid_state_pool.release(seq_ids)
