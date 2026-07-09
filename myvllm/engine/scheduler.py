import logging
from collections import deque
from dataclasses import dataclass
from typing import Protocol

from myvllm.config import Config
from myvllm.engine.block_manager import BlockManager
from myvllm.engine.eviction import EvictionStats, PagedEvictionRunner
from myvllm.engine.hybrid_prefix import HybridStateIndex, is_hybrid_model
from myvllm.engine.hybrid_swap import HybridSwapCapacityError, HybridTransferQuarantined
from myvllm.engine.sequence import Sequence, SequenceStatus
from myvllm.engine.speculative import (
    NgramProposer,
    SharedNgramCorpus,
    max_speculative_drafts_before_eviction_boundary,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PreemptionEvent:
    """一次会使目标 KV 失效、后续需要重新 prefill 的请求级抢占。"""

    step: int
    recompute_tokens: int


class HybridSwapHooks(Protocol):
    """Scheduler 与 rank-0 CUDA transfer owner 之间的窄接口。"""

    def start_hybrid_swap_out(self, seq: Sequence) -> None: ...
    def poll_hybrid_swap_out(self, seq: Sequence) -> bool: ...
    def release_hybrid_swap_source(self, seq: Sequence) -> None: ...
    def start_hybrid_restore(self, seq: Sequence) -> None: ...
    def poll_hybrid_restore(self, seq: Sequence) -> bool: ...
    def finish_hybrid_restore(self, seq: Sequence) -> None: ...
    def discard_hybrid_checkpoint(self, seq: Sequence) -> None: ...
    def discard_failed_hybrid_checkpoint(self, seq: Sequence) -> None: ...


class Scheduler:
    """在 token budget 内协调 decode、chunked prefill 与 KV block 生命周期。

    每轮先保证已有 decode 请求前进，再用剩余 budget 接纳 waiting 请求。
    调度器是 ``Sequence`` 状态和 block 引用关系的唯一写入者；调用方必须在
    model step 完成后通过对应的 postprocess 方法提交结果。
    """

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        enable_prefix_cache = getattr(config, "enable_prefix_cache", True)
        self.hybrid_state_index = (
            HybridStateIndex(
                config.hybrid_state_cache_slots,
                config.hybrid_state_cache_interval,
                config.kvcache_block_size,
            )
            if enable_prefix_cache and is_hybrid_model(getattr(config, "hf_config", None))
            else None
        )
        self.block_manager = BlockManager(
            config.num_kvcache_blocks,
            config.kvcache_block_size,
            getattr(config, "prefix_cache_eviction_policy", "arc"),
            enable_prefix_cache,
            self.hybrid_state_index,
        )
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()
        self.preemption_recovery = getattr(config, "preemption_recovery", "recompute")
        self.hybrid_swap_overflow = getattr(config, "hybrid_swap_overflow", "recompute")
        self.swapping_out: deque[Sequence] = deque()
        self.swapped: deque[Sequence] = deque()
        self.restoring: deque[Sequence] = deque()
        self._swap_aborted: set[tuple[int, int]] = set()
        self._hybrid_swap_hooks: HybridSwapHooks | None = None
        self._hybrid_swap_fatal_error: HybridTransferQuarantined | None = None
        self.speculative = getattr(config, "speculative", False)
        self.speculative_method = getattr(config, "speculative_method", "ngram")
        self.num_speculative_tokens = getattr(config, "num_speculative_tokens", 4)
        self.eviction_enabled = getattr(config, "kv_eviction_min_retained_tokens", None) is not None
        self.eviction: PagedEvictionRunner | None = None
        self.stats = EvictionStats()
        self.kv_pressure_critical = False
        self.step_id = 0
        self.recent_preemptions: deque[PreemptionEvent] = deque()
        self.kv_eviction_high_watermark = getattr(config, "kv_eviction_high_watermark", 0.95)
        self.kv_eviction_low_watermark = getattr(config, "kv_eviction_low_watermark", 0.90)
        self.kv_eviction_preemption_window = getattr(config, "kv_eviction_preemption_window", 32)
        self.kv_eviction_preemption_threshold = getattr(config, "kv_eviction_preemption_threshold", 2)
        self._last_critical_step = -1
        # eagle3 的 draft 在 worker 侧算（需要目标前向的融合特征和一次 GPU 前向），
        # 调度器只预留槽位，因此这里不构造任何 CPU 提案器，也没有共享语料。
        ngram = self.speculative and self.speculative_method == "ngram"
        self.proposer = (
            NgramProposer(config.num_speculative_tokens, config.ngram_max, config.ngram_min) if ngram else None
        )
        # 跨序列共享的 draft 语料：自身历史没有重复时的兜底来源（如公共 system
        # prompt、代码套路在别的并发请求里已经出现过）。同进程内共享，随 decode
        # 提交增量更新。
        self.corpus = (
            SharedNgramCorpus(
                config.num_speculative_tokens,
                config.ngram_max,
                config.ngram_min,
                max_entries=getattr(config, "ngram_corpus_max_entries", 65536),
            )
            if ngram
            else None
        )
        # 本步进入 FINISHED / 被 abort / 被 preempt 的 seq_id。worker 侧的 eagle3
        # draft 状态只能由这里显式驱动回收，见 Eagle3Proposer.release 的 docstring。
        self.dead_seq_ids: list[int] = []
        # 组合 decode step 的 boundary 起点；postprocess 用它证明最终提交未跨 closure。
        self._eviction_step_starts: dict[int, int] = {}

    def set_eviction_runner(self, runner: PagedEvictionRunner) -> None:
        """绑定 active reclaim 执行器；CRITICAL 判定仍完全由 scheduler 持有。"""
        if not self.eviction_enabled:
            raise ValueError("未配置 kv_eviction_min_retained_tokens，不能绑定 active KV eviction")
        if runner.block_manager is not self.block_manager:
            raise ValueError("active KV eviction 必须与 scheduler 共享同一个 BlockManager")
        if runner.stats is not self.stats:
            raise ValueError("active KV eviction 必须与 scheduler 共享同一个 EvictionStats")
        self.eviction = runner

    def clear_kv_pressure_history(self) -> None:
        """清除上一轮 workload 的 CRITICAL 资格，保留累计统计。"""
        self.kv_pressure_critical = False
        self.recent_preemptions.clear()
        self._last_critical_step = -1

    def _update_pressure_state(self) -> None:
        """按真实 KV pool utilization 与近期 preemption 更新二态滞回机。"""
        utilization = self.block_manager.kv_utilization
        self.stats.max_kv_utilization = max(self.stats.max_kv_utilization, utilization)
        oldest_step = self.step_id - self.kv_eviction_preemption_window
        while self.recent_preemptions and self.recent_preemptions[0].step < oldest_step:
            self.recent_preemptions.popleft()

        if self.kv_pressure_critical:
            if utilization <= self.kv_eviction_low_watermark:
                self.kv_pressure_critical = False
        elif (
            self.eviction is not None
            and utilization >= self.kv_eviction_high_watermark
            and len(self.recent_preemptions) >= self.kv_eviction_preemption_threshold
        ):
            self.kv_pressure_critical = True
            self.stats.critical_entries += 1

        if self.kv_pressure_critical and self._last_critical_step != self.step_id:
            self.stats.critical_steps += 1
            self._last_critical_step = self.step_id

    def is_finished(self):
        return not self.waiting and not self.running and not self.swapping_out and not self.swapped and not self.restoring

    def set_hybrid_swap_hooks(self, hooks: HybridSwapHooks) -> None:
        """绑定唯一可持有 CUDA tensor/stream 的 ModelRunner owner。"""
        if self.preemption_recovery != "hybrid_swap":
            raise ValueError("recompute 配置不能绑定 hybrid swap hooks")
        self._hybrid_swap_hooks = hooks

    def add(self, seq: Sequence):
        self.waiting.append(seq)

    def abort(self, seq_id: int) -> bool:
        # 只允许在两次 step 之间调用（引擎线程），与调度中的批次无竞争。
        # waiting 中 chunked prefill 中途的序列也可能持块，统一 deallocate（空 block_table 无害）
        for q in (self.waiting, self.running):
            for seq in q:
                if seq.seq_id == seq_id:
                    q.remove(seq)
                    self.block_manager.deallocate(seq)
                    self._drop_hybrid_checkpoint(seq)
                    self.dead_seq_ids.append(seq.seq_id)
                    seq.status = SequenceStatus.FINISHED
                    return True
        for q in (self.swapping_out, self.restoring):
            for seq in q:
                if seq.seq_id == seq_id:
                    # In-flight CUDA copy still reads/writes this lease.  Completion polling
                    # performs the actual release, so abort cannot expose it for reuse early.
                    seq.status = SequenceStatus.FINISHED
                    self._swap_aborted.add((seq.seq_id, seq.swap_generation))
                    return True
        for seq in list(self.swapped):
            if seq.seq_id == seq_id:
                self.swapped.remove(seq)
                assert self._hybrid_swap_hooks is not None
                self._hybrid_swap_hooks.discard_hybrid_checkpoint(seq)
                self.dead_seq_ids.append(seq.seq_id)
                seq.status = SequenceStatus.FINISHED
                return True
        return False

    def schedule(self) -> tuple[list[Sequence], bool]:
        """构造下一批序列，并返回批次中是否包含 prefill 工作。

        返回的序列已完成 block 分配及 ``num_scheduled_tokens`` 设置；若内存
        不足，调度器会从队尾抢占较新的 running 序列以释放 blocks。
        """
        self.step_id += 1
        if self._hybrid_swap_fatal_error is not None:
            raise RuntimeError("hybrid swap CUDA stream 已隔离，engine 不能继续调度") from self._hybrid_swap_fatal_error
        self.poll_hybrid_transfers()
        self._start_one_hybrid_restore()
        self._update_pressure_state()
        scheduled_seqs = []
        num_batched_tokens = 0
        num_prefill_seqs = 0

        # ---- decode 优先：保证 running 序列本步一定前进 ----
        decoded = []
        while (
            self.running
            and len(scheduled_seqs) < self.max_num_seqs
            and num_batched_tokens < self.max_num_batched_tokens
        ):
            seq = self.running.popleft()
            while not self.block_manager.can_append(seq):
                self._update_pressure_state()
                if self.kv_pressure_critical and self.eviction is not None:
                    # ``decoded`` 已从 running 暂时弹出，但仍是 active request；全局
                    # reclaim 必须把它们也纳入候选，不能让队列遍历位置改变 victim 集合。
                    freed = self.eviction.reclaim_one_page([*decoded, *self.running, seq])
                    if freed > 0:
                        self.stats.preemptions_avoided += 1
                        self._update_pressure_state()
                        continue
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    seq = None
                    break
            if seq is None:
                continue
            seq.is_prefill = False
            draft_limit = self.num_speculative_tokens
            if self.speculative and self.eviction_enabled:
                self._eviction_step_starts[seq.seq_id] = seq.retained_tokens
                draft_limit = max_speculative_drafts_before_eviction_boundary(
                    seq.retained_tokens, self.block_size, self.num_speculative_tokens
                )
            if self.speculative and self.speculative_method == "eagle3":
                # 只预留长度；真实 draft 由 ModelRunner 在目标前向前回填。
                if not seq.speculation_disabled and draft_limit > 0:
                    seq.reserve_draft_slots(draft_limit)
                    if not self.block_manager.can_append(seq):  # draft 需要的块不够
                        seq.drop_drafts()
            elif self.speculative and draft_limit > 0:
                draft = self.proposer.propose(seq.token_ids)
                if not draft:
                    draft = self.corpus.lookup(seq.token_ids)  # 自身无重复，退而找共享语料
                draft = draft[:draft_limit]
                if draft:
                    seq.stage_drafts(draft)
                    if not self.block_manager.can_append(seq):  # draft 需要的块不够
                        seq.drop_drafts()
            seq.num_scheduled_tokens = 1 + len(seq.draft_tokens)
            self.block_manager.may_append(seq)
            num_batched_tokens += seq.num_scheduled_tokens
            scheduled_seqs.append(seq)
            decoded.append(seq)
        # 成功调度的 decode 序列放回 running 头部，保持 FIFO 与在跑状态
        self.running.extendleft(reversed(decoded))

        # ---- 用剩余 budget 排 prefill（chunked）：不早退，与 decode 同批 ----
        while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
            if self.preemption_recovery == "hybrid_swap" and (self.swapped or self.restoring):
                # FIFO restore 尚未取得/写完 destination 时不接纳新请求，否则它可抢走
                # 刚释放的 KV/GDN capacity，使最老 checkpoint 永久无法恢复。
                break
            seq = self.waiting[0]
            remaining = self.max_num_batched_tokens - num_batched_tokens
            if remaining == 0:
                break
            if not seq.block_table:
                num_cached_blocks = self.block_manager.can_allocate(seq)
                if num_cached_blocks == -1:
                    break
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            # 只允许本步「首个」prefill seq 分块，其余需完整放下，避免碎片
            if remaining < num_tokens and num_prefill_seqs > 0:
                break
            if not seq.block_table:
                self.block_manager.allocate(seq, num_cached_blocks)
                if self.speculative and self.speculative_method == "eagle3" and num_cached_blocks > 0:
                    # 被前缀缓存命中的位置不会进入本次前向，它们的融合特征因此
                    # 不存在，draft KV 会缺一段历史。按 Stage B 设计 §4.5 取
                    # "显式禁用该序列的投机"，不拿残缺历史继续投机。
                    seq.speculation_disabled = True
                    logger.info(
                        "seq %d 命中 %d 个前缀 block，本序列禁用 EAGLE-3 投机",
                        seq.seq_id,
                        num_cached_blocks,
                    )
            seq.num_scheduled_tokens = self._align_prefill_chunk(seq, min(num_tokens, remaining))
            num_batched_tokens += seq.num_scheduled_tokens
            completed = seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens
            if completed:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            scheduled_seqs.append(seq)
            num_prefill_seqs += 1
            if not completed:
                # 本 seq 仍是 waiting 队首，继续循环会在同一批里把它排第二次。原先靠
                # 「截断只发生在 remaining 耗尽时」隐式成立，检查点对齐会在预算充足时
                # 也截断，因此必须显式收尾。代价是本步剩余 budget 空着，下一步补上。
                break

        # 预留必须晚于全部 allocate：命中槽位在 allocate 里被钉住，之后淘汰才不会
        # 挑中本步正要载入的那一份。
        for seq in scheduled_seqs:
            self._reserve_hybrid_checkpoint(seq)

        self._update_pressure_state()
        if not scheduled_seqs and (self.swapping_out or self.swapped or self.restoring):
            return [], False
        assert scheduled_seqs
        return scheduled_seqs, num_prefill_seqs > 0

    def _align_prefill_chunk(self, seq: Sequence, num_tokens: int) -> int:
        """把 prefill chunk 截断到下一个 GDN 检查点位置，使状态落在可寻址边界上。

        GDN state 只在一次前向结束时才是「到某个 token 为止」的完整快照，中途取不到。
        不做这个截断，chunk 末尾几乎不会正好落在想要的位置上，检查点目录就永远填不满，
        前缀缓存对 linear-attention 层等于没开。这与上游 vLLM 的 block-aligned
        scheduling 是同一个手段，代价是长 prompt 多几次前向；attention 侧多出的那几次
        读的是已写入的分页 KV，走既有 chunked prefill 路径。

        停靠点有两类，缺一不可：

        - **固定 interval**：无条件覆盖，第一条请求就能播种，没有检测延迟；
        - **KV 前缀边界**：本请求可复用的已缓存内容到此为止的位置。固定 interval 的
          位置由几何决定，共享前缀短于 interval 时前缀里一个检查点都没有，复用直接
          归零（vLLM issue #45238 的失败模式）。这个边界由 workload 决定，正好补上
          这一段。

        这个边界**不是内容分叉点**：`can_allocate` 的链式哈希匹配停在那里可能因为真
        分叉、该块已被淘汰或从未播种，三者分辨不出来。但作为停靠点三种原因都成立，
        因为这一段接下来由本请求自己 prefill 并注册 KV 块，前向后该位置必有完整 KV
        前缀。真正的 content divergence boundary 需要请求级标签，此处拿不到。
        """
        index = self.hybrid_state_index
        if index is None or num_tokens <= 0:
            return num_tokens
        boundary = (seq.num_cached_tokens // index.interval + 1) * index.interval
        frontier = seq.hybrid_state_kv_frontier_tokens
        if frontier > seq.num_cached_tokens:
            # 内容驱动放置：前缀边界通常不在 interval 的整数倍上，必须单独当作一个
            # 停靠点。取二者中更近的那个，保证每个想要的位置都被精确落到。
            boundary = min(boundary, frontier)
        return min(num_tokens, boundary - seq.num_cached_tokens)

    def _reserve_hybrid_checkpoint(self, seq: Sequence) -> None:
        """本步末尾正好落在检查点边界时预留一个写回槽位；预留失败只是没缓存成。"""
        index = self.hybrid_state_index
        if index is None or seq.eviction_dirty:
            return
        if seq.draft_tokens:
            # 前向覆盖的是全部 draft，真正提交的只有被接受的前缀；两者不一致时槽位里
            # 的 state 不对应任何已提交前缀。投机与 hybrid 目前互斥（见 Config），
            # 这里显式拒绝而不是赌接受长度，避免将来放开时静默发布错内容。
            return
        boundary = seq.num_cached_tokens + seq.num_scheduled_tokens
        if boundary == 0:
            return
        at_frontier = boundary == seq.hybrid_state_kv_frontier_tokens
        if boundary % index.interval and not at_frontier:
            return
        slot = index.reserve()
        if slot == -1:
            return
        seq.hybrid_state_save_slot = slot
        if at_frontier and boundary % index.interval:
            # 只统计「不在间隔网格上、纯粹因 KV 前缀边界才存在」的检查点，否则两类
            # 停靠点重合时会把间隔覆盖的功劳记到内容驱动放置头上。
            index.stats.kv_frontier_reserved += 1

    def _settle_hybrid_checkpoint(self, seq: Sequence) -> None:
        """前向已完成：归还命中 pin，并按本步真实边界发布或放弃写回槽位。

        必须在 ``hash_blocks`` 之后、``num_cached_tokens`` 推进之前调用——发布用的
        身份是本步刚注册的那个块的链式哈希。
        """
        index = self.hybrid_state_index
        if index is None:
            return
        if seq.hybrid_state_load_slot != -1:
            index.release(seq.hybrid_state_load_slot)
            seq.hybrid_state_load_slot = -1
        slot = seq.hybrid_state_save_slot
        if slot == -1:
            return
        seq.hybrid_state_save_slot = -1
        content_hash = self.block_manager.hybrid_checkpoint_hash(seq, seq.num_cached_tokens + seq.num_scheduled_tokens)
        if content_hash == -1:
            index.abort(slot)
        else:
            index.publish(slot, content_hash)

    def _drop_hybrid_checkpoint(self, seq: Sequence) -> None:
        """请求在本步前向之外离场：无条件归还它占住的检查点槽位。"""
        index = self.hybrid_state_index
        if index is None:
            return
        if seq.hybrid_state_load_slot != -1:
            index.release(seq.hybrid_state_load_slot)
            seq.hybrid_state_load_slot = -1
        if seq.hybrid_state_save_slot != -1:
            index.abort(seq.hybrid_state_save_slot)
            seq.hybrid_state_save_slot = -1
        # 块表已归还，旧的前缀边界不再对应任何缓存内容；重新入场时由 can_allocate 重测。
        seq.hybrid_state_kv_frontier_tokens = -1

    def preempt(self, seq: Sequence):
        """按显式配置走 recompute baseline 或完整 hybrid-state swap。"""
        if self.preemption_recovery == "hybrid_swap":
            self.preempt_hybrid_swap(seq)
        else:
            self.preempt_recompute(seq)

    def preempt_recompute(self, seq: Sequence) -> None:
        """释放 KV/GDN state 并把请求放回 waiting 队首重新 prefill。"""
        recompute_tokens = seq.num_cached_tokens
        self.recent_preemptions.append(PreemptionEvent(self.step_id, recompute_tokens))
        self.stats.preemptions += 1
        self.stats.recomputed_prefill_tokens += recompute_tokens
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        seq.swap_num_blocks = 0
        self.block_manager.deallocate(seq)
        # KV 与 GDN state 一起作废，命中/写回槽位都不再对应本序列的任何前缀。
        self._drop_hybrid_checkpoint(seq)
        # 目标 KV 已作废、序列将重新 prefill，draft 侧的 KV 与位置一并失效。
        self.dead_seq_ids.append(seq.seq_id)
        seq.drop_drafts()
        self.waiting.appendleft(seq)

    def preempt_hybrid_swap(self, seq: Sequence) -> None:
        """冻结一个完整 KV+GDN checkpoint；D2H 前绝不归还 source resource。"""
        if self._hybrid_swap_hooks is None:
            raise RuntimeError("hybrid_swap 已启用但没有 ModelRunner transfer hooks")
        if seq.draft_tokens:
            raise RuntimeError("hybrid_swap 不支持带未决 draft 的 sequence")
        if not seq.block_table:
            raise RuntimeError("hybrid_swap 需要已分配的 KV block table")
        if any(self.block_manager.blocks[block_id].ref_count != 1 for block_id in seq.block_table):
            raise RuntimeError("hybrid_swap 只支持 ref_count == 1 的独占 KV blocks")
        seq.begin_hybrid_swap()
        try:
            self._hybrid_swap_hooks.start_hybrid_swap_out(seq)
        except HybridSwapCapacityError:
            if self.hybrid_swap_overflow == "recompute":
                self.stats.swap_overflow_recompute += 1
                self.preempt_recompute(seq)
                return
            raise
        seq.status = SequenceStatus.SWAPPING_OUT
        self.swapping_out.append(seq)
        self.stats.swap_preemptions += 1

    def _fail_hybrid_transfer(self, seq: Sequence, queue: deque[Sequence]) -> None:
        """在失败 copy 已停止后回收该 generation 的全部 GPU/host ownership。"""
        queue.remove(seq)
        self.block_manager.deallocate(seq)
        try:
            assert self._hybrid_swap_hooks is not None
            self._hybrid_swap_hooks.discard_failed_hybrid_checkpoint(seq)
        finally:
            self._swap_aborted.discard((seq.seq_id, seq.swap_generation))
            seq.status = SequenceStatus.FINISHED
            self.dead_seq_ids.append(seq.seq_id)

    def poll_hybrid_transfers(self) -> None:
        """Commit transfer completion at scheduler boundaries, never in a CUDA callback."""
        if self.preemption_recovery != "hybrid_swap":
            return
        assert self._hybrid_swap_hooks is not None
        for seq in list(self.swapping_out):
            try:
                done = self._hybrid_swap_hooks.poll_hybrid_swap_out(seq)
            except HybridTransferQuarantined as error:
                self.stats.swap_failures += 1
                self._hybrid_swap_fatal_error = error
                raise
            except RuntimeError:
                self.stats.swap_failures += 1
                self._fail_hybrid_transfer(seq, self.swapping_out)
                raise
            if not done:
                continue
            released_blocks = self.block_manager.release_for_swap(seq)
            try:
                self._hybrid_swap_hooks.release_hybrid_swap_source(seq)
            except RuntimeError:
                self.block_manager.restore_swap_source_ownership(seq, released_blocks)
                self.stats.swap_failures += 1
                self._fail_hybrid_transfer(seq, self.swapping_out)
                raise
            self.swapping_out.remove(seq)
            key = (seq.seq_id, seq.swap_generation)
            if key in self._swap_aborted:
                self._swap_aborted.remove(key)
                self._hybrid_swap_hooks.discard_hybrid_checkpoint(seq)
                self.dead_seq_ids.append(seq.seq_id)
                continue
            seq.status = SequenceStatus.SWAPPED
            self.swapped.append(seq)
            self.stats.swapped_requests_peak = max(self.stats.swapped_requests_peak, len(self.swapped))

        for seq in list(self.restoring):
            try:
                done = self._hybrid_swap_hooks.poll_hybrid_restore(seq)
            except HybridTransferQuarantined as error:
                self.stats.swap_failures += 1
                self._hybrid_swap_fatal_error = error
                raise
            except RuntimeError:
                self.stats.swap_failures += 1
                self._fail_hybrid_transfer(seq, self.restoring)
                raise
            if not done:
                continue
            self.restoring.remove(seq)
            key = (seq.seq_id, seq.swap_generation)
            if key in self._swap_aborted:
                self._swap_aborted.remove(key)
                self.block_manager.deallocate(seq)
                self._hybrid_swap_hooks.discard_hybrid_checkpoint(seq)
                self.dead_seq_ids.append(seq.seq_id)
                continue
            # An explicit wait_event retains the stream dependency even if a future
            # implementation polls readiness from a different host thread.
            self._hybrid_swap_hooks.finish_hybrid_restore(seq)
            seq.swap_num_blocks = 0
            if seq.num_cached_tokens < seq.num_prompt_tokens:
                # 只有未缓存 prompt suffix 才是 chunked prefill。完整 prefill 刚产出首个
                # token 时 is_prefill 仍可能滞后为 True，按该标志恢复会跳过新页分配。
                seq.is_prefill = True
                seq.status = SequenceStatus.WAITING
                self.waiting.appendleft(seq)
            else:
                seq.is_prefill = False
                seq.status = SequenceStatus.RUNNING
                self.running.append(seq)

    def _start_one_hybrid_restore(self) -> None:
        if self.preemption_recovery != "hybrid_swap" or not self.swapped:
            return
        assert self._hybrid_swap_hooks is not None
        seq = self.swapped[0]
        # 为现有 decode 和 restored request 的未缓存逻辑尾 token 留页；否则 FIFO restore
        # 会吃光刚释放的 pool，让两个 boundary request 在 swap/restore 间永久乒乓。
        running_headroom = sum(max(0, running.num_blocks - len(running.block_table)) for running in self.running)
        restored_headroom = max(0, seq.num_blocks - seq.swap_num_blocks)
        required_free = seq.swap_num_blocks + restored_headroom + running_headroom
        if len(self.block_manager.free_block_ids) < required_free:
            return
        self.block_manager.allocate_for_swap_restore(seq, seq.swap_num_blocks)
        try:
            self._hybrid_swap_hooks.start_hybrid_restore(seq)
        except Exception:
            self.block_manager.deallocate(seq)
            raise
        self.swapped.popleft()
        seq.status = SequenceStatus.RESTORING
        self.restoring.append(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
        """提交普通解码结果并同步缓存进度、停止状态与 block 引用。"""
        for seq, token_id in zip(seqs, token_ids):
            self.block_manager.hash_blocks(seq)
            self._settle_hybrid_checkpoint(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            if is_prefill and seq.num_cached_tokens < seq.num_tokens:
                continue
            seq.append_token(token_id)
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                self._finish(seq)

    def postprocess_speculative(self, seqs: list[Sequence], accepted_lists: list[list[int]]) -> None:
        """提交投机验证结果并维护 block-boundary 与开放尾块边界。"""
        for seq, accepted in zip(seqs, accepted_lists):
            query_rows = seq.num_scheduled_tokens
            if seq.is_prefill:
                # prefill 段的 query 都是真实 prompt token，不按 verify 返回长度裁剪。
                self.block_manager.hash_blocks(seq)
                self._settle_hybrid_checkpoint(seq)
                seq.num_cached_tokens += query_rows
                seq.num_scheduled_tokens = 0
                if accepted:
                    seq.append_token(accepted[0])
                    self._check_finish(seq, accepted[0])
            else:
                # decode 段：EOS/max_tokens 二次截断后才是逻辑接受前缀。
                # 接受长度小于前向长度时槽位内容不对应已提交前缀，本步不发布检查点。
                self._drop_hybrid_checkpoint(seq)
                accepted = self._truncate_on_stop(seq, accepted)
                seq.commit_verified(accepted)
                if self.corpus is not None:  # eagle3 模式没有共享语料
                    self.corpus.record(seq.token_ids)  # 喂给共享语料，供其它序列复用
                if seq.is_finished:
                    seq.num_scheduled_tokens = 0
                else:
                    seq.num_scheduled_tokens = len(accepted)
                    self.block_manager.hash_blocks(seq)
                    seq.num_cached_tokens += seq.num_scheduled_tokens
                    seq.num_scheduled_tokens = 0
            start_retained = self._eviction_step_starts.pop(seq.seq_id, None)
            if start_retained is not None and not seq.is_finished:
                distance = self.block_size - start_retained % self.block_size
                assert seq.retained_tokens <= start_retained + distance, (
                    f"seq {seq.seq_id} speculative step 从 retained={start_retained} "
                    f"跨过 eviction closure 到 {seq.retained_tokens}"
                )
            if self.eviction_enabled and not seq.is_finished:
                # active 序列始终有一个尚未写 KV 的逻辑尾 token；它恰好开启新块时，
                # scheduler 可等到下一步再分配该块，也可能因本步 staged draft 已提前
                # 分配。两种都合法，但表不能漏掉已缓存行，也不能保留逻辑尾之外的
                # speculative-only phantom block。
                retained_cached = seq.num_cached_tokens - seq.num_evicted_tokens
                cached_blocks = (retained_cached + self.block_size - 1) // self.block_size
                assert cached_blocks <= len(seq.block_table) <= seq.num_blocks, (
                    f"seq {seq.seq_id} block_table={len(seq.block_table)} 不在 "
                    f"cached_blocks={cached_blocks}..num_blocks={seq.num_blocks}"
                )

    def _truncate_on_stop(self, seq: Sequence, accepted: list[int]) -> list[int]:
        # 在接受区间内逐 token 判 EOS / max_tokens，命中即截断并 FINISH。
        base = (seq.num_tokens - len(seq.draft_tokens)) - seq.num_prompt_tokens  # 本步前已有的完成数
        result = []
        for tok in accepted:
            result.append(tok)
            hit_eos = (not seq.ignore_eos) and tok == self.eos
            if hit_eos or base + len(result) >= seq.max_tokens:
                self._finish(seq)
                return result
        return result

    def _check_finish(self, seq: Sequence, token_id: int):
        if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
            self._finish(seq)

    def _finish(self, seq: Sequence):
        seq.status = SequenceStatus.FINISHED
        self.block_manager.deallocate(seq)
        self._drop_hybrid_checkpoint(seq)
        self.dead_seq_ids.append(seq.seq_id)
        self.running.remove(seq)

    def drain_dead_seq_ids(self) -> list[int]:
        """取走并清空本步累计的死亡 seq_id，交给 worker 释放 draft 状态。"""
        dead, self.dead_seq_ids = self.dead_seq_ids, []
        return dead
