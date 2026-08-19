import logging
from collections import deque
from dataclasses import dataclass

from myvllm.config import Config
from myvllm.engine.block_manager import BlockManager
from myvllm.engine.eviction import EvictionStats, PagedEvictionRunner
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
        self.block_manager = BlockManager(
            config.num_kvcache_blocks,
            config.kvcache_block_size,
            getattr(config, "prefix_cache_eviction_policy", "arc"),
        )
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()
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
        return not self.waiting and not self.running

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
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            num_batched_tokens += seq.num_scheduled_tokens
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            scheduled_seqs.append(seq)
            num_prefill_seqs += 1

        self._update_pressure_state()
        assert scheduled_seqs
        return scheduled_seqs, num_prefill_seqs > 0

    def preempt(self, seq: Sequence):
        """释放序列的 KV blocks，并把它放回 waiting 队首重新 prefill。"""
        recompute_tokens = seq.num_cached_tokens
        self.recent_preemptions.append(PreemptionEvent(self.step_id, recompute_tokens))
        self.stats.preemptions += 1
        self.stats.recomputed_prefill_tokens += recompute_tokens
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.block_manager.deallocate(seq)
        # 目标 KV 已作废、序列将重新 prefill，draft 侧的 KV 与位置一并失效。
        self.dead_seq_ids.append(seq.seq_id)
        seq.drop_drafts()
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
        """提交普通解码结果并同步缓存进度、停止状态与 block 引用。"""
        for seq, token_id in zip(seqs, token_ids):
            self.block_manager.hash_blocks(seq)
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
                seq.num_cached_tokens += query_rows
                seq.num_scheduled_tokens = 0
                if accepted:
                    seq.append_token(accepted[0])
                    self._check_finish(seq, accepted[0])
            else:
                # decode 段：EOS/max_tokens 二次截断后才是逻辑接受前缀。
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
        self.dead_seq_ids.append(seq.seq_id)
        self.running.remove(seq)

    def drain_dead_seq_ids(self) -> list[int]:
        """取走并清空本步累计的死亡 seq_id，交给 worker 释放 draft 状态。"""
        dead, self.dead_seq_ids = self.dead_seq_ids, []
        return dead
