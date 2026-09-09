import logging
from collections import deque
from dataclasses import dataclass
from typing import Protocol

from myvllm.config import Config
from myvllm.engine.hybrid.offload import HybridPrefixTransferQuarantined
from myvllm.engine.hybrid.prefix import (
    PLACEMENT_BACKFILL,
    GDNCheckpointManager,
    GPUCheckpointVictim,
    HostCheckpointHandle,
    HostCheckpointIndex,
    HybridStateIndex,
    is_hybrid_model,
)
from myvllm.engine.hybrid.state import host_checkpoint_capacity
from myvllm.engine.hybrid.swap import HybridSwapCapacityError, HybridTransferQuarantined
from myvllm.engine.kv.block_manager import BlockManager
from myvllm.engine.kv.eviction import EvictionStats, PagedEvictionRunner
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
    def start_hybrid_restore(self, seq: Sequence, h2d_blocks: list[bool]) -> None: ...
    def poll_hybrid_restore(self, seq: Sequence) -> bool: ...
    def finish_hybrid_restore(self, seq: Sequence) -> None: ...
    def discard_hybrid_checkpoint(self, seq: Sequence) -> None: ...
    def discard_failed_hybrid_checkpoint(self, seq: Sequence) -> None: ...


class HybridPrefixHooks(Protocol):
    """Scheduler 与 rank-0 CUDA transfer owner 之间的窄接口（GDN 检查点 CPU 层）。

    与 ``HybridSwapHooks`` 分开是因为两者搬的不是同一种东西：swap 绑定一个被冻结的
    请求，这里搬的是内容寻址、可被任意请求命中的前缀检查点。scheduler 只认 host
    槽位号，pinned 张量、stream 与 event 全在 runner 那边。
    """

    def prefix_capture_available(self) -> bool: ...
    def start_prefix_capture(self, seq_id: int, host_slot: int) -> bool: ...
    def poll_prefix_capture(self, host_slot: int) -> bool: ...
    def release_prefix_capture(self, host_slot: int) -> None: ...
    def prefix_staging_free(self) -> int: ...
    # GPU 检查点降级：快照在调用时入队 compute stream，完成与回收走 capture 的
    # poll_prefix_capture / release_prefix_capture（按 host 槽位寻址）。
    def start_prefix_demotion(self, checkpoint_slot: int, host_slot: int) -> bool: ...
    def prefix_restore_available(self) -> bool: ...
    # backfill_slot 为已 reserve 的 GPU 检查点槽，-1 表示不回填；回填拷贝排在完成事件之前。
    def start_prefix_restore(self, seq_id: int, host_slot: int, backfill_slot: int) -> bool: ...
    # 恢复必须按 (seq_id, host_slot) 寻址：一份 host 检查点可以同时被多个请求读，
    # 只按槽位号索引会让后来的那趟覆盖前一趟的 event。
    def poll_prefix_restore(self, seq_id: int, host_slot: int) -> bool: ...
    # 两步收尾拆开：排序在准入时就做（compute stream wait_event，不同步 CPU），
    # staging 与 host pin 要等 poll 确认 DMA 落地后才能归还。
    def order_prefix_restore_before_compute(self, seq_id: int, host_slot: int) -> None: ...
    def release_prefix_restore(self, seq_id: int, host_slot: int) -> None: ...
    def cancel_prefix_restore(self, seq_id: int, host_slot: int) -> None: ...


@dataclass
class PrefixRestoreLease:
    """一趟已在 GPU 侧排好序、但 staging 与 host pin 尚未归还的 H2D 恢复。

    请求本身已经回到普通的 waiting/running 生命周期，这里只跟资源走：请求提前结束
    或被 abort 都不影响归还时机——归还只看 DMA 是否落地。

    ``backfill_slot`` 是同一趟 DMA 顺带写入的 GPU 检查点槽（pending，pin 由租约持有）。
    内容来自按内容寻址的 host 检查点，请求 abort 不使它失效，因此落地后照常发布；
    只有传输本身终止且已确认停止时才 abort。
    """

    seq_id: int
    handle: HostCheckpointHandle
    num_blocks: int
    backfill_slot: int = -1
    # 准入时（此刻持有 KV 引用）冻结的链上哈希；发布时消费请求可能已结束、块表已清空。
    backfill_chain: tuple[int, ...] = ()


class Scheduler:
    """在 token budget 内协调 decode、chunked prefill 与 KV block 生命周期。

    每轮先保证已有 decode 请求前进，再用剩余 budget 接纳 waiting 请求。
    调度器是 ``Sequence`` 状态和 block 引用关系的唯一写入者；调用方必须在
    model step 完成后通过对应的 postprocess 方法提交结果。
    """

    def __init__(self, config: Config):
        # 所有字段直接从 config 读取，不在本类里重复 Config 的默认值——Config 是
        # 执行路径的唯一事实源（见 CLAUDE.md）。传非 Config 对象（测试桩）必须显式
        # 提供 Scheduler 会读到的全部字段，见 `tests/helpers/scheduler_config.py`。
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        enable_prefix_cache = config.enable_prefix_cache
        gpu_index = (
            HybridStateIndex(
                config.hybrid_state_cache_slots,
                config.hybrid_state_cache_interval,
                config.kvcache_block_size,
                config.hybrid_state_gpu_eviction_policy,
            )
            if enable_prefix_cache and is_hybrid_model(config.hf_config)
            else None
        )
        # host 内存容量
        host_bytes = config.hybrid_state_host_bytes
        host_index = (
            HostCheckpointIndex(
                host_checkpoint_capacity(config.hf_config, host_bytes, dtype=config.hybrid_state_checkpoint_dtype),
                config.hybrid_state_cache_interval,
                config.kvcache_block_size,
            )
            if gpu_index is not None and host_bytes
            else None
        )
        # 两层目录与「本步该在哪里停、停下之后发布什么」这套边界策略的所有者。
        # 纯 attention 模型恒为 None，所有 GDN 路径都不存在。搬运不归它——排队、
        # staging 与 CUDA event 仍在本类里，见 _start_host_capture / poll_*。
        self.gdn = (
            GDNCheckpointManager(
                gpu_index,
                host_index,
                config.kvcache_block_size,
                # 查找可见性与 reset 所有权是两件事：关掉可见性只是让 match 看不见
                # 它，目录本身仍归约束在 reset 时清空。混在一起会让对照组的 reset
                # 漏清 host 层，warmup 之后的写入成本随之消失。
                config.hybrid_state_host_lookup,
                config.hybrid_state_materialization,
            )
            if gpu_index is not None
            else None
        )
        self._hybrid_prefix_hooks: HybridPrefixHooks | None = None
        # host_slot -> content_hash：已排进 copy stream、尚未发布的 capture。
        self._host_captures: dict[int, int] = {}
        # 已排序、等 DMA 落地后归还 staging 与 host pin 的恢复；请求本身已在
        # waiting/running 里正常调度，不在这里。
        self.prefix_restore_leases: deque[PrefixRestoreLease] = deque()
        # 上一次 schedule 里有恢复因为拿不到资源而被推迟。周期性写入据此让位，
        # 否则连续的 CPU 直写与降级会把 H2D 饿死（staging 是有界的）。
        self._restore_deferred = False
        # 前缀传输的 fail-stop：隔离（不能确认 DMA 已停，相关存储保留到 teardown）与恢复
        # 失败（请求可能已按 event 顺序跑过前向、本轮 batch 可能已部分组装）都在此记下，
        # 此后引擎不得继续调度——与 hybrid swap 的 fatal 处理同一套原则。
        self._hybrid_prefix_fatal_error: BaseException | None = None
        # 对照臂：命中 CPU 检查点时 CPU 就地等 H2D 落地再排序。见 Config 注释。
        self.host_sync_restore = bool(config.hybrid_state_host_sync_restore)
        self.block_manager = BlockManager(
            config.num_kvcache_blocks,
            config.kvcache_block_size,
            config.prefix_cache_eviction_policy,
            enable_prefix_cache,
            self.gdn,
        )
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()
        self.preemption_recovery = config.preemption_recovery
        self.hybrid_swap_overflow = config.hybrid_swap_overflow
        self.preemption_watermark = config.preemption_watermark
        self.swapping_out: deque[Sequence] = deque()
        self.swapped: deque[Sequence] = deque()
        self.restoring: deque[Sequence] = deque()
        self._swap_aborted: set[tuple[int, int]] = set()
        self._hybrid_swap_hooks: HybridSwapHooks | None = None
        self._hybrid_swap_fatal_error: HybridTransferQuarantined | None = None
        self.speculative = config.speculative
        self.speculative_method = config.speculative_method
        self.num_speculative_tokens = config.num_speculative_tokens
        self.eviction_enabled = config.kv_eviction_min_retained_tokens is not None
        self.eviction: PagedEvictionRunner | None = None
        self.stats = EvictionStats()
        self.kv_pressure_critical = False
        self.step_id = 0
        self.recent_preemptions: deque[PreemptionEvent] = deque()
        self.kv_eviction_high_watermark = config.kv_eviction_high_watermark
        self.kv_eviction_low_watermark = config.kv_eviction_low_watermark
        self.kv_eviction_preemption_window = config.kv_eviction_preemption_window
        self.kv_eviction_preemption_threshold = config.kv_eviction_preemption_threshold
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
                max_entries=config.ngram_corpus_max_entries,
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

    @property
    def _holds_resources_outside_run_queues(self) -> bool:
        """是否还有持有资源、却不在 waiting/running 里的请求。

        in-flight 的 capture 与恢复 lease 都要算：请求走完不等于后台传输走完。提前宣告
        空闲，那份已经付过的 DMA 就再也没人 poll——capture 的 host 槽位永远停在
        CAPTURING，恢复的 staging 与 host pin 永远不归还。多转几步等它落地是有界的
        （一份 49.5 MiB 的传输）。

        ``swapping_out``/``restoring``/``prefix_restore_leases``/``_host_captures`` 是
        真正 in-flight 的传输；``swapped`` 不是——它是 D2H 已落地、稳定停靠在 host 的请求，
        没有 DMA 在跑，但同样持有 host 检查点资源、既不在 waiting 也不在 running。
        """
        return bool(
            self.swapping_out or self.swapped or self.restoring or self.prefix_restore_leases or self._host_captures
        )

    def is_finished(self):
        """引擎是否已无活可干。"""
        return not (self.waiting or self.running or self._holds_resources_outside_run_queues)

    @property
    def hybrid_state_index(self) -> HybridStateIndex | None:
        """GPU 层 GDN 检查点目录；所有权在 ``self.gdn``，这里只是只读观测入口。"""
        return None if self.gdn is None else self.gdn.gpu

    @property
    def hybrid_host_index(self) -> HostCheckpointIndex | None:
        """CPU 层 GDN 检查点目录；所有权在 ``self.gdn``，这里只是只读观测入口。"""
        return None if self.gdn is None else self.gdn.host

    def set_hybrid_swap_hooks(self, hooks: HybridSwapHooks) -> None:
        """绑定唯一可持有 CUDA tensor/stream 的 ModelRunner owner。"""
        if self.preemption_recovery != "hybrid_swap":
            raise ValueError("recompute 配置不能绑定 hybrid swap hooks")
        self._hybrid_swap_hooks = hooks

    def set_hybrid_prefix_hooks(self, hooks: HybridPrefixHooks) -> None:
        """绑定 GDN 检查点 CPU 层的传输执行者；只有 rank 0 拥有 pinned 存储。"""
        self._hybrid_prefix_hooks = hooks

    def add(self, seq: Sequence):
        self.waiting.append(seq)

    def abort(self, seq_id: int) -> bool:
        # 调用契约：外部取消只允许在两次 step 之间（引擎线程），与调度中的批次无竞争。
        # 唯一的内部例外是前缀恢复故障的清理：调用方已记下 fail-stop，当前 schedule 必定
        # 抛出、引擎不再继续执行，所以半组装的本轮 batch 不会被返回或复用。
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
        不足，调度器会从队尾抢占较新的 running 序列以释放 blocks。开启
        ``preemption_watermark`` 时，hybrid_swap 按下一步的确定需求提前一步换出，
        准入与换回为活动请求保留增长余量（见 ``_proactive_swap_out``、``_headroom``）。
        """
        self.step_id += 1
        if self._hybrid_swap_fatal_error is not None:
            raise RuntimeError("hybrid swap CUDA stream 已隔离，engine 不能继续调度") from self._hybrid_swap_fatal_error
        if self._hybrid_prefix_fatal_error is not None:
            raise RuntimeError(
                "GDN 检查点前缀传输失败，engine 不能继续调度"
            ) from self._hybrid_prefix_fatal_error
        self.poll_hybrid_transfers()
        self.poll_host_captures()
        self.poll_prefix_restores()
        # 每步重新评估：让位只持续到下一次调度真正接纳或放弃那个恢复为止。
        self._restore_deferred = False
        self._start_one_hybrid_restore()
        self._update_pressure_state()
        self._proactive_swap_out()
        scheduled_seqs = []
        num_batched_tokens = 0
        num_prefill_seqs = 0

        # ---- decode 优先：保证 running 序列本步一定前进 ----
        # 本步调度或让位给在途 swap-out 的 running 序列，按弹出顺序放回队头。
        kept = []
        reserved_swap_release = 0
        while (
            self.running
            and len(scheduled_seqs) < self.max_num_seqs
            and num_batched_tokens < self.max_num_batched_tokens
        ):
            seq = self.running.popleft()
            while not self.block_manager.can_append(seq):
                self._update_pressure_state()
                if self.kv_pressure_critical and self.eviction is not None:
                    # ``kept`` 已从 running 暂时弹出，但仍是 active request；全局
                    # reclaim 必须把它们也纳入候选，不能让队列遍历位置改变 victim 集合。
                    freed = self.eviction.reclaim_one_page([*kept, *self.running, seq])
                    if freed > 0:
                        self.stats.preemptions_avoided += 1
                        self._update_pressure_state()
                        continue
                # swap-out 只在 D2H 完成后的 poll 里归还块，本步 can_append 不会因此变真。
                # 已在途的换出足够覆盖本序列时就让它等一步，而不是再抢占一个受害者——释放
                # 马上就到，多抢的那个只是白付一次换出往返。低水位预检正常时会提前一步发起
                # 换出，这里是预测失准时的安全网。只用在途换出单独覆盖完整需求，不借当前
                # 空闲块：同一步的其他序列仍可能在本步把它们用掉。
                demand = self.block_manager.append_demand(seq)
                if demand <= self._swap_out_release_estimate() - reserved_swap_release:
                    reserved_swap_release += demand
                    self.stats.swap_release_waits += 1
                    kept.append(seq)
                    seq = None
                    break
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    seq = None
                    break
            if seq is None:
                continue
            seq.is_prefill = False
            self._stage_drafts(seq)
            seq.num_scheduled_tokens = 1 + len(seq.draft_tokens)
            self.block_manager.may_append(seq)
            num_batched_tokens += seq.num_scheduled_tokens
            scheduled_seqs.append(seq)
            kept.append(seq)
        # 成功调度与让位的 decode 序列放回 running 头部，保持 FIFO 与在跑状态
        self.running.extendleft(reversed(kept))

        # ---- 用剩余 budget 排 prefill（chunked）：不早退，与 decode 同批 ----
        # 停在 prompt 尾部的行留在 waiting 原位，游标越过它继续准入后面的请求；其余行
        # 要么收尾出队，要么结束本步准入，所以同一行不会在一步里被排两次。
        index = 0
        staging_waited_seq = None
        # 新接纳要领一个 GDN active slot，每接纳一条增量计数，不在循环里重扫 waiting。
        state_holders = self._active_state_holders()
        while index < len(self.waiting) and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.waiting[index]
            if self.preemption_recovery == "hybrid_swap" and (self.swapped or self.restoring) and not seq.block_table:
                # FIFO restore 尚未取得/写完 destination 时不接纳新请求，否则它可抢走
                # 刚释放的 KV/GDN capacity，使最老 checkpoint 永久无法恢复。已持有
                # block_table 的 chunked prefill 是已接纳的在途工作，拦它并不腾出
                # 容量，只会让异步恢复窗口没有任何可调度工作而空转；开启水位时它的增长
                # 余量由 _start_one_hybrid_restore 里的 _headroom 一并预留。
                break
            remaining = self.max_num_batched_tokens - num_batched_tokens
            if remaining == 0:
                break
            if not seq.block_table:
                reserve = self._headroom([seq])
                # 只算一次前缀哈希：余量判断与「是否只因余量而推迟」的统计共用这一份结果。
                num_cached_blocks, num_new_blocks = self.block_manager.allocation_plan(seq)
                free_blocks = len(self.block_manager.free_block_ids)
                if free_blocks < num_new_blocks + reserve:
                    if free_blocks >= num_new_blocks:
                        self.stats.headroom_deferrals += 1
                    break
                if state_holders >= self.max_num_seqs:
                    # GDN active pool 的容量就是 max_num_seqs，只看 batch 大小会超卖：分块 prefill
                    # 到一半的、D2H 落地前的换出者与换回中的请求都占着 slot 却不在 batch 里，
                    # 放进来就会在下一次前向撞上 pool 已满。
                    if seq.gdn.tier == "host" and num_cached_blocks > 0:
                        self._restore_deferred = True
                    break
                if seq.gdn.tier == "host" and num_cached_blocks > 0:
                    if staging_waited_seq is not seq and self._wait_for_prefix_staging():
                        # 等来的那趟恢复落地时会把回填发布进 GPU，本请求可能已能从 GPU 命中
                        # 同一前缀；沿用等待前的 host 命中会白走一趟 H2D。原位重新规划，
                        # 每个请求至多等一次。
                        staging_waited_seq = seq
                        continue
                    if not self._admit_prefix_restore(seq, num_cached_blocks):
                        break
                    state_holders += 1
                    # 已接纳：block_table 已绑好、num_cached_tokens 已提交，
                    # 本轮循环按普通 chunked prefill 排它。
                    continue
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            # 只允许本步「首个」prefill seq 分块，其余需完整放下，避免碎片
            if remaining < num_tokens and num_prefill_seqs > 0:
                break
            if not seq.block_table:
                self.block_manager.allocate(seq, num_cached_blocks)
                state_holders += 1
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
            chunk = min(num_tokens, remaining)
            # 停在可存 GDN 检查点的位置；策略见 ``GDNCheckpointManager.chunk_limit``。
            seq.num_scheduled_tokens = chunk if self.gdn is None else self.gdn.chunk_limit(seq, chunk)
            num_batched_tokens += seq.num_scheduled_tokens
            completed = seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens
            if completed:
                seq.status = SequenceStatus.RUNNING
                del self.waiting[index]
                self.running.append(seq)
            scheduled_seqs.append(seq)
            num_prefill_seqs += 1
            if self.gdn is None:
                if not completed:
                    # 没有检查点停靠时，截断只发生在预算耗尽处。
                    break
                continue
            if self.gdn.ends_prefill_admission(seq):
                # 间隔边界、KV frontier 的停靠或导出刻意串行 prefill（见 ends_prefill_admission）：
                # 本步准入到此为止。依据是计划本身，不看稍后的预留是否成功。
                break
            if not completed:
                # 停在 prompt 尾部：余下至多一块，留在原位下一步收尾，游标越过它。
                index += 1

        # 预留必须晚于全部 allocate：命中槽位在 allocate 里被钉住，之后淘汰才不会
        # 挑中本步正要载入的那一份。预留失败只是这一步没缓存成，不改变调度结果。
        # 被淘汰的条目在这里就决定是否降级：快照要排在本步前向的步末保存之前。
        if self.gdn is not None:
            for victim in self.gdn.reserve_step(scheduled_seqs, self.block_manager.preview_block_hash_at):
                self._demote_gpu_victim(victim)

        self._update_pressure_state()
        if not scheduled_seqs and (
            # 没有任何**可调度**工作时，空步永远是正确结果。本步开头的 poll 恰好完成
            # 最后一笔 in-flight 传输就会走到这里：引擎的循环条件是 is_finished()，而它在
            # poll 之前为 False，所以这条路径必然由真实调度入口走到，不是理论情形。
            not (self.waiting or self.running)
            or self._holds_resources_outside_run_queues
            # 队首请求命中了 CPU 检查点但本步拿不到传输资源，它被有意推迟而不是降级。
            or self._restore_deferred
        ):
            return [], False
        assert scheduled_seqs
        return scheduled_seqs, num_prefill_seqs > 0

    def _stage_drafts(self, seq: Sequence) -> None:
        """给一个 decode 序列挂上本步的 draft token；块不够就整体退回非投机。

        开启 eviction 时 draft 不能跨过 closure 边界，所以先按 ``retained_tokens``
        收紧长度，并记下起点，供 postprocess 反证最终提交没有跨界。
        """
        if not self.speculative:
            return
        draft_limit = self.num_speculative_tokens
        if self.eviction_enabled:
            self._eviction_step_starts[seq.seq_id] = seq.retained_tokens
            draft_limit = max_speculative_drafts_before_eviction_boundary(
                seq.retained_tokens, self.block_size, self.num_speculative_tokens
            )
        if draft_limit <= 0:
            return
        if self.speculative_method == "eagle3":
            # 只预留长度；真实 draft 由 ModelRunner 在目标前向前回填。
            if seq.speculation_disabled:
                return
            seq.reserve_draft_slots(draft_limit)
        else:
            draft = self.proposer.propose(seq.token_ids)
            if not draft:
                draft = self.corpus.lookup(seq.token_ids)  # 自身无重复，退而找共享语料
            draft = draft[:draft_limit]
            if not draft:
                return
            seq.stage_drafts(draft)
        if not self.block_manager.can_append(seq):  # draft 需要的块不够
            seq.drop_drafts()

    def _settle_hybrid_checkpoint(self, seq: Sequence) -> None:
        """前向已完成：结算 GPU 层的 pin 与写回槽位；GPU 存不下的语义点改写 CPU 层。

        必须在 ``hash_blocks`` 之后、``num_cached_tokens`` 推进之前调用——发布用的
        身份是本步刚注册的那个块的链式哈希。
        """
        if self.gdn is None:
            return
        content_hash = self.gdn.settle(seq, self.block_manager.block_hash_at, self.block_manager.chain_hashes)
        if content_hash != -1:
            # GPU 存下的边界不在这里写 CPU：等它被淘汰时由 _demote_gpu_victim 决定。
            # GPU 槽位全部钉住时则没有日后可降级的那一份，只能此刻从 active state 直写，
            # 否则 HBM 满会连带丢掉 CPU 层的覆盖。准入见 GDNCheckpointManager.host_admits。
            self._start_host_capture(seq, content_hash)

    def _start_host_capture(self, seq: Sequence, content_hash: int) -> None:
        """把这个边界的 GDN state 排进 CPU 缓存；容量不足只是本次不缓存。

        时机是「前向已结束、下一次前向之前」：此刻 active state 正好是这个边界的完整
        快照，而 ``hash_blocks`` 也已经把身份注册好。两个条件同时满足，去重因此是精确
        的，不需要在 schedule 时预测边界哈希——预测会多出一套与 ``hash_blocks`` 漂移
        的事实源。快照本身由 runner 在 compute stream 上定格（见
        ``hybrid_prefix_offload``），所以下一步前向覆盖 active state 也不影响这一份。
        """
        index = self.hybrid_host_index
        if index is None:
            return
        if self._restore_deferred:
            # 有请求正等着 H2D 却拿不到资源：写入是 best-effort，恢复不是——
            # 它已经持着 KV 引用和一个 pin，拖下去两边都亏。
            return
        if self._hybrid_prefix_hooks is None:
            raise RuntimeError("开启 CPU 检查点层必须先绑定 hybrid prefix transfer hooks")
        if not self.gdn.host_admits(seq):
            index.stats.skipped_not_admitted += 1
            return
        if not self._hybrid_prefix_hooks.prefix_capture_available():
            # **必须早于 reserve_capture**：后者在池满时会淘汰一份 READY checkpoint，
            # 而这次写入根本不会发生。先淘汰再放弃等于白丢一份已有覆盖，比「少缓存
            # 一次」严重得多。
            index.stats.skipped_no_staging += 1
            return
        host_slot = index.reserve_capture(content_hash)
        if host_slot == -1:
            return
        if not self._hybrid_prefix_hooks.start_prefix_capture(seq.seq_id, host_slot):
            # 没有空闲 staging 是正常策略分支，但槽位必须立刻还回去，
            # 否则目录里会留下一个永远等不到 D2H 的 CAPTURING 僵尸。
            index.abort(host_slot)
            return
        self._host_captures[host_slot] = content_hash

    def _admit_prefix_restore(self, seq: Sequence, num_cached_blocks: int) -> bool:
        """接纳一个命中 CPU 检查点的请求：领 KV 引用与 active slot，排一趟 H2D。

        拿不到传输资源时**原样推迟，不降级成更浅的命中**：降级会立刻把
        ``[C_gpu, C*)`` 重算掉，而那一段的 state 下一步就再也换不回来了。推迟只是
        多等一步，代价可逆。

        接纳成功即提交 ``num_cached_tokens``，请求留在 waiting 原位，**本步**就按普通
        prefill 排进 batch。H2D 与前向的先后由 CUDA event 在 GPU 侧表达
        （``order_prefix_restore_before_compute``），CPU 不等它落地：等到下一步再放行
        会把一趟 3–4 ms 的 DMA 量化成整整一个 engine step 的可见延迟。

        调用方已确认 GDN active pool 还有空位（``schedule`` 的准入循环统一把关）。
        """
        hooks = self._hybrid_prefix_hooks
        if hooks is None:
            raise RuntimeError("开启 CPU 检查点层必须先绑定 hybrid prefix transfer hooks")
        if not hooks.prefix_restore_available():
            self._restore_deferred = True
            return False
        self.block_manager.allocate(seq, num_cached_blocks)
        handle = seq.gdn.handle
        assert handle is not None, "host tier 命中必须在 allocate 里 pin 住 handle"
        # 晚于 allocate：本步已接纳请求的 GPU 命中槽此时都已 pin，回填淘汰不会挑中它们。
        # 链在此刻冻结：allocate 刚绑好命中的块，块表此后可能随请求结束清空。
        backfill_chain = self.block_manager.chain_hashes(seq, num_cached_blocks * self.block_size)
        # 若回填淘汰出需要降级的 victim，快照在这里入队，早于下面 start_prefix_restore 里
        # copy stream 等待的 compute 事件，回填写入因此不会抢在快照之前。
        backfill_slot = self._reserve_prefix_backfill(handle.content_hash)
        if not hooks.start_prefix_restore(seq.seq_id, handle.slot, backfill_slot):
            # 资源在两次调用之间被抢走：完整回滚，绝不留下半份准入状态。
            # 此时还没有任何拷贝入队，回填槽可以立即放弃。
            self._abort_prefix_backfill(backfill_slot)
            self.block_manager.deallocate(seq)
            self.hybrid_host_index.release(handle)
            seq.gdn.release_host()
            self._restore_deferred = True
            return False
        self.hybrid_host_index.stats.admitted += 1
        if self.host_sync_restore:
            # 对照臂：就地忙等 H2D 落地再排序。**阻塞调度线程正是这条路径的全部
            # 意义**——它测的就是「CPU 等这一趟 DMA」值多少。
            while not hooks.poll_prefix_restore(seq.seq_id, handle.slot):
                pass
        try:
            hooks.order_prefix_restore_before_compute(seq.seq_id, handle.slot)
        except RuntimeError as error:
            # 入队阶段就失败：还没有任何东西提交，完整回滚后 fail-stop。本轮 batch 可能已
            # 部分组装，所以 fatal 先于回滚记下——回滚本身再失败也不会丢掉故障状态。
            self._hybrid_prefix_fatal_error = error
            self.hybrid_host_index.stats.transfer_failures += 1
            self._cancel_prefix_restore(seq, backfill_slot)
            self.block_manager.deallocate(seq)
            # 前面可能有停在 prompt 尾部、留在 waiting 里的行，本请求不一定是队首。
            self.waiting.remove(seq)
            self.dead_seq_ids.append(seq.seq_id)
            seq.status = SequenceStatus.FINISHED
            raise
        # 此刻兑现：compute stream 已排在 H2D 之后，这一段前缀对前向而言已经就位。
        # release_host 交还的边界正是可以跳过前向的那段。
        seq.num_cached_tokens = seq.gdn.release_host()
        self.prefix_restore_leases.append(
            PrefixRestoreLease(
                seq.seq_id, handle, seq.num_cached_tokens // self.block_size, backfill_slot, backfill_chain
            )
        )
        if self.host_sync_restore:
            # 传输已经落地，资源没有理由再压一步。
            self.poll_prefix_restores()
        return True

    def _wait_for_prefix_staging(self) -> bool:
        """staging 已耗尽且有在途恢复时，忙等最老一趟落地，返回是否等过。

        等待有界（一趟 DMA），好过把请求推到下一步——否则 staging 份数就成了每步准入
        上限，多出来的请求整整晚一步。调度侧 active pool 已满时准入循环不会走到这里。
        只看 staging：落地的恢复只交还 staging（``release_prefix_restore``），缺的若是
        transfer 层的 active slot，等多久都换不来，其余资源仍由 ``_admit_prefix_restore``
        完整检查。staging 与 active slot 同时不足时这一趟仍可能白等，调用方的
        「每请求至多等一次」把它限在一趟。
        """
        hooks = self._hybrid_prefix_hooks
        if hooks is None or not self.prefix_restore_leases or hooks.prefix_staging_free() > 0:
            return False
        self.poll_prefix_restores(wait_oldest=True)
        self.hybrid_host_index.stats.lease_waits += 1
        return True

    def _reserve_prefix_backfill(self, content_hash: int) -> int:
        """为 host 命中预留 GPU 回填槽；失败只是不回填，恢复照常（缓存写入不阻塞请求）。"""
        result = self.gdn.gpu.admit(content_hash, PLACEMENT_BACKFILL)
        stats = self.hybrid_host_index.stats
        if result.slot == -1:
            stats.backfill_skipped += 1
        else:
            stats.backfill_reserved += 1
        if result.victim is not None:
            # 紧随其后的恢复还要一份 staging：恢复优先于降级。
            self._demote_gpu_victim(result.victim, keep_staging=1)
        return result.slot

    def _demote_gpu_victim(self, victim: GPUCheckpointVictim, keep_staging: int = 0) -> None:
        """把刚被 GPU 淘汰、仍有价值的检查点降级到 CPU 层；任何条件不满足都只是丢弃。

        必须在该槽的新写入入队之前调用（见 ``start_prefix_demotion``）。发布走
        ``poll_host_captures``：D2H 落地前两层都不可命中它。
        """
        index = self.hybrid_host_index
        if index is None:
            return
        stats = index.stats
        if not victim.worth_keeping:
            stats.demote_skipped_not_worth += 1
            return
        if index.contains(victim.content_hash):
            stats.demote_skipped_host_has += 1
            return
        if not self.block_manager.chain_resident(victim.chain):
            stats.demote_skipped_unreachable += 1
            return
        hooks = self._hybrid_prefix_hooks
        if hooks is None:
            raise RuntimeError("开启 CPU 检查点层必须先绑定 hybrid prefix transfer hooks")
        # 已有请求等着 H2D 时不抢 staging（与 _start_host_capture 的让位规则一致）。
        # 先于 reserve_capture 判断：后者池满时会淘汰一份 READY 检查点。
        if self._restore_deferred or hooks.prefix_staging_free() <= keep_staging:
            stats.demote_skipped_no_staging += 1
            return
        host_slot = index.reserve_capture(victim.content_hash)
        if host_slot == -1:
            stats.demote_skipped_host_full += 1
            return
        if not hooks.start_prefix_demotion(victim.slot, host_slot):
            index.abort(host_slot)
            stats.demote_skipped_no_staging += 1
            return
        self._host_captures[host_slot] = victim.content_hash
        stats.demoted += 1

    def _abort_prefix_backfill(self, backfill_slot: int) -> None:
        """放弃回填槽；调用方必须已确认没有拷贝会再写它。"""
        if backfill_slot == -1:
            return
        self.gdn.gpu.abort(backfill_slot)
        self.hybrid_host_index.stats.backfill_aborted += 1

    def _active_state_holders(self) -> int:
        """当前可能持有 GDN active slot 的请求数。

        在跑的、以及分块 prefill 到一半仍留在 waiting 里的都算（后者已经跑过至少
        一次前向或刚被 host 恢复接纳，slot 已经分出去了）。换出中的请求在 D2H 落地前
        仍占 source slot，换回中的已 reserve 好 destination slot，两者也要算，否则新请求
        准入与 FIFO 换回会把 active pool 超卖。``swapped`` 不算：它的 slot 已归还。
        """
        return (
            len(self.running)
            + sum(1 for seq in self.waiting if seq.block_table)
            + len(self.swapping_out)
            + len(self.restoring)
        )

    def poll_prefix_restores(self, wait_oldest: bool = False) -> None:
        """归还 DMA 已落地的恢复 lease：staging 与 host pin，并在此刻记 completed。

        请求早已按 event 顺序在跑，这里只管资源。传输失败按 fail-stop 处理：请求
        可能已经拿着这份 state 跑过前向，不试图撤回——引擎不再继续调度。

        ``wait_oldest`` 让最老的一趟忙等到落地：只在 staging 被占满、否则要把请求
        推到下一步时使用，等待上限就是一趟传输。
        """
        if not self.prefix_restore_leases:
            return
        hooks = self._hybrid_prefix_hooks
        index = self.hybrid_host_index
        assert hooks is not None and index is not None
        pending: deque[PrefixRestoreLease] = deque()
        while self.prefix_restore_leases:
            lease = self.prefix_restore_leases.popleft()
            try:
                done = hooks.poll_prefix_restore(lease.seq_id, lease.handle.slot)
                while wait_oldest and not done:
                    done = hooks.poll_prefix_restore(lease.seq_id, lease.handle.slot)
                wait_oldest = False
            except HybridPrefixTransferQuarantined as error:
                # 与 capture 同理：不能确认停止就不回收，也不继续调度。这里连
                # cancel 都不做——cancel 会把 destination slot 还回去，而 DMA 可能
                # 还在写它。整条队列原样放回，一个资源持有者都不能丢。
                pending.append(lease)
                pending.extend(self.prefix_restore_leases)
                self.prefix_restore_leases = pending
                self._hybrid_prefix_fatal_error = error
                raise
            except RuntimeError as error:
                # 非隔离的失败意味着 copy stream 已确认停止，slot 可以安全回收；但请求可能
                # 已拿着这份 state 跑过前向，而等待点也可能在 schedule 中途，所以同样
                # fail-stop。fatal 先于清理记下，清理再失败也不会丢掉故障状态。
                self._hybrid_prefix_fatal_error = error
                index.stats.transfer_failures += 1
                pending.extend(self.prefix_restore_leases)
                self.prefix_restore_leases = pending
                self.abort(lease.seq_id)
                hooks.cancel_prefix_restore(lease.seq_id, lease.handle.slot)
                self._abort_prefix_backfill(lease.backfill_slot)
                index.release(lease.handle)
                raise
            if not done:
                pending.append(lease)
                continue
            hooks.release_prefix_restore(lease.seq_id, lease.handle.slot)
            if lease.backfill_slot != -1:
                # 同一个完成事件覆盖了回填写入，此刻发布即可被后续 GPU 命中安全读取。
                self.gdn.gpu.publish(
                    lease.backfill_slot, lease.handle.content_hash, lease.backfill_chain, reused=True
                )
                index.stats.backfill_published += 1
            index.release(lease.handle)
            index.stats.completed += 1
            index.stats.restored_blocks += lease.num_blocks
        self.prefix_restore_leases = pending

    def _cancel_prefix_restore(self, seq: Sequence, backfill_slot: int = -1) -> None:
        """放弃一次 in-flight 的 H2D：归还 host pin、回填槽与 runner 侧的 active slot/staging。"""
        handle = seq.gdn.handle
        if handle is None:
            return
        assert self._hybrid_prefix_hooks is not None and self.hybrid_host_index is not None
        # cancel 同步排空传输，无法确认停止时抛隔离错误，回填槽随之保留不回收。
        self._hybrid_prefix_hooks.cancel_prefix_restore(seq.seq_id, handle.slot)
        self._abort_prefix_backfill(backfill_slot)
        self.hybrid_host_index.release(handle)
        seq.gdn.release_host()

    def poll_host_captures(self) -> None:
        """发布已完成的 CPU 检查点传输并交还 staging。

        发布必须晚于 D2H 完成：host 里还是半份内容时被命中，等于把别人的中间态当成
        完整前缀。传输失败按 fail-stop 处理——先放掉槽位保持目录一致，再把错误抛出去，
        不伪装成一次 cache miss。
        """
        index = self.hybrid_host_index
        if index is None or not self._host_captures:
            return
        hooks = self._hybrid_prefix_hooks
        assert hooks is not None
        for host_slot, content_hash in list(self._host_captures.items()):
            try:
                done = hooks.poll_prefix_capture(host_slot)
            except HybridPrefixTransferQuarantined as error:
                # 隔离意味着**无法确认 DMA 已停止**：那块 host 存储可能还在被写，
                # 放回空闲池会让下一次 capture 写坏它。槽位保持 CAPTURING 直到
                # teardown，并且引擎不得继续调度。
                # 条目**保留**在待发布表里：它让 is_finished() 保持 False，于是
                # generate 会再走一次 step 并在 schedule 入口响亮失败，而不是静默返回。
                self._hybrid_prefix_fatal_error = error
                raise
            except RuntimeError:
                # 已确认停止的传输故障：单独计账后原样抛出。调度器不能把设备错误
                # 当成一次 cache miss 继续跑，那正是不允许的 silent fallback。
                # 两层一起回收：只清调度器这一层，transfer 层的 staging 会一直挂在
                # in-flight 里，调用方接住异常后继续用引擎就少一份 staging。poll 抛出
                # 非隔离错误前已确认 copy stream 停止（offload.poll），release 因此不会再抛隔离。
                hooks.release_prefix_capture(host_slot)
                del self._host_captures[host_slot]
                index.fail_capture(host_slot)
                raise
            if not done:
                continue
            hooks.release_prefix_capture(host_slot)
            del self._host_captures[host_slot]
            index.publish(host_slot, content_hash)

    def _drop_hybrid_checkpoint(self, seq: Sequence) -> None:
        """请求在本步前向之外离场：无条件归还它占住的检查点槽位。"""
        if self.gdn is not None:
            self.gdn.drop(seq)

    def _headroom(self, candidates: list[Sequence]) -> int:
        """高水位：准入或换回 ``candidates`` 后，让每个活动请求（含候选）都还能再长一块。

        decode 每写满一块才要新块，所以「再长 block_size 个 token 的需求」是精确值。候选只计
        增长，它当前所需的块由调用方的容量判断负责。

        这是 best-effort 的防乒乓：余量只是准入时刻的快照，不会为谁持续保留——running 请求的
        decode 增长不受它约束。换回跨一步才落地，期间别人照常前进、用掉各自那一块；换回者又
        排在 running 队尾，正是下一个受害者，所以它可能不到一块就再被换出（CPU 状态机上复现过
        14–15 个 token）。它减少而不消除乒乓；硬保证需要改受害者顺序。

        活动集合为空时返回 0：这是规则本身的活性豁免，否则池子只比 prompt 大一点时会死锁。
        """
        if not self.preemption_watermark:
            return 0
        active = [*self.running, *self.restoring, *(s for s in self.waiting if s.block_table)]
        if not active:
            return 0
        bm = self.block_manager
        return sum(bm.demand_after(s, self.block_size) for s in active) + sum(
            bm.growth_after(s, self.block_size) for s in candidates
        )

    def _next_step_covered(self) -> bool:
        """本步与下一步的确定块需求是否都盖得住。

        两步的供给不同，分开核算：在途换出的块下一步 poll 才回池，本步只能靠「让位」兑现；
        本步因 max_tokens 结束的请求在 postprocess 里归还块，只能供下一步用。合成一个总量
        比较会让结束请求的释放去填本步的缺口，或者（不计释放时）把确定会空出的块当成缺口，
        白换出一条请求。
        """
        bm = self.block_manager
        supply_now = len(bm.free_block_ids) + self._swap_out_release_estimate()
        # 本步写当前 token + k 个 draft，下一步再写 1 + k 行：当前 token 之外至多 2k+1 行。
        k = self.num_speculative_tokens if self.speculative else 0
        demand_now = demand_through_next = released = 0
        for seq in self.running:
            this_step = bm.demand_after(seq, 0)
            demand_now += this_step
            if seq.num_completion_tokens + 1 >= seq.max_tokens:
                # 没有下一步；结束时归还独占块和本步新领的块。共享块只减引用、不回池，
                # 与 release_for_swap 同一口径（swap_release_estimate）。
                demand_through_next += this_step
                released += bm.swap_release_estimate(seq) + this_step
            else:
                demand_through_next += bm.demand_after(seq, 2 * k + 1)
        return supply_now >= demand_now and supply_now + released >= demand_through_next

    def _proactive_swap_out(self) -> None:
        """低水位：下一步的确定需求盖不住时，本步就从队尾发起换出。

        换出的块要等下一步 poll 才归还；反应式抢占因此总让发起请求停一步。提前一步发起，
        块恰好在需要时回池。预测成立时受害者本来也会在下一步被反应式抢占，只是提前一步；
        下一步有请求 EOS 时预测会落空，多付的是一次换出往返。只对 hybrid_swap 生效：重算当步
        释放，没有停顿可省，而同样的误判在重算下要付整段 prefill——所以换出容量不足时预检
        直接放弃（不走 overflow），缺口留给反应式路径。本步需求仍不足时，decode 循环的反应式
        路径照常兜底，这里只改时机不改正确性。
        """
        if not (self.preemption_watermark and self.preemption_recovery == "hybrid_swap"):
            return
        while len(self.running) > 1:
            if self._next_step_covered():
                return
            victim = self.running.pop()
            if not self.preempt_hybrid_swap(victim, proactive=True):
                self.running.append(victim)
                return
            self._count_preemption(victim)
            self.stats.proactive_swap_preemptions += 1

    def _swap_out_release_estimate(self) -> int:
        """在途 swap-out 完成后预计回到空闲池的 KV 块数。"""
        return sum(self.block_manager.swap_release_estimate(seq) for seq in self.swapping_out)

    def preempt(self, seq: Sequence):
        """按显式配置走 recompute baseline 或完整 hybrid-state swap。"""
        self._count_preemption(seq)
        if self.preemption_recovery == "hybrid_swap":
            self.preempt_hybrid_swap(seq)
        else:
            self.preempt_recompute(seq)

    def _count_preemption(self, seq: Sequence) -> None:
        seq.num_preemptions += 1
        if seq.num_preemptions > 1:
            self.stats.repeat_preemptions += 1
            if seq.num_tokens == seq.num_tokens_at_preemption:
                self.stats.repeat_preemptions_no_progress += 1
        seq.num_tokens_at_preemption = seq.num_tokens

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
        # 排在已持有 block_table 的在途 prefill 之后：它们的 prompt 块已全部到手，下一步
        # 必然能推进；受害者排在前面会因拿不到块先 break，把它们一起挡住，running 同时
        # 为空时本步就没有任何可调度工作。
        position = 0
        while position < len(self.waiting) and self.waiting[position].block_table:
            position += 1
        self.waiting.insert(position, seq)

    def preempt_hybrid_swap(self, seq: Sequence, proactive: bool = False) -> bool:
        """冻结一个完整 KV+GDN checkpoint；D2H 前绝不归还 source resource。

        ``proactive=True``（低水位预检）时容量不足只返回 False、请求原样留给调用方：预检是
        预测，不能为它付 overflow 的重算或让 ``reject`` 抛错，缺口交给下一步的反应式路径。
        """
        if self._hybrid_swap_hooks is None:
            raise RuntimeError("hybrid_swap 已启用但没有 ModelRunner transfer hooks")
        if seq.draft_tokens:
            raise RuntimeError("hybrid_swap 不支持带未决 draft 的 sequence")
        if not seq.block_table:
            raise RuntimeError("hybrid_swap 需要已分配的 KV block table")
        seq.begin_hybrid_swap()
        try:
            self._hybrid_swap_hooks.start_hybrid_swap_out(seq)
        except HybridSwapCapacityError as error:
            if error.reason == "lease":
                self.stats.swap_overflow_lease += 1
            elif error.reason == "pages":
                self.stats.swap_overflow_pages += 1
            if proactive:
                # start 在领资源前失败，没有任何拷贝入队；新 generation 号只是作废不用。
                seq.swap_num_blocks = 0
                return False
            if self.hybrid_swap_overflow == "recompute":
                self.stats.swap_overflow_recompute += 1
                self.preempt_recompute(seq)
                return True
            raise
        # D2H 读的是 live GDN slot，不是 prefix 检查点槽位，所以冻结请求此刻就该归还
        # 它 pin 住的检查点槽位与 KV frontier；换回时 GDN 从 swap checkpoint 精确恢复，
        # 之后再按正常边界重新进入 prefix 检查点生命周期。
        self._drop_hybrid_checkpoint(seq)
        seq.status = SequenceStatus.SWAPPING_OUT
        self.swapping_out.append(seq)
        self.stats.swap_preemptions += 1
        return True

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

    def _poll_swap_transfer(self, seq: Sequence, poll, queue: deque[Sequence]) -> bool:
        """轮询一笔 hybrid swap 传输：隔离与「已确认停止」的故障走不同的回收路径。

        隔离时不能证明 DMA 已停，只记 fatal 让后续 schedule 显式失败，资源留到
        teardown；已停止的故障才允许当场回收该 generation 的全部 ownership。
        """
        try:
            return poll(seq)
        except HybridTransferQuarantined as error:
            self.stats.swap_failures += 1
            self._hybrid_swap_fatal_error = error
            raise
        except RuntimeError:
            self.stats.swap_failures += 1
            self._fail_hybrid_transfer(seq, queue)
            raise

    def _consume_swap_abort(self, seq: Sequence, deallocate: bool) -> bool:
        """本代次是否已被 abort；是则在传输落地后的此刻才回收，绝不提前暴露资源。"""
        key = (seq.seq_id, seq.swap_generation)
        if key not in self._swap_aborted:
            return False
        self._swap_aborted.remove(key)
        if deallocate:
            self.block_manager.deallocate(seq)
        assert self._hybrid_swap_hooks is not None
        self._hybrid_swap_hooks.discard_hybrid_checkpoint(seq)
        self.dead_seq_ids.append(seq.seq_id)
        return True

    def poll_hybrid_transfers(self) -> None:
        """Commit transfer completion at scheduler boundaries, never in a CUDA callback."""
        if self.preemption_recovery != "hybrid_swap":
            return
        hooks = self._hybrid_swap_hooks
        assert hooks is not None
        for seq in list(self.swapping_out):
            if not self._poll_swap_transfer(seq, hooks.poll_hybrid_swap_out, self.swapping_out):
                continue
            released_blocks = self.block_manager.release_for_swap(seq)
            try:
                hooks.release_hybrid_swap_source(seq)
            except RuntimeError:
                self.block_manager.restore_swap_source_ownership(seq, released_blocks)
                self.stats.swap_failures += 1
                self._fail_hybrid_transfer(seq, self.swapping_out)
                raise
            self.swapping_out.remove(seq)
            if self._consume_swap_abort(seq, deallocate=False):
                continue
            seq.status = SequenceStatus.SWAPPED
            self.swapped.append(seq)
            self.stats.swapped_requests_peak = max(self.stats.swapped_requests_peak, len(self.swapped))

        for seq in list(self.restoring):
            if not self._poll_swap_transfer(seq, hooks.poll_hybrid_restore, self.restoring):
                continue
            self.restoring.remove(seq)
            if self._consume_swap_abort(seq, deallocate=True):
                continue
            # An explicit wait_event retains the stream dependency even if a future
            # implementation polls readiness from a different host thread.
            hooks.finish_hybrid_restore(seq)
            # 回传块此刻才有内容，按链式 hash 注册回 prefix cache；必须早于请求重新排队，
            # 否则 hash_blocks 会以未注册块为链头给后续块算出错误身份。
            self.block_manager.publish_swap_restore(seq)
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
        if self._active_state_holders() >= self.max_num_seqs:
            # 换回要 reserve 一个 destination slot；D2H 未落地的换出者仍占着 source slot。
            return
        assert self._hybrid_swap_hooks is not None
        seq = self.swapped[0]
        # 仍驻留 prefix cache 的同内容块直接复用，只有被覆盖的块才占新页；plan 与领块在
        # 同一步内完成，中间不让出调度，命中块才不会在领取前被替换策略淘汰。
        plan = self.block_manager.plan_swap_restore(seq)
        # 为现有 decode 和 restored request 的未缓存逻辑尾 token 留页；否则 FIFO restore
        # 会吃光刚释放的 pool，让两个 boundary request 在 swap/restore 间永久乒乓。
        running_headroom = sum(max(0, running.num_blocks - len(running.block_table)) for running in self.running)
        restored_headroom = max(0, seq.num_blocks - seq.swap_num_blocks)
        required_free = self.block_manager.swap_restore_free_demand(plan) + restored_headroom
        free = len(self.block_manager.free_block_ids)
        # 高水位覆盖 running_headroom（后者是各请求当前一步欠的尾块，H 的特例），关水位时照旧。
        headroom = self._headroom([seq]) if self.preemption_watermark else running_headroom
        if free < required_free + headroom:
            if free >= required_free + running_headroom:
                self.stats.headroom_deferrals += 1
            return
        h2d_blocks = self.block_manager.allocate_for_swap_restore(seq, plan)
        try:
            self._hybrid_swap_hooks.start_hybrid_restore(seq, h2d_blocks)
        except Exception:
            self.block_manager.deallocate(seq)
            raise
        self.stats.swap_restore_reused_blocks += len(plan) - h2d_blocks.count(True)
        self.stats.swap_restore_h2d_blocks += h2d_blocks.count(True)
        self.swapped.popleft()
        seq.status = SequenceStatus.RESTORING
        self.restoring.append(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int | None], is_prefill: bool):
        """提交普通解码结果并同步缓存进度、停止状态与 block 引用。

        ``token_ids`` 与 ``seqs`` 逐行对应；未完成 prefill 的行由 ModelRunner 置 None。
        """
        if len(token_ids) != len(seqs):
            raise RuntimeError(f"token_ids 行数 {len(token_ids)} 与序列数 {len(seqs)} 不一致")
        for seq, token_id in zip(seqs, token_ids):
            self.block_manager.hash_blocks(seq)
            self._settle_hybrid_checkpoint(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            if is_prefill and seq.num_cached_tokens < seq.num_tokens:
                continue
            if token_id is None:
                raise RuntimeError(f"seq {seq.seq_id} 本步应产出 token，ModelRunner 却未采样该行")
            seq.append_token(token_id)
            self._check_finish(seq, token_id)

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
