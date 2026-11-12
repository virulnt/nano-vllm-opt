from collections import deque
from dataclasses import dataclass
from functools import partial
from itertools import islice
from typing import Protocol

from myvllm.config import Config
from myvllm.engine.hybrid.prefix import (
    PLACEMENT_BACKFILL,
    GDNCheckpointManager,
    GPUCheckpointVictim,
    HostCheckpointHandle,
    HostCheckpointIndex,
    HybridStateIndex,
    is_hybrid_model,
)
from myvllm.engine.hybrid.prefix_offload import HybridPrefixTransferQuarantined
from myvllm.engine.hybrid.state import host_checkpoint_capacity
from myvllm.engine.hybrid.swap import HybridSwapCapacityError, HybridSwapManager, HybridTransferQuarantined
from myvllm.engine.kv.block_manager import BlockManager
from myvllm.engine.sequence import Sequence, SequenceStatus


@dataclass
class SchedulerStats:
    """KV pressure / preemption / swap 累计统计。"""

    scheduled_sequences: int = 0
    scheduled_draft_tokens: int = 0
    preemptions: int = 0
    recomputed_prefill_tokens: int = 0
    max_kv_utilization: float = 0.0
    swap_preemptions: int = 0
    swap_out_bytes: int = 0
    swap_in_bytes: int = 0
    swap_overflow_recompute: int = 0
    swap_overflow_lease: int = 0
    swap_overflow_pages: int = 0
    swap_decode_page_waits: int = 0
    admissions_during_restore: int = 0
    swap_release_waits: int = 0
    # 抢占水位：低水位提前发起的换出、因高水位推迟的准入/换回、同一请求被再次抢占的次数。
    # headroom_deferrals 按调度步计：同一请求被连续推迟 N 步记 N 次，反映被挡的步数而非请求数。
    proactive_swap_preemptions: int = 0
    headroom_deferrals: int = 0
    repeat_preemptions: int = 0
    # repeat_preemptions 的子集：自上次抢占以来未产出新 token 就再次被抢占（恢复被白做）。
    repeat_preemptions_no_progress: int = 0
    swapped_requests_peak: int = 0
    swap_restore_reused_blocks: int = 0
    swap_restore_h2d_blocks: int = 0
    swap_failures: int = 0


class HybridPrefixHooks(Protocol):
    """GDN 前缀 CPU 层的传输接口。

    前缀按内容共享，swap 则绑定请求；scheduler 只持槽号，CUDA 资源归 worker。
    """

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
    """已排序的 H2D 恢复租约；DMA 完成后才归还 staging 与 host pin。

    租约持有 pending 回填槽的 pin；请求结束或 abort 不影响回填发布，
    仅传输终止且确认停止后才放弃回填。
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
        # 默认值只在 Config 定义；测试桩也须提供全部必需字段。
        self.context_capacity = min(config.max_model_len, config.num_kvcache_blocks * config.kvcache_block_size)
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        self.speculative = config.speculative_method == "mtp"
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
        host_bytes = config.hybrid_state_host_bytes
        host_index = (
            HostCheckpointIndex(
                host_checkpoint_capacity(config.hf_config, host_bytes, dtype=config.gdn_state_dtype),
                config.hybrid_state_cache_interval,
                config.kvcache_block_size,
            )
            if gpu_index is not None and host_bytes
            else None
        )
        # 两层目录与「本步该在哪里停、停下之后发布什么」这套边界策略的所有者。
        # 纯 attention 模型恒为 None，不进入 GDN 路径。传输发起与完成提交由本类协调，
        # staging 与 CUDA event 则由 worker 的传输池持有，目录只管理内容身份与 pin。
        self.gdn = (
            GDNCheckpointManager(
                gpu_index,
                host_index,
                config.kvcache_block_size,
                # 禁用查找不免除 reset：CPU 目录仍须清空，避免对照组残留 warmup 缓存。
                config.hybrid_state_host_lookup,
                config.hybrid_state_materialization,
                mtp_kv=self.speculative,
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
        # 传输隔离或恢复失败后停止调度；无法确认 DMA 已停的存储保留到 teardown。
        self._hybrid_prefix_fatal_error: BaseException | None = None
        # 对照臂：命中 CPU 检查点时 CPU 就地等 H2D 落地再排序。见 Config 注释。
        self.host_sync_restore = bool(config.hybrid_state_host_sync_restore)
        self.block_manager = BlockManager(
            config.num_kvcache_blocks,
            config.kvcache_block_size,
            config.prefix_cache_eviction_policy,
            enable_prefix_cache,
            self.gdn,
            mtp_kv=self.speculative,
        )
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()
        self.reserve_proposal_pages = config.mtp_reserve_proposal_pages
        self.wait_for_decode_pages = config.hybrid_swap_wait_for_decode_pages
        self.preemption_recovery = config.preemption_recovery
        self.hybrid_swap_overflow = config.hybrid_swap_overflow
        self.preemption_watermark = config.preemption_watermark
        self.hybrid_swap_restore_headroom_tokens = config.hybrid_swap_restore_headroom_tokens
        self.swapping_out: deque[Sequence] = deque()
        self.swapped: deque[Sequence] = deque()
        self.restoring: deque[Sequence] = deque()
        self._swap_aborted: set[tuple[int, int]] = set()
        self._hybrid_swap_manager: HybridSwapManager | None = None
        self._hybrid_swap_fatal_error: HybridTransferQuarantined | None = None
        self.stats = SchedulerStats()
        # 本步进入 FINISHED / 被 abort / 被 preempt 的 seq_id；worker 侧 GDN active slot
        # 只能由这里显式驱动回收，见 ``LLM.step``。
        self.dead_seq_ids: list[int] = []
        # MTP 投机：decode 行本步验证 1 + k 个位置，k 取上一步 MTP 给出的 draft 数。
        self.num_speculative_tokens = config.num_speculative_tokens

    def _record_kv_utilization(self) -> None:
        self.stats.max_kv_utilization = max(self.stats.max_kv_utilization, self.block_manager.kv_utilization)

    @property
    def _holds_resources_outside_run_queues(self) -> bool:
        """检查队列外的资源占用：在途传输、恢复租约及已换出的请求。

        请求结束后仍须轮询 DMA，归还 staging / pin；swapped 无在途 DMA，但仍占 host 快照。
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

    def set_hybrid_swap_manager(self, manager: HybridSwapManager) -> None:
        """绑定 worker 持有的 swap manager；调度器不直接操作 CUDA 资源。"""
        if self.preemption_recovery != "hybrid_swap":
            raise ValueError("recompute 配置不能绑定 HybridSwapManager")
        self._hybrid_swap_manager = manager

    def set_hybrid_prefix_hooks(self, hooks: HybridPrefixHooks) -> None:
        """绑定 GDN 检查点 CPU 层的传输执行者；pinned 存储归 worker 所有。"""
        self._hybrid_prefix_hooks = hooks

    def add(self, seq: Sequence):
        self.add_batch([seq])

    def validate_prompt_length(self, length: int) -> None:
        if length > self.context_capacity:
            raise ValueError(f"prompt 长度 {length} 超出模型与 KV 池的有效上下文容量 {self.context_capacity} tokens")

    def add_batch(self, seqs: list[Sequence]) -> None:
        for seq in seqs:
            self.validate_prompt_length(seq.num_prompt_tokens)
        # 最后一个采样结果不再送入前向。这个配额也约束 MTP 的验证行与后续提案。
        for seq in seqs:
            seq.max_tokens = min(seq.max_tokens, self.context_capacity - seq.num_prompt_tokens + 1)
        self.waiting.extend(seqs)

    def abort(self, seq_id: int) -> bool:
        # 外部仅在引擎线程的两步之间取消；内部仅允许已标记 fail-stop 的恢复故障清理。
        # waiting 中的分块 prefill 也可能持块，须统一回收。
        for q in (self.waiting, self.running):
            for seq in q:
                if seq.seq_id == seq_id:
                    if isinstance(self._hybrid_prefix_fatal_error, HybridPrefixTransferQuarantined) and (
                        seq.gdn.handle is not None or any(lease.seq_id == seq_id for lease in self.prefix_restore_leases)
                    ):
                        # abort_request 会立即释放 dead_seq_ids 的 active slot，隔离中的 H2D 仍可能写它。
                        raise RuntimeError("前缀恢复已隔离，不能释放该请求的状态槽") from self._hybrid_prefix_fatal_error
                    q.remove(seq)
                    self.block_manager.deallocate(seq)
                    self._drop_hybrid_checkpoint(seq)
                    self.dead_seq_ids.append(seq.seq_id)
                    seq.status = SequenceStatus.FINISHED
                    return True
        for q in (self.swapping_out, self.restoring):
            for seq in q:
                if seq.seq_id == seq_id:
                    # 在途 CUDA 拷贝仍在读写这份 lease；真正的回收由完成轮询执行，abort 不能提前暴露它。
                    seq.status = SequenceStatus.FINISHED
                    self._swap_aborted.add((seq.seq_id, seq.swap_generation))
                    return True
        for seq in list(self.swapped):
            if seq.seq_id == seq_id:
                self.swapped.remove(seq)
                assert self._hybrid_swap_manager is not None
                self._hybrid_swap_manager.discard_after_completion(seq.seq_id, seq.swap_generation)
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
        self._record_kv_utilization()
        self._proactive_swap_out()
        wait_source = self._decode_page_wait_source()
        if wait_source is not None:
            self.stats.swap_decode_page_waits += 1
            self.poll_hybrid_transfers(wait_source=wait_source)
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
            seq = self.running[0]
            while not self.block_manager.can_append(seq):
                self._record_kv_utilization()
                # 在途换出足以满足需求时不重复抢占；空闲块仍可能被同批其他请求消耗。
                demand = self.block_manager.append_demand(seq)
                if demand <= self._swap_out_release_estimate() - reserved_swap_release:
                    reserved_swap_release += demand
                    self.stats.swap_release_waits += 1
                    kept.append(self.running.popleft())
                    break
                victim_index = -1
                victim = self.running[victim_index]
                # 无水位时刚换回的请求仍在队尾；若相邻请求能独立释放所需页，
                # 让它先交付一次，避免把同一份未推进的快照立刻换出。
                if (self.preemption_recovery == "hybrid_swap" and not self.preemption_watermark
                        and len(self.running) > 1 and victim.swap_generation
                        and victim.num_tokens == victim.num_tokens_at_preemption):
                    other = self.running[-2]
                    if (other.num_tokens != other.num_tokens_at_preemption
                            and self.block_manager.swap_release_estimate(other) >= demand):
                        victim_index, victim = -2, other
                try:
                    self.preempt(victim)
                except Exception:
                    # 失败的 victim 与当前行仍在队内；此前已成功换出的行归传输队列。
                    self.running.extendleft(reversed(kept))
                    raise
                del self.running[victim_index]
                if victim is seq:
                    break
            else:
                # 基础 decode 页先兑现给整批；可选 draft 不能触发后续请求的抢占。
                self.block_manager.may_append(seq)
                num_batched_tokens += 1
                scheduled_seqs.append(seq)
                kept.append(self.running.popleft())
        self.running.extendleft(reversed(kept))
        # 后续行仍可能拒绝抢占，整批选定后再发布本步的 decode 标记。
        for seq in scheduled_seqs:
            seq.is_prefill = False
            seq.num_scheduled_tokens = 1

        # 先保护未入本批请求的基础页需求（batch/token budget 或在途换出可能令其暂缓）。
        # RESTORING 的逻辑尾页在发起 H2D 前已经实际领取，无需另设易失效的计数预留。
        reserved_blocks = sum(self.block_manager.append_demand(seq) for seq in self.running)
        bm = self.block_manager
        # 下轮低水位还会前瞻一个基础 token。连全接受、bonus 和前瞻都放得下时不逐行预测。
        max_extra_pages = (self.num_speculative_tokens + 1 + self.block_size) // self.block_size
        guard_next = (self.preemption_watermark and self.speculative and
                      num_batched_tokens < self.max_num_batched_tokens and
                      len(bm.free_blocks) - reserved_blocks < len(self.running) * max_extra_pages)
        if guard_next:
            reserved_blocks = sum(bm.demand_after(s, min(1 + int(s.num_scheduled_tokens > 0),
                                                         s.max_tokens - s.num_completion_tokens - 1))
                                  for s in self.running)
        for seq in scheduled_seqs:
            remaining = seq.max_tokens - seq.num_completion_tokens
            if guard_next and remaining > 1:
                reserved_blocks -= bm.demand_after(seq, min(2, remaining - 1))
            self._stage_drafts(seq, self.max_num_batched_tokens - num_batched_tokens + 1, reserved_blocks,
                               guard_next=guard_next)
            if seq.draft_tokens:
                seq.num_scheduled_tokens += len(seq.draft_tokens)
                num_batched_tokens += len(seq.draft_tokens)
                bm.may_append(seq)
            if guard_next and seq.num_scheduled_tokens < remaining:
                # 已领取验证页；剩余逻辑需求按最晚的未结束位置计，不依赖未来 EOS。
                reserved_blocks += bm.demand_after(seq, min(2, remaining - seq.num_scheduled_tokens))

        self.stats.scheduled_draft_tokens += num_batched_tokens - len(scheduled_seqs)

        # ---- 用剩余 budget 排 prefill（chunked）：不早退，与 decode 同批 ----
        # 停在 prompt 尾部的行留在 waiting 原位，游标越过它继续准入后面的请求；其余行
        # 要么收尾出队，要么结束本步准入，所以同一行不会在一步里被排两次。
        index = 0
        staging_waited_seq = None
        # 新接纳要领一个 GDN active slot，每接纳一条增量计数，不在循环里重扫 waiting。
        state_holders = self._active_state_holders()
        while index < len(self.waiting) and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.waiting[index]
            # 排队快照仍优先。仅 H2D 在途时，目标页和状态槽已领取；无前缀查找的
            # 新请求可用剩余容量，下面的水位与 slot 检查都包含 restoring。
            if not seq.block_table and self.preemption_recovery == "hybrid_swap" and (
                self.swapped or (self.restoring and (
                    self.swapping_out or not self.preemption_watermark or self.block_manager.enable_prefix_cache
                ))
            ):
                break
            remaining = self.max_num_batched_tokens - num_batched_tokens
            if remaining <= 0:
                break
            if not seq.block_table:
                reserve = self._headroom([seq])
                # 只算一次前缀哈希：余量判断与「是否只因余量而推迟」的统计共用这一份结果。
                num_cached_blocks, num_new_blocks = self.block_manager.allocation_plan(seq)
                free_blocks = len(self.block_manager.free_blocks)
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
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            # 先定本批能否消费，再领取 KV / staging 或插入 compute wait；仅首个 prefill 可分块。
            if remaining < num_tokens and num_prefill_seqs > 0:
                break
            if not seq.block_table:
                if seq.gdn.tier == "host" and num_cached_blocks > 0:
                    if self._prior_run_holds_restore_resources(seq):
                        self._restore_deferred = True
                        break
                    if staging_waited_seq is not seq and self._wait_for_prefix_staging():
                        # 等来的那趟恢复落地时会把回填发布进 GPU，本请求可能已能从 GPU 命中
                        # 同一前缀；沿用等待前的 host 命中会白走一趟 H2D。原位重新规划，
                        # 每个请求至多等一次。
                        staging_waited_seq = seq
                        continue
                    if not self._admit_prefix_restore(seq, num_cached_blocks):
                        break
                else:
                    self.block_manager.allocate(seq, num_cached_blocks)
                    if self.restoring:
                        self.stats.admissions_during_restore += 1
                state_holders += 1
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

        if self.reserve_proposal_pages:
            self._reserve_mtp_proposal_pages(scheduled_seqs)

        # 预留必须晚于全部 allocate：命中槽位在 allocate 里被钉住，之后淘汰才不会
        # 挑中本步正要载入的那一份。预留失败只是这一步没缓存成，不改变调度结果。
        # 被淘汰的条目在这里就决定是否降级：快照要排在本步前向的步末保存之前。
        if self.gdn is not None:
            for victim in self.gdn.reserve_step(scheduled_seqs, self.block_manager.preview_block_hash_at):
                self._demote_gpu_victim(victim)

        self._record_kv_utilization()
        self.stats.scheduled_sequences += len(scheduled_seqs)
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
        if self._hybrid_prefix_hooks.prefix_staging_free() <= 0:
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
        """为 CPU 前缀命中领取 KV / GDN 槽并发起 H2D；调用方须已检查活动池容量。

        缺传输资源则原样推迟，不降级重算。成功后提交缓存长度，本步即可排入 prefill；
        CUDA event 保证 H2D 先于前向，默认不阻塞 CPU。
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
        try:
            if self.host_sync_restore:
                # 同步对照在调度线程等 H2D；轮询和 event 排序成功后才能兑现前缀。
                while not hooks.poll_prefix_restore(seq.seq_id, handle.slot):
                    pass
            hooks.order_prefix_restore_before_compute(seq.seq_id, handle.slot)
        except HybridPrefixTransferQuarantined as error:
            # DMA 可能仍在读 host 或写 active / 回填槽，保留全部持有者。
            self._hybrid_prefix_fatal_error = error
            raise
        except RuntimeError as error:
            # 本轮 batch 可能已部分组装，先标记 fail-stop，再排空传输并回滚。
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

    def _prior_run_holds_restore_resources(self, seq: Sequence) -> bool:
        """旧活动槽或恢复租约未释放时，推迟同一请求再次恢复。

        dead_seq_ids 的槽在 schedule 返回后释放；租约在 DMA 完成后回收，不能重复占槽或覆盖同键传输。
        """
        return seq.seq_id in self.dead_seq_ids or any(
            lease.seq_id == seq.seq_id for lease in self.prefix_restore_leases
        )

    def _wait_for_prefix_staging(self) -> bool:
        """staging 耗尽时忙等最老恢复，返回是否等待，避免把准入推迟整步。

        仅回收 staging，不释放活动槽；其他资源仍须检查。调用方限制每请求至多等一趟 DMA。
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
        try:
            self._hybrid_prefix_hooks.cancel_prefix_restore(seq.seq_id, handle.slot)
        except HybridPrefixTransferQuarantined as error:
            self._hybrid_prefix_fatal_error = error
            raise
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
                # DMA 是否停止未知，保留 CAPTURING 槽至 teardown，禁止复用或继续调度。
                # 保留待发布条目，避免 is_finished() 静默返回成功。
                self._hybrid_prefix_fatal_error = error
                raise
            except RuntimeError:
                # poll 已确认 DMA 停止；同时回收 staging 与目录槽，再原样抛错，不当作 cache miss。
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

    def _headroom(self, candidates: list[Sequence], *, growth_tokens: int | None = None) -> int:
        """计算增长余量，默认一块；换回可缩短视野，0 仍覆盖活动请求欠的尾页。

        候选仅计增长，当前块需求由调用方检查。余量不持续预留，不能保证免于再次抢占。
        活动集合为空时豁免，避免小池无法准入。
        """
        if not self.preemption_watermark:
            return 0
        active = [*self.running, *self.restoring, *(s for s in self.waiting if s.block_table)]
        if not active:
            return 0
        bm = self.block_manager
        growth = self.block_size if growth_tokens is None else growth_tokens

        def remaining_growth(seq: Sequence) -> int:
            # 最后一个采样结果不再写 KV；已暂存的 draft 已计入逻辑长度。
            return min(growth, max(0, seq.max_tokens - seq.num_completion_tokens - 1))

        return sum(bm.demand_after(s, remaining_growth(s)) for s in active) + sum(
            bm.growth_after(s, remaining_growth(s)) for s in candidates
        )

    def _decode_page_wait_source(self) -> Sequence | None:
        # 只为本批必需的基础页等一次最老 D2H；draft 缺页仍按容量截短。
        if self.wait_for_decode_pages and self.swapping_out:
            limit = min(self.max_num_seqs, self.max_num_batched_tokens)
            bm = self.block_manager
            deficit = sum(bm.append_demand(s) for s in islice(self.running, limit)) - len(bm.free_blocks)
            oldest = self.swapping_out[0]
            if 0 < deficit <= bm.swap_release_estimate(oldest):
                return oldest
        return None

    def _next_step_covered(self, *, lookahead: bool = True) -> bool:
        """检查本步的页需求，并在启用前瞻时检查下一步。

        在途换出可使缺页行暂缓。本步真正入批并达到生成上限的行才会在 postprocess
        归还页，这些页只能供下一步使用。
        """
        bm = self.block_manager
        supply_now = len(bm.free_blocks) + self._swap_out_release_estimate()
        if not lookahead:
            return supply_now >= sum(bm.append_demand(seq) for seq in self.running)
        demand_now = demand_through_next = 0
        has_finisher = False
        for seq in self.running:
            this_step = bm.demand_after(seq, 0)
            demand_now += this_step
            if seq.num_completion_tokens + 1 >= seq.max_tokens:
                demand_through_next += this_step
                has_finisher = True
            else:
                demand_through_next += bm.demand_after(seq, 1)
        if supply_now < demand_now:
            return False
        if supply_now >= demand_through_next:
            return True
        if not has_finisher:
            return False

        # 普通在途 D2H 只能让缺页行等待，只有本轮显式等待的那笔可以计入可领取的页。
        available = len(bm.free_blocks)
        wait_source = self._decode_page_wait_source()
        if wait_source is not None:
            available += bm.swap_release_estimate(wait_source)
        remaining_rows = min(self.max_num_seqs, self.max_num_batched_tokens)
        finishing = []
        new_pages_released = 0
        for seq in self.running:
            pages = bm.append_demand(seq)
            if pages > available:
                continue
            available -= pages
            if seq.num_completion_tokens + 1 >= seq.max_tokens:
                finishing.append(seq)
                new_pages_released += pages
            remaining_rows -= 1
            if not remaining_rows:
                break
        return supply_now + new_pages_released + bm.release_estimate_for_batch(finishing) >= demand_through_next

    def _proactive_swap_out(self) -> None:
        """hybrid_swap 下预判下一步缺页，从队尾提前换出，但保留最后一条 running。

        提前 EOS 可能使预测多换出；容量不足时直接放弃，不触发 overflow 重算。
        未覆盖的缺口由 decode 循环的反应式抢占兜底。
        """
        if not (self.preemption_watermark and self.preemption_recovery == "hybrid_swap"):
            return
        while len(self.running) > 1:
            victim = self.running[-1]
            # 刚换回的队尾请求先跑一个 token；本步确实缺页时仍按原顺序换出。
            just_restored = victim.swap_generation > 0 and victim.num_tokens == victim.num_tokens_at_preemption
            if self._next_step_covered(lookahead=not just_restored):
                return
            if not self.preempt_hybrid_swap(victim, proactive=True):
                return
            self.running.pop()
            self._count_preemption(victim)
            self.stats.proactive_swap_preemptions += 1

    def _swap_out_release_estimate(self) -> int:
        """在途 swap-out 完成后预计回到空闲池的 KV 块数。"""
        return sum(self.block_manager.swap_release_estimate(seq) for seq in self.swapping_out)

    def preempt(self, seq: Sequence):
        """按显式配置走 recompute baseline 或完整 hybrid-state swap。"""
        if self.preemption_recovery == "hybrid_swap":
            self.preempt_hybrid_swap(seq)
        else:
            self.preempt_recompute(seq)
        self._count_preemption(seq)

    def _count_preemption(self, seq: Sequence) -> None:
        seq.num_preemptions += 1
        if seq.num_preemptions > 1:
            self.stats.repeat_preemptions += 1
            if seq.num_tokens == seq.num_tokens_at_preemption:
                self.stats.repeat_preemptions_no_progress += 1
        seq.num_tokens_at_preemption = seq.num_tokens

    def _stage_drafts(self, seq: Sequence, token_budget: int, reserved_blocks: int, *,
                      guard_next: bool) -> None:
        """把上一步 MTP 给出的 draft 暂存进本步验证；容量不足时缩短或放弃提案。

        ``token_budget`` 包含目标模型必跑的第 1 行，因此 draft 还必须给这一行留出预算。
        ``reserved_blocks`` 保护其他请求欠的基础页；已有尾页内的空间仍可用于 draft。
        少挂 draft 只降低本步能接受的 token 数，不影响输出分布。
        """
        pending, seq.pending_drafts = seq.pending_drafts, []
        if not self.speculative or not pending:
            return
        # 本步最多提交 len(draft) + 1 个 token，同时受生成配额和 batch token budget 约束。
        remaining = seq.max_tokens - seq.num_completion_tokens
        free = max(0, len(self.block_manager.free_blocks) - reserved_blocks)
        capacity = (len(seq.block_table) + free) * self.block_size - seq.num_tokens
        if guard_next and remaining - 1 > capacity:
            # 超过配额前一行就会结束，无需再留页；否则为 bonus 和下一轮前瞻留空间。
            capacity -= 2
        draft = pending[: max(0, min(self.num_speculative_tokens, remaining - 1, token_budget - 1, capacity))]
        if draft:
            seq.stage_drafts(draft)

    def _reserve_mtp_proposal_pages(self, seqs: list[Sequence]) -> None:
        """基本准入完成后，为本步 MTP 递推临时补尾页，不为可选工作抢占。

        验证最多接受本步全部行；从最晚锚点再递推 k-1 个位置，便覆盖任何
        接受长度。否则即便空闲页充足，页边界也会截短下步 draft，改变 Target 验证分组。
        提案不推进逻辑长度，多余页在 postprocess_speculative 中回收。
        """
        if not self.speculative or self.num_speculative_tokens <= 1:
            return
        bm = self.block_manager
        reserved = sum(bm.append_demand(seq) for seq in self.running)
        for seq in seqs:
            if seq.is_prefill and seq.num_cached_tokens + seq.num_scheduled_tokens < seq.num_tokens:
                continue
            remaining = seq.max_tokens - (seq.num_completion_tokens - len(seq.draft_tokens))
            accepted = 1 if seq.is_prefill else seq.num_scheduled_tokens
            next_drafts = min(self.num_speculative_tokens, max(0, remaining - accepted - 1))
            extra = max(0, next_drafts - 1)
            if bm.demand_after(seq, extra) <= max(0, len(bm.free_blocks) - reserved):
                bm.may_append(seq, extra_tokens=extra)

    def preempt_recompute(self, seq: Sequence) -> None:
        """释放 KV/GDN state 并把请求放回 waiting 队首重新 prefill。"""
        self.stats.preemptions += 1
        seq.recompute_until = max(seq.recompute_until, seq.num_cached_tokens)
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        seq.swap_num_blocks = 0
        self.block_manager.deallocate(seq)
        # KV 与 GDN state 一起作废，命中/写回槽位都不再对应本序列的任何前缀。
        self._drop_hybrid_checkpoint(seq)
        # 序列将重新 prefill，GDN active slot 一并交给 worker 回收。
        self.dead_seq_ids.append(seq.seq_id)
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
        manager = self._hybrid_swap_manager
        if manager is None:
            raise RuntimeError("hybrid_swap 已启用但没有绑定 HybridSwapManager")
        if seq.draft_tokens:
            raise RuntimeError("hybrid_swap 不支持带未验证 draft 的 sequence：draft 只在调度与提交之间存在")
        if not seq.block_table:
            raise RuntimeError("hybrid_swap 需要已分配的 KV block table")
        seq_id, generation = seq.seq_id, seq.swap_generation + 1
        try:
            manager.start_swap_out(seq_id, generation, list(seq.block_table))
        except HybridSwapCapacityError as error:
            if error.reason == "lease":
                self.stats.swap_overflow_lease += 1
            elif error.reason == "pages":
                self.stats.swap_overflow_pages += 1
            if proactive:
                return False
            if self.hybrid_swap_overflow == "recompute":
                self.stats.swap_overflow_recompute += 1
                self.preempt_recompute(seq)
                return True
            raise
        seq.begin_hybrid_swap()
        self.stats.swap_out_bytes += manager.checkpoint_bytes(seq_id, generation)["total"]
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
            assert self._hybrid_swap_manager is not None
            self._hybrid_swap_manager.discard_failed_after_completion(seq.seq_id, seq.swap_generation)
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
            return poll(seq.seq_id, seq.swap_generation)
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
        assert self._hybrid_swap_manager is not None
        self._hybrid_swap_manager.discard_after_completion(*key)
        if deallocate:
            self.block_manager.deallocate(seq)
        self._swap_aborted.remove(key)
        self.dead_seq_ids.append(seq.seq_id)
        return True

    def poll_hybrid_transfers(self, *, wait_source: Sequence | None = None) -> None:
        """在调度边界提交传输完成，不在 CUDA 回调里提交。"""
        if self.preemption_recovery != "hybrid_swap":
            return
        manager = self._hybrid_swap_manager
        assert manager is not None
        for seq in list(self.swapping_out):
            poll = partial(manager.poll_swap_out, wait=True) if seq is wait_source else manager.poll_swap_out
            if not self._poll_swap_transfer(seq, poll, self.swapping_out):
                continue
            released_blocks = self.block_manager.release_for_swap(seq)
            try:
                manager.release_source(seq.seq_id, seq.swap_generation)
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
            if not self._poll_swap_transfer(seq, manager.poll_restore, self.restoring):
                continue
            if self._consume_swap_abort(seq, deallocate=True):
                self.restoring.remove(seq)
                continue
            # 显式 wait_event 保留 stream 依赖：即使日后改为在别的 host 线程轮询就绪，顺序仍成立。
            manager.wait_for_restore(seq.seq_id, seq.swap_generation)
            # 回传块此刻才有内容，按链式 hash 注册回 prefix cache；必须早于请求重新排队，
            # 否则 hash_blocks 会以未注册块为链头给后续块算出错误身份。
            self.block_manager.publish_swap_restore(seq)
            # 发布可重试；在 wait、发布和归还租约均成功前，队列始终持有这一代恢复。
            manager.complete_restore(seq.seq_id, seq.swap_generation)
            self.restoring.remove(seq)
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
        manager = self._hybrid_swap_manager
        assert manager is not None
        seq = self.swapped[0]
        # 仍驻留 prefix cache 的同内容块直接复用，只有被覆盖的块才占新页；plan 与领块在
        # 同一步内完成，中间不让出调度，命中块才不会在领取前被替换策略淘汰。
        bm = self.block_manager
        # 关闭前缀查找时所有历史页都需从空闲池领取。容量不足的步无需构造或扫描整份 miss 表。
        plan = bm.plan_swap_restore(seq) if bm.enable_prefix_cache else None
        history_pages = bm.swap_restore_free_demand(plan) if plan is not None else seq.swap_num_blocks
        required_free = history_pages + max(0, seq.num_blocks - seq.swap_num_blocks)
        free = len(bm.free_blocks)
        if free < required_free:
            return
        running_headroom = sum(max(0, running.num_blocks - len(running.block_table)) for running in self.running)
        # 换回视野可短于准入的一整块，但 demand_after(..., 0) 仍覆盖当前欠尾页。
        headroom = (
            self._headroom([seq], growth_tokens=self.hybrid_swap_restore_headroom_tokens)
            if self.preemption_watermark else running_headroom
        )
        if free < required_free + headroom:
            if free >= required_free + running_headroom:
                self.stats.headroom_deferrals += 1
            return
        if plan is None:
            plan = [-1] * seq.swap_num_blocks
        h2d_blocks = bm.allocate_for_swap_restore(seq, plan)
        restore_blocks = list(seq.block_table)
        cached_tokens = seq.num_cached_tokens
        try:
            # 准入检查的尾页必须真正归本请求持有，直到完成/取消/失败后回收。
            # 尾页没有 host 内容；H2D 仍只传 checkpoint 对应的历史页与掩码。
            self.block_manager.may_append(seq)
            record = manager.start_restore(seq.seq_id, seq.swap_generation, restore_blocks, list(h2d_blocks))
            self.stats.swap_in_bytes += record.restore_h2d_bytes
        except Exception:
            self.block_manager.deallocate(seq)
            # 启动前失败尚未消费 host checkpoint；回滚目标页不能抹掉其恢复边界。
            seq.num_cached_tokens = cached_tokens
            raise
        self.stats.swap_restore_reused_blocks += len(plan) - h2d_blocks.count(True)
        self.stats.swap_restore_h2d_blocks += h2d_blocks.count(True)
        self.swapped.popleft()
        seq.status = SequenceStatus.RESTORING
        self.restoring.append(seq)

    def _commit_cache_step(self, seq: Sequence) -> None:
        self.block_manager.hash_blocks(seq)
        self._settle_hybrid_checkpoint(seq)
        start = seq.num_cached_tokens
        end = start + seq.num_scheduled_tokens
        if start < seq.recompute_until:
            self.stats.recomputed_prefill_tokens += min(end, seq.recompute_until) - start
        seq.num_cached_tokens = end

    def postprocess(self, seqs: list[Sequence], token_ids: list[int | None], is_prefill: bool):
        """提交普通解码结果并同步缓存进度、停止状态与 block 引用。

        ``token_ids`` 与 ``seqs`` 逐行对应；未完成 prefill 的行由 ModelRunner 置 None。
        """
        if len(token_ids) != len(seqs):
            raise RuntimeError(f"token_ids 行数 {len(token_ids)} 与序列数 {len(seqs)} 不一致")
        for seq, token_id in zip(seqs, token_ids):
            self._commit_cache_step(seq)
            seq.num_scheduled_tokens = 0
            if is_prefill and seq.num_cached_tokens < seq.num_tokens:
                continue
            if token_id is None:
                raise RuntimeError(f"seq {seq.seq_id} 本步应产出 token，ModelRunner 却未采样该行")
            seq.append_token(token_id)
            self._check_finish(seq, token_id)

    def prepare_speculative_postprocess(
        self, seqs: list[Sequence], accepted_lists: list[list[int]]
    ) -> tuple[list[list[int]], set[int]]:
        """提交 drafted token，并为接受区间内的 GDN checkpoint 预留槽位。

        该阶段位于目标前向之后、checkpoint 保存之前：此时接受长度已知，而 KV 哈希尚未发布。
        返回截断后的 token 列表及已完成逻辑提交的序列 id；调用方必须先保存预留的状态，再调用
        ``postprocess_speculative`` 完成哈希和 checkpoint 发布。
        """
        if len(seqs) != len(accepted_lists):
            raise RuntimeError("prepare_speculative_postprocess 的行数不一致")
        normalized: list[list[int]] = []
        prepared: set[int] = set()
        for seq, accepted in zip(seqs, accepted_lists, strict=True):
            accepted = list(accepted)
            if seq.is_prefill or not seq.draft_tokens:
                normalized.append(accepted)
                continue
            if not accepted:
                raise RuntimeError(f"seq {seq.seq_id} 的投机验证没有返回 correction/bonus token")
            accepted = self._truncate_on_stop(seq, accepted)
            seq.commit_verified(accepted)
            seq.num_scheduled_tokens = len(accepted)
            prepared.add(seq.seq_id)
            if not seq.is_finished and self.gdn is not None:
                victim = self.gdn.reserve_speculative(
                    seq, len(accepted), self.block_manager.preview_block_hash_at
                )
                if victim is not None:
                    self._demote_gpu_victim(victim)
            normalized.append(accepted)
        return normalized, prepared

    def abort_batch(self, seqs: list[Sequence]) -> None:
        """终止失败步的全部请求。abort 按所有权释放 KV 和待发布快照，保留在途恢复租约。"""
        for seq in seqs:
            self.abort(seq.seq_id)

    def postprocess_speculative(
        self,
        seqs: list[Sequence],
        accepted_lists: list[list[int]],
        draft_lists: list[list[int]],
        prepared_seq_ids: set[int] | frozenset[int] = frozenset(),
    ) -> None:
        """提交一步 MTP 验证：prefill 行与普通 postprocess 相同，验证行按接受前缀推进。

        验证行本步写了 1 + k 行 KV，只有前 n 行（n = 接受 token 数）对应已提交前缀；其余行留作
        下一步覆盖，不进哈希。带 draft 的行在调度时不预留 GDN 检查点（``boundary`` 返回 0）。
        """
        if not (len(seqs) == len(accepted_lists) == len(draft_lists)):
            raise RuntimeError("postprocess_speculative 的行数不一致")
        for seq, accepted, draft in zip(seqs, accepted_lists, draft_lists, strict=True):
            if seq.seq_id in prepared_seq_ids:
                if not seq.is_finished:
                    self._commit_cache_step(seq)
                seq.num_scheduled_tokens = 0
            elif seq.is_prefill or not seq.draft_tokens:
                # MTP 页身份包含末行的后继：先提交采样 token，再发布本步实际写满的页。
                if accepted:
                    seq.append_token(accepted[0])
                elif not seq.is_prefill:
                    raise RuntimeError("无 draft 的 decode 行未返回 token")
                self._commit_cache_step(seq)
                seq.num_scheduled_tokens = 0
                if not accepted:
                    continue
                self._check_finish(seq, accepted[0])
            else:
                self._drop_hybrid_checkpoint(seq)
                accepted = self._truncate_on_stop(seq, accepted)
                seq.commit_verified(accepted)
                seq.num_scheduled_tokens = len(accepted)
                if not seq.is_finished:
                    self.block_manager.hash_blocks(seq)
                    seq.num_cached_tokens += seq.num_scheduled_tokens
                seq.num_scheduled_tokens = 0
            if not seq.is_finished:
                self.block_manager.release_unused_tail(seq)
                seq.pending_drafts = list(draft)

    def _truncate_on_stop(self, seq: Sequence, accepted: list[int]) -> list[int]:
        """在接受区间内逐 token 判 EOS / max_tokens，命中即截断并结束序列。"""
        base = seq.num_tokens - len(seq.draft_tokens) - seq.num_prompt_tokens  # 本步之前已完成的 token 数
        result = []
        for token in accepted:
            result.append(token)
            if ((not seq.ignore_eos) and token == self.eos) or base + len(result) >= seq.max_tokens:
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
        """取走并清空本步累计的死亡 seq_id，交给 worker 释放 GDN active slot。"""
        dead, self.dead_seq_ids = self.dead_seq_ids, []
        if isinstance(self._hybrid_prefix_fatal_error, HybridPrefixTransferQuarantined):
            # 隔离前的抢占可能已登记 active slot，取消其他请求也会顺带取走这些 ID。
            pinned = {lease.seq_id for lease in self.prefix_restore_leases}
            self.dead_seq_ids = [seq_id for seq_id in dead if seq_id in pinned]
            dead = [seq_id for seq_id in dead if seq_id not in pinned]
        return dead
