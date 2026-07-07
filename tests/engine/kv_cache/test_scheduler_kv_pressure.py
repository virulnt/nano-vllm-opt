from types import SimpleNamespace

import torch

from myvllm.engine.eviction import PagedEvictionRunner
from myvllm.engine.scheduler import Scheduler
from myvllm.engine.sequence import Sequence, SequenceStatus
from myvllm.sampling_params import SamplingParams

BS = 16


def make_scheduler(*, num_blocks=20, threshold=1, window=32):
    Sequence.block_size = BS
    config = SimpleNamespace(
        max_num_seqs=16,
        max_num_batched_tokens=256,
        eos=-1,
        kvcache_block_size=BS,
        num_kvcache_blocks=num_blocks,
        speculative=False,
        kv_eviction_min_retained_tokens=2 * BS,
        kv_eviction_high_watermark=0.95,
        kv_eviction_low_watermark=0.90,
        kv_eviction_preemption_window=window,
        kv_eviction_preemption_threshold=threshold,
        kv_eviction_recent_window=1,
    )
    scheduler = Scheduler(config)
    scores = torch.zeros(num_blocks, BS, 1)
    scheduler.set_eviction_runner(
        PagedEvictionRunner(
            scheduler.block_manager,
            BS,
            2 * BS,
            1,
            lambda: scores,
            stats=scheduler.stats,
        )
    )
    return scheduler


def make_allocated(scheduler, blocks):
    seq = Sequence(
        list(range(blocks * BS)),
        SamplingParams(temperature=1.0, max_tokens=1000, ignore_eos=True),
    )
    scheduler.block_manager.allocate(seq, 0)
    seq.num_cached_tokens = seq.num_tokens
    seq.status = SequenceStatus.RUNNING
    seq.is_prefill = False
    return seq


def record_preemption(scheduler):
    seq = make_allocated(scheduler, 1)
    scheduler.preempt(seq)
    assert scheduler.waiting.popleft() is seq


def test_high_utilization_without_preemption_does_not_enter_critical():
    scheduler = make_scheduler()
    make_allocated(scheduler, 19)

    scheduler._update_pressure_state()

    assert scheduler.block_manager.kv_utilization == 0.95
    assert scheduler.kv_pressure_critical is False


def test_recent_preemption_below_high_watermark_does_not_enter_critical():
    scheduler = make_scheduler()
    record_preemption(scheduler)
    make_allocated(scheduler, 18)

    scheduler._update_pressure_state()

    assert scheduler.block_manager.kv_utilization == 0.90
    assert scheduler.kv_pressure_critical is False


def test_high_utilization_and_recent_preemption_enter_critical():
    scheduler = make_scheduler()
    record_preemption(scheduler)
    make_allocated(scheduler, 19)

    scheduler._update_pressure_state()

    assert scheduler.kv_pressure_critical is True
    assert scheduler.stats.critical_entries == 1
    assert scheduler.stats.preemptions == 1
    assert scheduler.stats.recomputed_prefill_tokens == BS
    assert scheduler.stats.max_kv_utilization == 0.95


def test_preemption_threshold_requires_two_events_by_default():
    scheduler = make_scheduler(threshold=2)
    record_preemption(scheduler)
    make_allocated(scheduler, 19)

    scheduler._update_pressure_state()
    assert scheduler.kv_pressure_critical is False

    # 第二次事件不需要额外常驻 KV；记录后立即回收，压力仍由 holder 提供。
    record_preemption(scheduler)
    scheduler._update_pressure_state()

    assert scheduler.kv_pressure_critical is True
    assert scheduler.stats.preemptions == 2


def test_expired_preemption_does_not_enter_critical():
    scheduler = make_scheduler(window=32)
    record_preemption(scheduler)
    scheduler.step_id = 33
    make_allocated(scheduler, 19)

    scheduler._update_pressure_state()

    assert scheduler.kv_pressure_critical is False
    assert len(scheduler.recent_preemptions) == 0


def test_critical_exits_at_low_watermark():
    scheduler = make_scheduler()
    record_preemption(scheduler)
    holder = make_allocated(scheduler, 19)
    scheduler._update_pressure_state()
    assert scheduler.kv_pressure_critical is True

    assert scheduler.block_manager.evict(holder, [0]) == 1
    scheduler._update_pressure_state()

    assert scheduler.block_manager.kv_utilization == 0.90
    assert scheduler.kv_pressure_critical is False


def test_clear_kv_pressure_history_removes_warmup_critical_eligibility():
    scheduler = make_scheduler()
    record_preemption(scheduler)
    make_allocated(scheduler, 19)
    scheduler._update_pressure_state()
    assert scheduler.kv_pressure_critical is True
    assert len(scheduler.recent_preemptions) == 1

    scheduler.clear_kv_pressure_history()

    assert scheduler.kv_pressure_critical is False
    assert not scheduler.recent_preemptions
    # 累计统计属于观测数据；隔离 workload 不应改写已经记录的 warmup 事实。
    assert scheduler.stats.critical_entries == 1
    assert scheduler.stats.preemptions == 1


def test_normal_allocation_failure_preempts_without_lossy_reclaim():
    scheduler = make_scheduler(num_blocks=6)
    target = make_allocated(scheduler, 1)
    target.append_token(999)
    victim = make_allocated(scheduler, 5)
    scheduler.running.extend((target, victim))

    scheduled, _ = scheduler.schedule()

    assert target in scheduled
    assert victim in scheduler.waiting
    assert scheduler.stats.preemptions == 1
    assert scheduler.stats.lossy_reclaim_attempts == 0


def test_critical_allocation_failure_reclaims_one_page_before_preemption():
    scheduler = make_scheduler(num_blocks=6)
    target = make_allocated(scheduler, 1)
    target.append_token(999)
    victim = make_allocated(scheduler, 5)
    # victim 先成功调度并暂存到 decoded；随后 target 才 allocation fail。
    # 这同时证明全局候选不会漏掉本轮已经从 running 弹出的 active request。
    scheduler.running.extend((victim, target))
    scheduler.kv_pressure_critical = True

    scheduled, _ = scheduler.schedule()

    assert target in scheduled
    assert victim in scheduled
    assert len(victim.block_table) == 4
    assert scheduler.stats.lossy_reclaim_attempts == 1
    assert scheduler.stats.lossy_reclaim_successes == 1
    assert scheduler.stats.preemptions_avoided == 1
    assert scheduler.stats.preemptions == 0
