from types import SimpleNamespace

import pytest

from myvllm.engine.hybrid_swap import HybridSwapCapacityError, HybridTransferQuarantined
from myvllm.engine.scheduler import Scheduler
from myvllm.engine.sequence import Sequence, SequenceStatus


class FakeTransfer:
    def __init__(self):
        self.out_ready = False
        self.in_ready = False
        # 乱序 completion 用：只让列出的 seq_id 就绪，其余仍在飞行。
        self.ready_out_ids: set[int] = set()
        self.ready_in_ids: set[int] = set()
        self.calls = []
        self.fail_start = False
        self.start_error: RuntimeError | None = None
        self.fail_poll_out = False
        self.fail_poll_in = False
        self.fail_release_source = False
        self.quarantine_poll_out = False

    def start_hybrid_swap_out(self, seq):
        self.calls.append(("start_out", seq.swap_generation, seq.seq_id))
        if self.fail_start:
            raise HybridSwapCapacityError("checkpoint pool exhausted")
        if self.start_error is not None:
            raise self.start_error

    def poll_hybrid_swap_out(self, seq):
        if self.quarantine_poll_out:
            raise HybridTransferQuarantined("copy stream did not stop")
        if self.fail_poll_out:
            raise RuntimeError("D2H failed")
        return self.out_ready or seq.seq_id in self.ready_out_ids

    def release_hybrid_swap_source(self, seq):
        if self.fail_release_source:
            raise RuntimeError("stale source slot")
        self.calls.append(("release_source", seq.swap_generation))

    def start_hybrid_restore(self, seq):
        self.calls.append(("start_in", seq.swap_generation))

    def poll_hybrid_restore(self, seq):
        if self.fail_poll_in:
            raise RuntimeError("H2D failed")
        return self.in_ready or seq.seq_id in self.ready_in_ids

    def finish_hybrid_restore(self, seq):
        self.calls.append(("finish_in", seq.swap_generation))

    def discard_hybrid_checkpoint(self, seq):
        self.calls.append(("discard", seq.swap_generation))

    def discard_failed_hybrid_checkpoint(self, seq):
        self.calls.append(("discard_failed", seq.swap_generation))


def make_scheduler():
    Sequence.block_size = 16
    cfg = SimpleNamespace(
        max_num_seqs=2, max_num_batched_tokens=64, eos=-1,
        kvcache_block_size=16, num_kvcache_blocks=4,
        preemption_recovery="hybrid_swap", hybrid_swap_overflow="reject",
        enable_prefix_cache=False,
    )
    scheduler = Scheduler(cfg)
    transfer = FakeTransfer()
    scheduler.set_hybrid_swap_hooks(transfer)
    return scheduler, transfer


def test_source_blocks_stay_owned_until_d2h_then_restore_is_atomic():
    scheduler, transfer = make_scheduler()
    seq = Sequence(list(range(16)))
    seq.status = SequenceStatus.RUNNING
    seq.is_prefill = False
    scheduler.block_manager.allocate(seq, 0)
    seq.num_cached_tokens = 16
    source = list(seq.block_table)
    scheduler.running.append(seq)

    scheduler.running.remove(seq)
    scheduler.preempt(seq)
    assert seq.status is SequenceStatus.SWAPPING_OUT
    assert all(block_id in scheduler.block_manager.used_block_ids for block_id in source)
    assert transfer.calls == [("start_out", 1, seq.seq_id)]

    scheduler.poll_hybrid_transfers()
    assert seq.status is SequenceStatus.SWAPPING_OUT
    assert all(block_id in scheduler.block_manager.used_block_ids for block_id in source)

    transfer.out_ready = True
    scheduler.poll_hybrid_transfers()
    assert seq.status is SequenceStatus.SWAPPED
    assert not seq.block_table
    assert all(block_id not in scheduler.block_manager.used_block_ids for block_id in source)
    assert transfer.calls[-1] == ("release_source", 1)

    scheduler._start_one_hybrid_restore()
    assert seq.status is SequenceStatus.RESTORING
    assert seq not in scheduler.running
    transfer.in_ready = True
    scheduler.poll_hybrid_transfers()
    assert seq.status is SequenceStatus.RUNNING
    assert seq in scheduler.running
    assert transfer.calls[-1] == ("finish_in", 1)


def test_abort_during_d2h_defers_block_release_until_completion():
    scheduler, transfer = make_scheduler()
    seq = Sequence(list(range(16)))
    seq.status = SequenceStatus.RUNNING
    scheduler.block_manager.allocate(seq, 0)
    scheduler.running.append(seq)
    scheduler.running.remove(seq)
    scheduler.preempt(seq)
    source = list(seq.block_table)

    assert scheduler.abort(seq.seq_id)
    assert all(block_id in scheduler.block_manager.used_block_ids for block_id in source)
    transfer.out_ready = True
    scheduler.poll_hybrid_transfers()
    assert seq.status is SequenceStatus.FINISHED
    assert all(block_id not in scheduler.block_manager.used_block_ids for block_id in source)
    assert ("discard", 1) in transfer.calls


def _running_sequence(scheduler, token_ids):
    seq = Sequence(token_ids)
    seq.status = SequenceStatus.RUNNING
    seq.is_prefill = False
    scheduler.block_manager.allocate(seq, 0)
    seq.num_cached_tokens = len(token_ids)
    scheduler.running.append(seq)
    return seq


def test_overflow_recomputes_explicitly_and_counts_only_recompute_tokens():
    scheduler, transfer = make_scheduler()
    scheduler.hybrid_swap_overflow = "recompute"
    transfer.fail_start = True
    seq = _running_sequence(scheduler, list(range(16)))

    scheduler.running.remove(seq)
    scheduler.preempt(seq)

    assert seq.status is SequenceStatus.WAITING
    assert scheduler.waiting[0] is seq
    assert scheduler.stats.swap_overflow_recompute == 1
    assert scheduler.stats.swap_preemptions == 0
    assert scheduler.stats.preemptions == 1
    assert scheduler.stats.recomputed_prefill_tokens == 16
    assert not seq.block_table


def test_internal_start_error_is_not_disguised_as_capacity_overflow():
    scheduler, transfer = make_scheduler()
    scheduler.hybrid_swap_overflow = "recompute"
    transfer.start_error = RuntimeError("injected internal error")
    seq = _running_sequence(scheduler, list(range(16)))
    source = list(seq.block_table)
    scheduler.running.remove(seq)

    with pytest.raises(RuntimeError, match="injected internal error"):
        scheduler.preempt(seq)

    assert seq.status is SequenceStatus.RUNNING
    assert seq.block_table == source
    assert scheduler.stats.swap_overflow_recompute == 0
    assert scheduler.stats.recomputed_prefill_tokens == 0


def test_restore_queue_is_fifo_across_multiple_completed_checkpoints():
    scheduler, transfer = make_scheduler()
    first = _running_sequence(scheduler, list(range(16)))
    second = _running_sequence(scheduler, list(range(16, 32)))

    scheduler.running.remove(first)
    scheduler.preempt(first)
    scheduler.running.remove(second)
    scheduler.preempt(second)
    transfer.out_ready = True
    scheduler.poll_hybrid_transfers()

    assert list(scheduler.swapped) == [first, second]
    scheduler._start_one_hybrid_restore()
    assert first.status is SequenceStatus.RESTORING
    assert list(scheduler.swapped) == [second]
    transfer.in_ready = True
    scheduler.poll_hybrid_transfers()
    assert list(scheduler.running)[-1] is first

    scheduler._start_one_hybrid_restore()
    assert second.status is SequenceStatus.RESTORING
    assert not scheduler.swapped


def test_abort_during_restore_keeps_destination_reserved_until_h2d_completion():
    scheduler, transfer = make_scheduler()
    seq = _running_sequence(scheduler, list(range(16)))
    scheduler.running.remove(seq)
    scheduler.preempt(seq)
    transfer.out_ready = True
    scheduler.poll_hybrid_transfers()
    scheduler._start_one_hybrid_restore()
    destination = list(seq.block_table)

    assert scheduler.abort(seq.seq_id)
    assert seq.status is SequenceStatus.FINISHED
    assert all(block_id in scheduler.block_manager.used_block_ids for block_id in destination)
    transfer.in_ready = True
    scheduler.poll_hybrid_transfers()
    assert all(block_id not in scheduler.block_manager.used_block_ids for block_id in destination)
    assert ("discard", 1) in transfer.calls


def test_d2h_failure_cleans_source_blocks_and_checkpoint_lease():
    scheduler, transfer = make_scheduler()
    seq = _running_sequence(scheduler, list(range(16)))
    source = list(seq.block_table)
    scheduler.running.remove(seq)
    scheduler.preempt(seq)
    transfer.fail_poll_out = True

    with pytest.raises(RuntimeError, match="D2H failed"):
        scheduler.poll_hybrid_transfers()

    assert seq.status is SequenceStatus.FINISHED
    assert seq not in scheduler.swapping_out
    assert all(block_id not in scheduler.block_manager.used_block_ids for block_id in source)
    assert ("discard_failed", 1) in transfer.calls
    assert scheduler.drain_dead_seq_ids() == [seq.seq_id]
    assert scheduler.stats.swap_failures == 1


def test_unstoppable_cuda_stream_quarantines_scheduler_without_releasing_source():
    scheduler, transfer = make_scheduler()
    seq = _running_sequence(scheduler, list(range(16)))
    source = list(seq.block_table)
    scheduler.running.remove(seq)
    scheduler.preempt(seq)
    transfer.quarantine_poll_out = True

    with pytest.raises(HybridTransferQuarantined, match="did not stop"):
        scheduler.poll_hybrid_transfers()

    assert seq.status is SequenceStatus.SWAPPING_OUT
    assert seq in scheduler.swapping_out
    assert seq.block_table == source
    assert all(block_id in scheduler.block_manager.used_block_ids for block_id in source)
    assert not any(call[0].startswith("discard") for call in transfer.calls)
    assert scheduler.stats.swap_failures == 1
    with pytest.raises(RuntimeError, match="已隔离"):
        scheduler.schedule()


def test_h2d_failure_cleans_reserved_destination_and_checkpoint_lease():
    scheduler, transfer = make_scheduler()
    seq = _running_sequence(scheduler, list(range(16)))
    scheduler.running.remove(seq)
    scheduler.preempt(seq)
    transfer.out_ready = True
    scheduler.poll_hybrid_transfers()
    scheduler._start_one_hybrid_restore()
    destination = list(seq.block_table)
    transfer.fail_poll_in = True

    with pytest.raises(RuntimeError, match="H2D failed"):
        scheduler.poll_hybrid_transfers()

    assert seq.status is SequenceStatus.FINISHED
    assert seq not in scheduler.restoring
    assert all(block_id not in scheduler.block_manager.used_block_ids for block_id in destination)
    assert ("discard_failed", 1) in transfer.calls
    assert scheduler.drain_dead_seq_ids() == [seq.seq_id]
    assert scheduler.stats.swap_failures == 1


def test_source_release_failure_rolls_back_before_fatal_cleanup():
    scheduler, transfer = make_scheduler()
    seq = _running_sequence(scheduler, list(range(16)))
    source = list(seq.block_table)
    scheduler.running.remove(seq)
    scheduler.preempt(seq)
    transfer.out_ready = True
    transfer.fail_release_source = True

    with pytest.raises(RuntimeError, match="stale source slot"):
        scheduler.poll_hybrid_transfers()

    assert seq.status is SequenceStatus.FINISHED
    assert seq not in scheduler.swapping_out
    assert not seq.block_table
    assert all(block_id not in scheduler.block_manager.used_block_ids for block_id in source)
    assert ("discard_failed", 1) in transfer.calls
    assert scheduler.drain_dead_seq_ids() == [seq.seq_id]
    assert scheduler.stats.swap_failures == 1


def test_pending_fifo_restore_blocks_fresh_waiting_admission():
    scheduler, transfer = make_scheduler()
    swapped = _running_sequence(scheduler, list(range(16)))
    scheduler.running.remove(swapped)
    scheduler.preempt(swapped)
    transfer.out_ready = True
    scheduler.poll_hybrid_transfers()
    waiting = Sequence(list(range(16, 32)))
    scheduler.waiting.append(waiting)

    scheduled, is_prefill = scheduler.schedule()

    assert scheduled == []
    assert not is_prefill
    assert swapped.status is SequenceStatus.RESTORING
    assert waiting.status is SequenceStatus.WAITING
    assert not waiting.block_table


def test_restore_uses_frozen_source_blocks_when_uncached_token_opens_new_page():
    scheduler, transfer = make_scheduler()
    seq = Sequence(list(range(32)))
    seq.status = SequenceStatus.RUNNING
    # 完整 prefill 的首个 output 已追加，但下一轮 decode 尚未把该标志切成 False。
    seq.is_prefill = True
    scheduler.block_manager.allocate(seq, 0)
    seq.num_cached_tokens = 32
    seq.append_token(99)
    scheduler.running.append(seq)
    assert seq.num_blocks == 3
    assert len(seq.block_table) == 2

    scheduler.running.remove(seq)
    scheduler.preempt(seq)
    assert seq.swap_num_blocks == 2
    transfer.out_ready = True
    scheduler.poll_hybrid_transfers()
    scheduler._start_one_hybrid_restore()
    assert len(seq.block_table) == 2
    transfer.in_ready = True
    scheduler.poll_hybrid_transfers()

    assert seq.status is SequenceStatus.RUNNING
    assert seq.swap_num_blocks == 0
    scheduled, is_prefill = scheduler.schedule()
    assert not is_prefill
    assert scheduled == [seq]
    assert len(seq.block_table) == 3


def test_fifo_restore_keeps_append_headroom_for_running_boundary_request():
    scheduler, transfer = make_scheduler()
    sequences = []
    for offset in (0, 100):
        seq = Sequence(list(range(offset, offset + 32)))
        seq.status = SequenceStatus.RUNNING
        seq.is_prefill = False
        scheduler.block_manager.allocate(seq, 0)
        seq.num_cached_tokens = 32
        seq.append_token(offset + 99)
        sequences.append(seq)

    for seq in sequences:
        scheduler.preempt(seq)
    transfer.out_ready = True
    scheduler.poll_hybrid_transfers()
    assert list(scheduler.swapped) == sequences

    scheduler._start_one_hybrid_restore()
    transfer.in_ready = True
    scheduler.poll_hybrid_transfers()
    first, second = sequences
    assert first.status is SequenceStatus.RUNNING
    assert second.status is SequenceStatus.SWAPPED

    scheduler._start_one_hybrid_restore()
    assert second.status is SequenceStatus.SWAPPED
    scheduled, is_prefill = scheduler.schedule()
    assert not is_prefill
    assert scheduled == [first]
    assert len(first.block_table) == 3
    assert second.status is SequenceStatus.SWAPPED


def test_restored_chunked_prefill_reenters_waiting_for_its_uncached_suffix():
    scheduler, transfer = make_scheduler()
    seq = Sequence(list(range(32)))
    scheduler.block_manager.allocate(seq, 0)
    seq.num_cached_tokens = 16
    seq.is_prefill = True
    scheduler.waiting.append(seq)

    scheduler.waiting.remove(seq)
    scheduler.preempt(seq)
    transfer.out_ready = True
    scheduler.poll_hybrid_transfers()
    scheduler._start_one_hybrid_restore()
    transfer.in_ready = True
    scheduler.poll_hybrid_transfers()

    assert seq.status is SequenceStatus.WAITING
    assert scheduler.waiting[0] is seq
    scheduled, is_prefill = scheduler.schedule()
    assert is_prefill
    assert scheduled == [seq]
    assert seq.num_scheduled_tokens == 16


def test_out_of_order_d2h_completion_publishes_each_checkpoint_independently():
    """乱序 completion：先完成的 checkpoint 先进 SWAPPED，另一条仍持有 source。"""
    scheduler, transfer = make_scheduler()
    first = _running_sequence(scheduler, list(range(16)))
    second = _running_sequence(scheduler, list(range(16, 32)))
    scheduler.running.remove(first)
    scheduler.preempt(first)
    scheduler.running.remove(second)
    scheduler.preempt(second)
    first_source = list(first.block_table)

    transfer.ready_out_ids.add(second.seq_id)
    scheduler.poll_hybrid_transfers()

    assert second.status is SequenceStatus.SWAPPED
    assert first.status is SequenceStatus.SWAPPING_OUT
    assert list(scheduler.swapped) == [second]
    assert first.block_table == first_source
    assert all(block_id in scheduler.block_manager.used_block_ids for block_id in first_source)

    transfer.ready_out_ids.add(first.seq_id)
    scheduler.poll_hybrid_transfers()

    # restore FIFO 跟随 D2H 完成顺序，不是抢占顺序。
    assert list(scheduler.swapped) == [second, first]
    assert all(block_id not in scheduler.block_manager.used_block_ids for block_id in first_source)
    assert scheduler.stats.swapped_requests_peak == 2


def test_out_of_order_h2d_completion_returns_only_the_ready_request():
    scheduler, transfer = make_scheduler()
    first = _running_sequence(scheduler, list(range(16)))
    second = _running_sequence(scheduler, list(range(16, 32)))
    for seq in (first, second):
        scheduler.running.remove(seq)
        scheduler.preempt(seq)
    transfer.out_ready = True
    scheduler.poll_hybrid_transfers()

    # 两条同时 RESTORING，只让后发起的先完成。
    scheduler._start_one_hybrid_restore()
    scheduler._start_one_hybrid_restore()
    assert list(scheduler.restoring) == [first, second]

    transfer.ready_in_ids.add(second.seq_id)
    scheduler.poll_hybrid_transfers()

    assert second.status is SequenceStatus.RUNNING
    assert first.status is SequenceStatus.RESTORING
    assert list(scheduler.restoring) == [first]
    assert list(scheduler.running) == [second]

    transfer.ready_in_ids.add(first.seq_id)
    scheduler.poll_hybrid_transfers()
    assert list(scheduler.running) == [second, first]
    assert not scheduler.restoring


def test_reject_overflow_propagates_error_without_touching_source_ownership():
    scheduler, transfer = make_scheduler()
    assert scheduler.hybrid_swap_overflow == "reject"
    transfer.fail_start = True
    seq = _running_sequence(scheduler, list(range(16)))
    source = list(seq.block_table)
    scheduler.running.remove(seq)

    with pytest.raises(RuntimeError, match="checkpoint pool exhausted"):
        scheduler.preempt(seq)

    assert seq.status is SequenceStatus.RUNNING
    assert seq.block_table == source
    assert all(block_id in scheduler.block_manager.used_block_ids for block_id in source)
    assert not scheduler.swapping_out and not scheduler.swapped
    assert scheduler.stats.swap_preemptions == 0
    assert scheduler.stats.swap_overflow_recompute == 0
    assert scheduler.stats.recomputed_prefill_tokens == 0


def test_recompute_default_never_touches_swap_queues_or_hooks():
    """默认 recompute 配置的统计与行为必须与 swap 接线前一致。"""
    Sequence.block_size = 16
    cfg = SimpleNamespace(
        max_num_seqs=2, max_num_batched_tokens=64, eos=-1,
        kvcache_block_size=16, num_kvcache_blocks=4,
        preemption_recovery="recompute", hybrid_swap_overflow="recompute",
        enable_prefix_cache=False,
    )
    scheduler = Scheduler(cfg)
    with pytest.raises(ValueError, match="recompute 配置不能绑定"):
        scheduler.set_hybrid_swap_hooks(FakeTransfer())

    seq = _running_sequence(scheduler, list(range(16)))
    source = list(seq.block_table)
    scheduler.running.remove(seq)
    scheduler.preempt(seq)

    assert seq.status is SequenceStatus.WAITING
    assert seq.swap_generation == 0
    assert not seq.block_table
    assert all(block_id not in scheduler.block_manager.used_block_ids for block_id in source)
    assert scheduler.stats.preemptions == 1
    assert scheduler.stats.recomputed_prefill_tokens == 16
    assert scheduler.stats.swap_preemptions == 0
    assert scheduler.stats.swap_failures == 0
    assert not scheduler.swapping_out and not scheduler.swapped and not scheduler.restoring
    # 没有绑定 hooks 时轮询必须是纯 no-op，而不是断言失败。
    scheduler.poll_hybrid_transfers()
    scheduler._start_one_hybrid_restore()


def test_second_swap_of_same_sequence_uses_a_fresh_generation():
    """H1：同一 seq_id 的第二次 checkpoint 必须是新 generation。"""
    scheduler, transfer = make_scheduler()
    seq = _running_sequence(scheduler, list(range(16)))
    for expected_generation in (1, 2):
        if seq not in scheduler.running:
            scheduler.running.append(seq)
        scheduler.running.remove(seq)
        scheduler.preempt(seq)
        assert seq.swap_generation == expected_generation
        assert transfer.calls[-1] == ("start_out", expected_generation, seq.seq_id)
        transfer.out_ready = True
        scheduler.poll_hybrid_transfers()
        assert transfer.calls[-1] == ("release_source", expected_generation)
        transfer.out_ready = False
        scheduler._start_one_hybrid_restore()
        transfer.in_ready = True
        scheduler.poll_hybrid_transfers()
        transfer.in_ready = False
        assert seq.status is SequenceStatus.RUNNING
        assert transfer.calls[-1] == ("finish_in", expected_generation)

    assert scheduler.stats.swap_preemptions == 2
    assert scheduler.stats.swap_failures == 0
    assert scheduler.stats.recomputed_prefill_tokens == 0
    assert [call for call in transfer.calls if call[0].startswith("discard")] == []


def test_abort_before_d2h_completion_does_not_leak_across_generations():
    """旧 generation 的 abort 记录不能吞掉同一 seq_id 之后的 checkpoint。"""
    scheduler, transfer = make_scheduler()
    seq = _running_sequence(scheduler, list(range(16)))
    scheduler.running.remove(seq)
    scheduler.preempt(seq)
    assert scheduler.abort(seq.seq_id)
    assert scheduler._swap_aborted == {(seq.seq_id, 1)}

    transfer.out_ready = True
    scheduler.poll_hybrid_transfers()

    assert not scheduler._swap_aborted
    assert not scheduler.swapping_out and not scheduler.swapped
    assert scheduler.drain_dead_seq_ids() == [seq.seq_id]
