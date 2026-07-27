"""Scheduler Protocol 到 GPUWorker 公开方法的 typed 适配层。"""

from __future__ import annotations

from myvllm.engine.kv.eviction import EvictionStats
from myvllm.engine.sequence import Sequence
from myvllm.engine.worker import GPUWorker


class RuntimeClient:
    """实现 hybrid swap/prefix hooks：把 ``Sequence`` 翻译成 worker 参数，并集中记账传输字节。"""

    def __init__(self, worker: GPUWorker, stats: EvictionStats) -> None:
        self.worker = worker
        self.stats = stats

    def start_hybrid_swap_out(self, seq: Sequence) -> None:
        bytes_by_part = self.worker.start_hybrid_swap_out(seq.seq_id, seq.swap_generation, list(seq.block_table))
        self.stats.swap_out_bytes += bytes_by_part["total"]

    def poll_hybrid_swap_out(self, seq: Sequence) -> bool:
        return self.worker.poll_hybrid_swap_out(seq.seq_id, seq.swap_generation)

    def release_hybrid_swap_source(self, seq: Sequence) -> None:
        self.worker.release_hybrid_swap_source(seq.seq_id, seq.swap_generation)

    def start_hybrid_restore(self, seq: Sequence, h2d_blocks: list[bool]) -> None:
        h2d_bytes = self.worker.start_hybrid_restore(
            seq.seq_id, seq.swap_generation, list(seq.block_table), list(h2d_blocks)
        )
        self.stats.swap_in_bytes += h2d_bytes

    def poll_hybrid_restore(self, seq: Sequence) -> bool:
        return self.worker.poll_hybrid_restore(seq.seq_id, seq.swap_generation)

    def finish_hybrid_restore(self, seq: Sequence) -> None:
        self.worker.finish_hybrid_restore(seq.seq_id, seq.swap_generation)

    def discard_hybrid_checkpoint(self, seq: Sequence) -> None:
        self.worker.discard_hybrid_checkpoint(seq.seq_id, seq.swap_generation)

    def discard_failed_hybrid_checkpoint(self, seq: Sequence) -> None:
        self.worker.discard_failed_hybrid_checkpoint(seq.seq_id, seq.swap_generation)

    def prefix_capture_available(self) -> bool:
        return self.worker.prefix_capture_available()

    def start_prefix_capture(self, seq_id: int, host_slot: int) -> bool:
        return self.worker.start_prefix_capture(seq_id, host_slot)

    def poll_prefix_capture(self, host_slot: int) -> bool:
        return self.worker.poll_prefix_capture(host_slot)

    def release_prefix_capture(self, host_slot: int) -> None:
        self.worker.release_prefix_capture(host_slot)

    def prefix_staging_free(self) -> int:
        return self.worker.prefix_staging_free()

    def start_prefix_demotion(self, checkpoint_slot: int, host_slot: int) -> bool:
        return self.worker.start_prefix_demotion(checkpoint_slot, host_slot)

    def prefix_restore_available(self) -> bool:
        return self.worker.prefix_restore_available()

    def start_prefix_restore(self, seq_id: int, host_slot: int, backfill_slot: int = -1) -> bool:
        return self.worker.start_prefix_restore(seq_id, host_slot, backfill_slot)

    def poll_prefix_restore(self, seq_id: int, host_slot: int) -> bool:
        return self.worker.poll_prefix_restore(seq_id, host_slot)

    def order_prefix_restore_before_compute(self, seq_id: int, host_slot: int) -> None:
        self.worker.order_prefix_restore_before_compute(seq_id, host_slot)

    def release_prefix_restore(self, seq_id: int, host_slot: int) -> None:
        self.worker.release_prefix_restore(seq_id, host_slot)

    def cancel_prefix_restore(self, seq_id: int, host_slot: int) -> None:
        self.worker.cancel_prefix_restore(seq_id, host_slot)
