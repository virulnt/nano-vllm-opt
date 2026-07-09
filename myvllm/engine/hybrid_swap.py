"""Qwen3.5 hybrid-state checkpoint transfer owned by the rank-0 ModelRunner.

A checkpoint is intentionally a raw-storage snapshot: paged KV payload/scale pages and
GDN conv/recurrent state cross the host boundary without quantization or conversion.
The scheduler owns request state transitions; this module owns CUDA streams, events and
leases.  Neither side may publish a half-restored checkpoint.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from time import monotonic

import torch

from myvllm.engine.hybrid_state import HybridStatePool


class HybridTransferQuarantined(RuntimeError):
    """CUDA stream 无法确认停止；相关 storage 必须保留到 engine teardown。"""


class TransferPhase(Enum):
    SWAPPING_OUT = auto()
    SWAPPED = auto()
    RESTORING = auto()
    FAILED = auto()


@dataclass
class HybridStateCheckpoint:
    """One generation-bound raw checkpoint and its bounded pool lease."""

    seq_id: int
    generation: int
    lease: int
    num_blocks: int
    source_slot: int
    phase: TransferPhase
    created_at: float
    source_blocks: tuple[int, ...]
    destination_blocks: tuple[int, ...] = ()
    destination_slot: int | None = None
    source_released: bool = False
    event: torch.cuda.Event | None = None
    error: BaseException | None = None
    swap_out_started_at: float | None = None
    swap_out_ready_at: float | None = None
    restore_started_at: float | None = None
    restore_ready_at: float | None = None
    cleanup_ready: bool = False


class HybridSwapManager:
    """Preallocated pinned/staging pools for Qwen3.5 request-state transfers.

    Every public operation verifies ``(seq_id, generation)`` before touching a lease.
    This prevents an old CUDA event from releasing a slot reused by a later request with
    the same sequence id.  The manager never synchronizes the CPU in normal operation.
    """

    def __init__(
        self,
        payload: torch.Tensor,
        scale_cache: torch.Tensor | None,
        state_pool: HybridStatePool,
        max_checkpoints: int,
        max_blocks_per_checkpoint: int,
    ) -> None:
        if payload.device.type != "cuda":
            raise ValueError("HybridSwapManager 只支持 CUDA KV cache")
        if max_checkpoints < 1 or max_blocks_per_checkpoint < 1:
            raise ValueError("hybrid swap checkpoint 容量和 block 容量必须 >= 1")
        self.payload = payload
        self.scale_cache = scale_cache
        self.state_pool = state_pool
        self.max_checkpoints = max_checkpoints
        self.max_blocks_per_checkpoint = max_blocks_per_checkpoint
        self.copy_stream = torch.cuda.Stream(device=payload.device)
        self._records: dict[tuple[int, int], HybridStateCheckpoint] = {}
        self._free_leases = list(range(max_checkpoints - 1, -1, -1))
        self._compute_events = [torch.cuda.Event() for _ in range(max_checkpoints)]
        self._transfer_events = [torch.cuda.Event() for _ in range(max_checkpoints)]
        self.index_staging = torch.empty(
            (max_checkpoints, max_blocks_per_checkpoint), dtype=torch.int64, device=payload.device
        )
        self.index_host = torch.empty(
            (max_checkpoints, max_blocks_per_checkpoint), dtype=torch.int64, device="cpu", pin_memory=True
        )

        # Staging is a bounded gather/scatter workspace.  Pinned tensors are persistent
        # so a request never allocates host memory in the scheduler hot path.
        page_shape = tuple(payload.shape[:2]) + (max_blocks_per_checkpoint,) + tuple(payload.shape[3:])
        self.payload_staging = torch.empty(
            (max_checkpoints, *page_shape), dtype=payload.dtype, device=payload.device
        )
        self.payload_host = torch.empty(
            (max_checkpoints, *page_shape), dtype=payload.dtype, device="cpu", pin_memory=True
        )
        if scale_cache is None:
            self.scale_staging = self.scale_host = None
        else:
            scale_shape = tuple(scale_cache.shape[:2]) + (max_blocks_per_checkpoint,) + tuple(scale_cache.shape[3:])
            self.scale_staging = torch.empty(
                (max_checkpoints, *scale_shape), dtype=scale_cache.dtype, device=payload.device
            )
            self.scale_host = torch.empty(
                (max_checkpoints, *scale_shape), dtype=scale_cache.dtype, device="cpu", pin_memory=True
            )
        self.conv_staging = torch.empty(
            (max_checkpoints, *state_pool.conv_states.shape[:1], *state_pool.conv_states.shape[2:]),
            dtype=state_pool.conv_states.dtype,
            device=payload.device,
        )
        self.conv_host = torch.empty_like(self.conv_staging, device="cpu", pin_memory=True)
        self.recurrent_staging = torch.empty(
            (max_checkpoints, *state_pool.recurrent_states.shape[:1], *state_pool.recurrent_states.shape[2:]),
            dtype=torch.float32,
            device=payload.device,
        )
        self.recurrent_host = torch.empty_like(self.recurrent_staging, device="cpu", pin_memory=True)

    @property
    def active_count(self) -> int:
        return len(self._records)

    def _record(self, seq_id: int, generation: int) -> HybridStateCheckpoint:
        record = self._records.get((seq_id, generation))
        if record is None:
            raise RuntimeError(f"没有 seq={seq_id}, generation={generation} 的 hybrid checkpoint")
        return record

    def _acquire_lease(self) -> int:
        if not self._free_leases:
            raise RuntimeError("hybrid swap checkpoint pool 已耗尽")
        return self._free_leases.pop()

    def _release_lease(self, record: HybridStateCheckpoint) -> None:
        self._records.pop((record.seq_id, record.generation), None)
        self._free_leases.append(record.lease)

    def _mark_failed(self, record: HybridStateCheckpoint, error: BaseException) -> None:
        """让失败前已排队的 copy 汇入同一 event，cleanup 只能在其完成后发生。"""
        record.error = error
        record.phase = TransferPhase.FAILED
        try:
            with torch.cuda.stream(self.copy_stream):
                record.event = self._transfer_events[record.lease]
                record.event.record(self.copy_stream)
        except (RuntimeError, TypeError, ValueError):
            # CUDA stream 已报告错误后 scheduler 会清理 host ownership 并继续抛错，
            # 不会再调度模型计算或复用对应 GPU storage。
            record.event = None

    def _confirm_failed_stream_stopped(self, record: HybridStateCheckpoint) -> None:
        try:
            self.copy_stream.synchronize()
        except RuntimeError as error:
            record.error = error
            raise HybridTransferQuarantined(
                f"seq={record.seq_id}, generation={record.generation} 的 CUDA copy stream 无法确认停止"
            ) from error
        record.cleanup_ready = True

    def _failed_copy_ready(self, record: HybridStateCheckpoint) -> bool:
        if record.cleanup_ready:
            return True
        if record.event is None:
            self._confirm_failed_stream_stopped(record)
            return True
        try:
            ready = record.event.query()
        except RuntimeError as error:
            record.error = error
            self._confirm_failed_stream_stopped(record)
            return True
        record.cleanup_ready = ready
        return ready

    def _fill_indexes(self, lease: int, block_ids: list[int]) -> torch.Tensor:
        for offset, block_id in enumerate(block_ids):
            self.index_host[lease, offset] = block_id
        indexes = self.index_staging[lease, : len(block_ids)]
        indexes.copy_(self.index_host[lease, : len(block_ids)], non_blocking=True)
        return indexes

    def start_swap_out(self, seq_id: int, generation: int, block_ids: list[int]) -> HybridStateCheckpoint:
        """Queue a whole-state D2H copy without releasing source resources."""
        if len(block_ids) > self.max_blocks_per_checkpoint:
            raise RuntimeError(
                f"seq {seq_id} 需要 {len(block_ids)} KV blocks，checkpoint 上限为 {self.max_blocks_per_checkpoint}"
            )
        if not block_ids:
            raise ValueError("hybrid swap 不能 checkpoint 空 KV block table")
        key = (seq_id, generation)
        if key in self._records:
            raise RuntimeError(f"seq {seq_id} generation {generation} 已有 checkpoint")
        lease = self._acquire_lease()
        source_slot = self.state_pool.slot_for(seq_id)
        record = HybridStateCheckpoint(
            seq_id=seq_id,
            generation=generation,
            lease=lease,
            num_blocks=len(block_ids),
            source_slot=source_slot,
            source_blocks=tuple(block_ids),
            phase=TransferPhase.SWAPPING_OUT,
            created_at=monotonic(),
            swap_out_started_at=monotonic(),
        )
        self._records[key] = record
        try:
            compute_done = self._compute_events[lease]
            compute_done.record(torch.cuda.current_stream(self.payload.device))
            with torch.cuda.stream(self.copy_stream):
                self.copy_stream.wait_event(compute_done)
                indexes = self._fill_indexes(lease, block_ids)
                torch.index_select(
                    self.payload,
                    2,
                    indexes,
                    out=self.payload_staging[lease, :, :, : record.num_blocks],
                )
                self.payload_host[lease, :, :, : record.num_blocks].copy_(
                    self.payload_staging[lease, :, :, : record.num_blocks], non_blocking=True
                )
                if self.scale_cache is not None:
                    assert self.scale_staging is not None and self.scale_host is not None
                    torch.index_select(
                        self.scale_cache,
                        2,
                        indexes,
                        out=self.scale_staging[lease, :, :, : record.num_blocks],
                    )
                    self.scale_host[lease, :, :, : record.num_blocks].copy_(
                        self.scale_staging[lease, :, :, : record.num_blocks], non_blocking=True
                    )
                self.conv_staging[lease].copy_(self.state_pool.conv_states[:, source_slot], non_blocking=True)
                self.conv_host[lease].copy_(self.conv_staging[lease], non_blocking=True)
                self.recurrent_staging[lease].copy_(self.state_pool.recurrent_states[:, source_slot], non_blocking=True)
                self.recurrent_host[lease].copy_(self.recurrent_staging[lease], non_blocking=True)
                record.event = self._transfer_events[lease]
                record.event.record(self.copy_stream)
        except (RuntimeError, TypeError, ValueError) as error:
            self._mark_failed(record, error)
        return record

    def poll_swap_out(self, seq_id: int, generation: int) -> bool:
        """Publish D2H readiness only when all KV and GDN copies share a completed event."""
        record = self._record(seq_id, generation)
        if record.phase is TransferPhase.FAILED:
            if not self._failed_copy_ready(record):
                return False
            raise RuntimeError("hybrid swap D2H 失败") from record.error
        if record.phase is not TransferPhase.SWAPPING_OUT:
            return record.phase is TransferPhase.SWAPPED
        assert record.event is not None
        try:
            ready = record.event.query()
        except RuntimeError as error:
            record.error = error
            record.phase = TransferPhase.FAILED
            self._confirm_failed_stream_stopped(record)
            raise RuntimeError("hybrid swap D2H 失败") from error
        if not ready:
            return False
        record.phase = TransferPhase.SWAPPED
        record.swap_out_ready_at = monotonic()
        record.cleanup_ready = True
        return True

    def release_source(self, seq_id: int, generation: int) -> None:
        """Release the old GDN slot after (and only after) D2H completion."""
        record = self._record(seq_id, generation)
        if record.phase is not TransferPhase.SWAPPED:
            raise RuntimeError("D2H 未完成时不能释放 hybrid swap source state")
        if record.source_released:
            raise RuntimeError("hybrid swap source state 已释放")
        self.state_pool.release_slot(seq_id, record.source_slot)
        record.source_released = True

    def start_restore(self, seq_id: int, generation: int, block_ids: list[int]) -> HybridStateCheckpoint:
        """Reserve new resources and queue complete H2D plus KV scatter."""
        record = self._record(seq_id, generation)
        if record.phase is not TransferPhase.SWAPPED:
            raise RuntimeError("只有完整 SWAPPED checkpoint 可以恢复")
        if len(block_ids) != record.num_blocks:
            raise ValueError(f"restore block 数应为 {record.num_blocks}，实际 {len(block_ids)}")
        destination_slot = self.state_pool.reserve_slot(seq_id)
        record.destination_blocks = tuple(block_ids)
        record.destination_slot = destination_slot
        record.phase = TransferPhase.RESTORING
        record.restore_started_at = monotonic()
        record.cleanup_ready = False
        try:
            compute_done = self._compute_events[record.lease]
            compute_done.record(torch.cuda.current_stream(self.payload.device))
            with torch.cuda.stream(self.copy_stream):
                self.copy_stream.wait_event(compute_done)
                indexes = self._fill_indexes(record.lease, block_ids)
                self.payload_staging[record.lease, :, :, : record.num_blocks].copy_(
                    self.payload_host[record.lease, :, :, : record.num_blocks], non_blocking=True
                )
                # CUDA has no float8 index_copy_ kernel.  Copy raw storage so FP8 remains
                # lossless and every payload dtype shares the checkpoint byte contract.
                self.payload.view(torch.uint8).index_copy_(
                    2,
                    indexes,
                    self.payload_staging[record.lease, :, :, : record.num_blocks].view(torch.uint8),
                )
                if self.scale_cache is not None:
                    assert self.scale_staging is not None and self.scale_host is not None
                    self.scale_staging[record.lease, :, :, : record.num_blocks].copy_(
                        self.scale_host[record.lease, :, :, : record.num_blocks], non_blocking=True
                    )
                    self.scale_cache.index_copy_(
                        2, indexes, self.scale_staging[record.lease, :, :, : record.num_blocks]
                    )
                self.conv_staging[record.lease].copy_(self.conv_host[record.lease], non_blocking=True)
                self.state_pool.conv_states[:, destination_slot].copy_(self.conv_staging[record.lease], non_blocking=True)
                self.recurrent_staging[record.lease].copy_(self.recurrent_host[record.lease], non_blocking=True)
                self.state_pool.recurrent_states[:, destination_slot].copy_(
                    self.recurrent_staging[record.lease], non_blocking=True
                )
                record.event = self._transfer_events[record.lease]
                record.event.record(self.copy_stream)
        except (RuntimeError, TypeError, ValueError) as error:
            self._mark_failed(record, error)
        return record

    def poll_restore(self, seq_id: int, generation: int) -> bool:
        """Return ready only after KV and GDN H2D/scatter completion has joined."""
        record = self._record(seq_id, generation)
        if record.phase is TransferPhase.FAILED:
            if not self._failed_copy_ready(record):
                return False
            raise RuntimeError("hybrid swap H2D 失败") from record.error
        if record.phase is not TransferPhase.RESTORING:
            return False
        assert record.event is not None
        try:
            ready = record.event.query()
        except RuntimeError as error:
            record.error = error
            record.phase = TransferPhase.FAILED
            self._confirm_failed_stream_stopped(record)
            raise RuntimeError("hybrid swap H2D 失败") from error
        if not ready:
            return False
        record.restore_ready_at = monotonic()
        record.cleanup_ready = True
        return True

    def wait_for_restore(self, seq_id: int, generation: int) -> None:
        """Make the next compute step observe the complete restored checkpoint."""
        record = self._record(seq_id, generation)
        if record.phase is not TransferPhase.RESTORING or record.event is None:
            raise RuntimeError("没有待计算流等待的 hybrid restore event")
        torch.cuda.current_stream(self.payload.device).wait_event(record.event)

    def complete_restore(self, seq_id: int, generation: int) -> None:
        record = self._record(seq_id, generation)
        if record.phase is not TransferPhase.RESTORING or record.restore_ready_at is None:
            raise RuntimeError("H2D 未完成时不能消费 hybrid checkpoint")
        self._release_lease(record)

    def discard_after_completion(self, seq_id: int, generation: int) -> None:
        """Abort/error cleanup; callers must poll the in-flight event before invoking."""
        record = self._record(seq_id, generation)
        if record.phase is TransferPhase.FAILED:
            self.discard_failed_after_completion(seq_id, generation)
            return
        if record.phase is TransferPhase.SWAPPING_OUT:
            if not self.poll_swap_out(seq_id, generation):
                raise RuntimeError("D2H 尚在飞行，不能丢弃 source resource")
        elif record.phase is TransferPhase.RESTORING:
            if not self.poll_restore(seq_id, generation):
                raise RuntimeError("H2D 尚在飞行，不能丢弃 destination resource")
            assert record.destination_slot is not None
            self.state_pool.release_slot(seq_id, record.destination_slot)
        elif record.phase is TransferPhase.SWAPPED:
            pass
        if record.phase is TransferPhase.SWAPPED and not record.source_released:
            # Source can still be owned when an abort raced with D2H completion.
            self.state_pool.release_slot(seq_id, record.source_slot)
            record.source_released = True
        self._release_lease(record)

    def discard_failed_after_completion(self, seq_id: int, generation: int) -> None:
        """Fatal transfer/source-release cleanup，不释放身份已变化的 GDN slot。"""
        record = self._record(seq_id, generation)
        if record.phase not in (TransferPhase.FAILED, TransferPhase.SWAPPED):
            raise RuntimeError(f"hybrid transfer phase={record.phase.name} 不能走失败清理")
        if not self._failed_copy_ready(record):
            raise RuntimeError("失败的 hybrid transfer 尚在飞行，不能回收资源")
        if record.destination_slot is not None:
            self.state_pool.release_slot_if_owned(seq_id, record.destination_slot)
        elif not record.source_released:
            self.state_pool.release_slot_if_owned(seq_id, record.source_slot)
            record.source_released = True
        self._release_lease(record)

    def checkpoint_bytes(self, seq_id: int, generation: int) -> dict[str, int]:
        record = self._record(seq_id, generation)
        blocks = record.num_blocks
        result = {
            "kv_payload": self.payload[:, :, :blocks].numel() * self.payload.element_size(),
            "gdn_conv": self.conv_host[record.lease].numel() * self.conv_host.element_size(),
            "gdn_recurrent": self.recurrent_host[record.lease].numel() * self.recurrent_host.element_size(),
        }
        result["kv_scale"] = (
            0
            if self.scale_host is None
            else self.scale_host[record.lease, :, :, :blocks].numel() * self.scale_host.element_size()
        )
        result["total"] = sum(result.values())
        return result
