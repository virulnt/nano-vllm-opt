"""Qwen3.5 hybrid-state checkpoint transfer owned by the rank-0 ModelRunner.

A checkpoint is intentionally a raw-storage snapshot: paged KV payload/scale pages and
GDN conv/recurrent state cross the host boundary without quantization or conversion.
The scheduler owns request state transitions; this module owns CUDA streams, events and
leases.  Neither side may publish a half-restored checkpoint.

The two halves have different geometry and are moved differently.  Paged KV is divisible
along the token axis, so it streams through one bounded staging chunk and a pinned host
chunk pool whose cost tracks the request's real context length.  GDN state is a single
prefix point -- one indivisible 49.5 MiB blob per request regardless of context -- so it
moves whole, per lease.  Chunking changes only the *copy* granularity: both halves still
join one completion event, so the checkpoint is still published atomically at one token
boundary (H2/H3).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from time import monotonic

import torch

from myvllm.engine.hybrid_state import HybridStatePool


def kv_chunk_bytes(payload: torch.Tensor, scale_cache: torch.Tensor | None, chunk_blocks: int) -> int:
    """一个 host KV chunk 的字节数，含同搬运的 scale 页。

    Config 用字节表达 host tier 预算，本模块用 chunk 计数执行；两者的换算只在这里
    发生，避免预算除法与真实分配走不同的几何。
    """
    per_block = payload[:, :, 0].numel() * payload.element_size()
    if scale_cache is not None:
        per_block += scale_cache[:, :, 0].numel() * scale_cache.element_size()
    return per_block * chunk_blocks


def chunk_blocks_for_budget(
    payload: torch.Tensor,
    scale_cache: torch.Tensor | None,
    chunk_bytes: int,
    max_blocks_per_checkpoint: int,
) -> int:
    """把 chunk 的字节预算换算成块数。

    被约束的是 GPU staging 的字节数。单个 KV block 的字节数随 ``kvcache_block_size``
    变化（Qwen3.5 的 fp16 KV 强制 256，是默认 16 的十六倍），所以直接用块数表达预算
    会让同一个默认值在不同 block size 下相差同样的倍数。至多不超过一个满长度
    checkpoint——再大的预算也没有东西可搬。

    预算装不下一个 block 时**显式失败**。搬运的最小单位就是一个 block，向上取整到一块
    会让实际 staging 超出用户给的字节数（block 8 MiB 时，4 MiB 的预算仍会分配 8 MiB），
    「staging 受 chunk_bytes 严格约束」这个契约随之失效。host tier 那一侧
    （``hybrid_swap_host_bytes``）预算不足时已经是硬失败，两侧必须一致，也符合 H10
    对静默降级的禁止。
    """
    block_bytes = kv_chunk_bytes(payload, scale_cache, 1)
    if chunk_bytes < block_bytes:
        raise ValueError(
            f"hybrid_swap_chunk_bytes={chunk_bytes} 装不下一个 KV block（{block_bytes} 字节）；"
            f"请调高预算或降低 kvcache_block_size"
        )
    return min(chunk_bytes // block_bytes, max_blocks_per_checkpoint)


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
    host_chunks: tuple[int, ...] = ()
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
        chunk_blocks: int = 32,
        host_chunk_capacity: int | None = None,
    ) -> None:
        if payload.device.type != "cuda":
            raise ValueError("HybridSwapManager 只支持 CUDA KV cache")
        if max_checkpoints < 1 or max_blocks_per_checkpoint < 1:
            raise ValueError("hybrid swap checkpoint 容量和 block 容量必须 >= 1")
        if chunk_blocks < 1:
            raise ValueError("hybrid swap chunk_blocks 必须 >= 1")
        chunk_blocks = min(chunk_blocks, max_blocks_per_checkpoint)
        chunks_per_full_checkpoint = -(-max_blocks_per_checkpoint // chunk_blocks)
        if host_chunk_capacity is None:
            host_chunk_capacity = max_checkpoints * chunks_per_full_checkpoint
        # 一个满长度 checkpoint 必须始终装得下，否则最坏情况会退化成永远走 overflow。
        if host_chunk_capacity < chunks_per_full_checkpoint:
            raise ValueError(
                f"hybrid swap host chunk 容量 {host_chunk_capacity} 不足以容纳一个满长度 "
                f"checkpoint（需要 {chunks_per_full_checkpoint} 个 chunk）"
            )
        self.payload = payload
        self.scale_cache = scale_cache
        self.state_pool = state_pool
        self.max_checkpoints = max_checkpoints
        self.max_blocks_per_checkpoint = max_blocks_per_checkpoint
        self.chunk_blocks = chunk_blocks
        self.host_chunk_capacity = host_chunk_capacity
        self.copy_stream = torch.cuda.Stream(device=payload.device)
        self._records: dict[tuple[int, int], HybridStateCheckpoint] = {}
        self._free_leases = list(range(max_checkpoints - 1, -1, -1))
        self._free_chunks = list(range(host_chunk_capacity - 1, -1, -1))
        self._compute_events = [torch.cuda.Event() for _ in range(max_checkpoints)]
        self._transfer_events = [torch.cuda.Event() for _ in range(max_checkpoints)]
        # 索引表按 lease 整条写入一次并随传输一起入队；分块只切它的 device 视图，
        # 不在飞行中重写 pinned 源，避免 CPU 覆盖尚未读完的 H2D 源。
        self.index_staging = torch.empty(
            (max_checkpoints, max_blocks_per_checkpoint), dtype=torch.int64, device=payload.device
        )
        self.index_host = torch.empty(
            (max_checkpoints, max_blocks_per_checkpoint), dtype=torch.int64, device="cpu", pin_memory=True
        )

        # GPU staging 是单个 chunk 大小的 gather/scatter 工作区，与 max_model_len 无关。
        # 单条 in-order copy stream 已把每个 chunk 的 gather 与 D2H 串成序列，因此一个
        # buffer 就是安全的：下一个 chunk 的 gather 排在上一个 chunk 的 copy 之后。
        # payload      (2, num_layers, num_blocks,    block_size, num_kv_heads, head_dim)
        # chunk_shape  (2, num_layers, chunk_blocks,  block_size, num_kv_heads, head_dim)
        chunk_shape = tuple(payload.shape[:2]) + (chunk_blocks,) + tuple(payload.shape[3:])
        self.payload_staging = torch.empty(chunk_shape, dtype=payload.dtype, device=payload.device)
        # Host 侧是定长 chunk 池；一个 checkpoint 按真实 block 数领取若干 chunk，
        # 所以 2K 与 128K 请求的驻留成本不再相等。
        self.payload_host = torch.empty(  # (host_chunk_capacity, *chunk_shape)
            (host_chunk_capacity, *chunk_shape), dtype=payload.dtype, device="cpu", pin_memory=True
        )
        if scale_cache is None:
            self.scale_staging = self.scale_host = None
        else:
            # scale_chunk_shape (2, num_layers, chunk_blocks, block_size, num_kv_heads)
            scale_chunk_shape = tuple(scale_cache.shape[:2]) + (chunk_blocks,) + tuple(scale_cache.shape[3:])
            self.scale_staging = torch.empty(
                scale_chunk_shape, dtype=scale_cache.dtype, device=payload.device
            )
            self.scale_host = torch.empty(
                (host_chunk_capacity, *scale_chunk_shape), dtype=scale_cache.dtype, device="cpu", pin_memory=True
            )
        # GDN state 的身份是一个前缀点，不沿 token 轴分割：整份搬，不分块。
        # 但 staging 只是把 `conv_states[:, slot]` 这个 strided 视图整理成连续内存的
        # 中转，和 KV 的 chunk staging 一样由单条 in-order copy stream 串成序列，因此
        # 一份就够；host 侧才是 checkpoint 真正的存放处，必须按 lease 独立。
        # 按 lease 分配 staging 会让每提高一个 checkpoint 上限就多占 49.5 MiB 显存，
        # 正是这项开销在实测中把 swap 档的并发压到 overflow。
        # conv_staging      (num_gdn_layers, conv_dim, kernel)
        # conv_host         (max_checkpoints, num_gdn_layers, conv_dim, kernel)
        conv_shape = (*state_pool.conv_states.shape[:1], *state_pool.conv_states.shape[2:])
        self.conv_staging = torch.empty(conv_shape, dtype=state_pool.conv_states.dtype, device=payload.device)
        self.conv_host = torch.empty(
            (max_checkpoints, *conv_shape), dtype=state_pool.conv_states.dtype, device="cpu", pin_memory=True
        )
        # recurrent_staging (num_gdn_layers, num_value_heads, key_dim, value_dim)
        recurrent_shape = (*state_pool.recurrent_states.shape[:1], *state_pool.recurrent_states.shape[2:])
        self.recurrent_staging = torch.empty(recurrent_shape, dtype=torch.float32, device=payload.device)
        self.recurrent_host = torch.empty(
            (max_checkpoints, *recurrent_shape), dtype=torch.float32, device="cpu", pin_memory=True
        )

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
        # host chunk 与 lease 同生命周期：两者都只在 completion event 之后归还，
        # 所以飞行中的 copy 不会读到已被别的 checkpoint 领走的 chunk。
        self._free_chunks.extend(record.host_chunks)
        record.host_chunks = ()

    def _num_chunks(self, num_blocks: int) -> int:
        return -(-num_blocks // self.chunk_blocks)

    def _acquire_chunks(self, count: int) -> tuple[int, ...]:
        if len(self._free_chunks) < count:
            raise RuntimeError(
                f"hybrid swap host chunk pool 不足：需要 {count}，剩余 {len(self._free_chunks)}"
            )
        return tuple(self._free_chunks.pop() for _ in range(count))

    def _chunk_spans(self, record: HybridStateCheckpoint):
        """按 chunk 切出 ``(host chunk id, 起始 block 序号, 本段 block 数)``。"""
        for position, chunk_id in enumerate(record.host_chunks):
            start = position * self.chunk_blocks
            yield chunk_id, start, min(self.chunk_blocks, record.num_blocks - start)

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
        # 无副作用的校验必须排在任何资源领取之前：scheduler 把 start_swap_out 的
        # RuntimeError 兜成 recompute，若在持有 lease/chunk 之后才抛，两个池都会
        # 被漏掉，之后每次抢占都永久退化为 recompute——正是 H10 禁止的静默降级。
        source_slot = self.state_pool.slot_for(seq_id)
        lease = self._acquire_lease()
        try:
            host_chunks = self._acquire_chunks(self._num_chunks(len(block_ids)))
        except RuntimeError:
            self._free_leases.append(lease)
            raise
        record = HybridStateCheckpoint(
            seq_id=seq_id,
            generation=generation,
            lease=lease,
            num_blocks=len(block_ids),
            source_slot=source_slot,
            source_blocks=tuple(block_ids),
            host_chunks=host_chunks,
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
                for chunk_id, start, count in self._chunk_spans(record):
                    chunk_indexes = indexes[start : start + count]
                    torch.index_select(
                        self.payload,
                        2,
                        chunk_indexes,
                        out=self.payload_staging[:, :, :count],
                    )
                    self.payload_host[chunk_id, :, :, :count].copy_(
                        self.payload_staging[:, :, :count], non_blocking=True
                    )
                    if self.scale_cache is not None:
                        assert self.scale_staging is not None and self.scale_host is not None
                        torch.index_select(
                            self.scale_cache,
                            2,
                            chunk_indexes,
                            out=self.scale_staging[:, :, :count],
                        )
                        self.scale_host[chunk_id, :, :, :count].copy_(
                            self.scale_staging[:, :, :count], non_blocking=True
                        )
                self.conv_staging.copy_(self.state_pool.conv_states[:, source_slot], non_blocking=True)
                self.conv_host[lease].copy_(self.conv_staging, non_blocking=True)
                self.recurrent_staging.copy_(self.state_pool.recurrent_states[:, source_slot], non_blocking=True)
                self.recurrent_host[lease].copy_(self.recurrent_staging, non_blocking=True)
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
                for chunk_id, start, count in self._chunk_spans(record):
                    chunk_indexes = indexes[start : start + count]
                    self.payload_staging[:, :, :count].copy_(
                        self.payload_host[chunk_id, :, :, :count], non_blocking=True
                    )
                    # CUDA has no float8 index_copy_ kernel.  Copy raw storage so FP8 remains
                    # lossless and every payload dtype shares the checkpoint byte contract.
                    self.payload.view(torch.uint8).index_copy_(
                        2,
                        chunk_indexes,
                        self.payload_staging[:, :, :count].view(torch.uint8),
                    )
                    if self.scale_cache is not None:
                        assert self.scale_staging is not None and self.scale_host is not None
                        self.scale_staging[:, :, :count].copy_(
                            self.scale_host[chunk_id, :, :, :count], non_blocking=True
                        )
                        self.scale_cache.index_copy_(
                            2, chunk_indexes, self.scale_staging[:, :, :count]
                        )
                self.conv_staging.copy_(self.conv_host[record.lease], non_blocking=True)
                self.state_pool.conv_states[:, destination_slot].copy_(self.conv_staging, non_blocking=True)
                self.recurrent_staging.copy_(self.recurrent_host[record.lease], non_blocking=True)
                self.state_pool.recurrent_states[:, destination_slot].copy_(
                    self.recurrent_staging, non_blocking=True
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
            if self.scale_cache is None
            else self.scale_cache[:, :, :blocks].numel() * self.scale_cache.element_size()
        )
        result["total"] = sum(result.values())
        return result
