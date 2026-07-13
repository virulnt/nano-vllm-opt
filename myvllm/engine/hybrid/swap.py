"""Qwen3.5 hybrid-state checkpoint transfer owned by the rank-0 ModelRunner.

A checkpoint is intentionally a raw-storage snapshot: paged KV payload/scale pages and
GDN conv/recurrent state cross the host boundary without quantization or conversion.
The scheduler owns request state transitions; this module owns CUDA streams, events and
leases.  Neither side may publish a half-restored checkpoint.

The two halves have different geometry but share one pinned host page pool.  Paged KV is
divisible along the token axis and occupies one page per staging chunk.  GDN state is one
logical byte stream spread over as many of the same pages as necessary.  Chunking changes
only the *copy* granularity: both halves still join one completion event, so the checkpoint
is still published atomically at one token boundary (H2/H3).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from time import monotonic

import torch

from myvllm.engine.hybrid.state import HybridStatePool
from myvllm.engine.kv.layout import kv_block_bytes


def kv_chunk_bytes(payload: torch.Tensor, scale_cache: torch.Tensor | None, chunk_blocks: int) -> int:
    """一个 host KV chunk 的字节数，含同搬运的 scale 页。

    Config 用字节表达 host tier 预算，本模块用 chunk 计数执行；两者的换算只在这里
    发生，避免预算除法与真实分配走不同的几何。
    """
    per_block = payload[:, :, 0].numel() * payload.element_size()
    if scale_cache is not None:
        per_block += scale_cache[:, :, 0].numel() * scale_cache.element_size()
    return per_block * chunk_blocks


@dataclass(frozen=True)
class HybridSwapHostGeometry:
    """统一 pinned 页池的分配几何；padding 计入分配但不计入传输字节。"""

    budget_bytes: int
    page_bytes: int
    payload_page_bytes: int
    scale_page_bytes: int
    index_bytes: int
    page_count: int
    arena_bytes: int
    allocated_bytes: int
    gdn_bytes: int
    gdn_pages_per_checkpoint: int
    full_checkpoint_pages: int
    minimum_bytes: int


def host_pool_geometry(
    payload: torch.Tensor,
    scale_cache: torch.Tensor | None,
    state_pool: HybridStatePool,
    max_checkpoints: int,
    max_blocks_per_checkpoint: int,
    chunk_blocks: int,
    host_bytes: int,
) -> HybridSwapHostGeometry:
    """计算统一 host 页池几何，并在任何 pinned allocation 前校验最小容量。"""
    if max_checkpoints < 1 or max_blocks_per_checkpoint < 1:
        raise ValueError("hybrid swap checkpoint 容量和 block 容量必须 >= 1")
    if chunk_blocks < 1:
        raise ValueError("hybrid swap chunk_blocks 必须 >= 1")
    if type(host_bytes) is not int:
        raise TypeError("hybrid swap host 字节预算必须为正整数")
    if host_bytes < 1:
        raise ValueError("hybrid swap host 字节预算必须 >= 1")
    chunk_blocks = min(chunk_blocks, max_blocks_per_checkpoint)
    payload_page_bytes = payload[:, :, 0].numel() * payload.element_size() * chunk_blocks
    scale_page_bytes = (
        0
        if scale_cache is None
        else scale_cache[:, :, 0].numel() * scale_cache.element_size() * chunk_blocks
    )
    page_bytes = payload_page_bytes + scale_page_bytes
    if scale_cache is not None and payload_page_bytes % scale_cache.element_size():
        raise ValueError(
            f"KV payload 页偏移 {payload_page_bytes} 未按 scale dtype 的 "
            f"{scale_cache.element_size()} 字节对齐"
        )
    conv_bytes = state_pool.conv_states[:, 0].numel() * state_pool.conv_states.element_size()
    recurrent_bytes = (
        state_pool.recurrent_states[:, 0].numel() * state_pool.recurrent_states.element_size()
    )
    gdn_bytes = conv_bytes + recurrent_bytes
    gdn_pages = -(-gdn_bytes // page_bytes)
    kv_pages = -(-max_blocks_per_checkpoint // chunk_blocks)
    full_checkpoint_pages = kv_pages + gdn_pages
    index_bytes = max_checkpoints * max_blocks_per_checkpoint * torch.int64.itemsize
    minimum_bytes = index_bytes + full_checkpoint_pages * page_bytes
    if host_bytes < minimum_bytes:
        raise ValueError(
            f"hybrid swap host 预算 {host_bytes} 字节不足以容纳一个满长度 checkpoint；"
            f"至少需要 {minimum_bytes} 字节（index {index_bytes} + "
            f"{full_checkpoint_pages} 页 × {page_bytes}）"
        )
    page_count = (host_bytes - index_bytes) // page_bytes
    arena_bytes = page_count * page_bytes
    return HybridSwapHostGeometry(
        budget_bytes=host_bytes,
        page_bytes=page_bytes,
        payload_page_bytes=payload_page_bytes,
        scale_page_bytes=scale_page_bytes,
        index_bytes=index_bytes,
        page_count=page_count,
        arena_bytes=arena_bytes,
        allocated_bytes=index_bytes + arena_bytes,
        gdn_bytes=gdn_bytes,
        gdn_pages_per_checkpoint=gdn_pages,
        full_checkpoint_pages=full_checkpoint_pages,
        minimum_bytes=minimum_bytes,
    )


def kv_block_transfer_bytes(hf_config, block_size: int, kvcache_dtype: str, world_size: int = 1) -> int:
    """返回 swap 搬运一个 KV block 的字节数，不含 eviction score 页。"""
    return kv_block_bytes(hf_config, block_size, kvcache_dtype, world_size, enable_eviction_score=False)


def chunk_blocks_for_budget(
    payload: torch.Tensor,
    scale_cache: torch.Tensor | None,
    chunk_bytes: int,
    max_blocks_per_checkpoint: int,
    expected_block_bytes: int | None = None,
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
    if expected_block_bytes is not None:
        assert block_bytes == expected_block_bytes, (
            f"swap KV 搬运几何不一致：张量 {block_bytes} 字节，规划 {expected_block_bytes} 字节"
        )
    if chunk_bytes < block_bytes:
        raise ValueError(
            f"hybrid_swap_chunk_bytes={chunk_bytes} 装不下一个 KV block（{block_bytes} 字节）；"
            f"请调高预算或降低 kvcache_block_size"
        )
    return min(chunk_bytes // block_bytes, max_blocks_per_checkpoint)


class HybridSwapCapacityError(RuntimeError):
    """checkpoint lease 或统一 host 页不足；scheduler 可按配置 recompute/reject。"""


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
    gdn_pages: tuple[int, ...] = ()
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
    # prefix-aware restore：写入目的 KV 的 miss 块数、实际搬运的 chunk 数与字节数。
    # 部分命中 chunk 仍整段 H2D 到 staging，只跳过对命中块的 scatter。
    restore_h2d_blocks: int = 0
    restore_h2d_chunks: int = 0
    restore_h2d_bytes: int = 0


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
        chunk_blocks: int,
        host_bytes: int,
    ) -> None:
        if payload.device.type != "cuda":
            raise ValueError("HybridSwapManager 只支持 CUDA KV cache")
        chunk_blocks = min(chunk_blocks, max_blocks_per_checkpoint)
        geometry = host_pool_geometry(
            payload,
            scale_cache,
            state_pool,
            max_checkpoints,
            max_blocks_per_checkpoint,
            chunk_blocks,
            host_bytes,
        )
        self.payload = payload
        self.scale_cache = scale_cache
        self.state_pool = state_pool
        self.max_checkpoints = max_checkpoints
        self.max_blocks_per_checkpoint = max_blocks_per_checkpoint
        self.chunk_blocks = chunk_blocks
        self.host_budget_bytes = geometry.budget_bytes
        self.host_page_bytes = geometry.page_bytes
        self.host_page_capacity = geometry.page_count
        self.index_bytes = geometry.index_bytes
        self.arena_bytes = geometry.arena_bytes
        self.minimum_host_bytes = geometry.minimum_bytes
        self.gdn_checkpoint_bytes = geometry.gdn_bytes
        self.gdn_pages_per_checkpoint = geometry.gdn_pages_per_checkpoint
        self.copy_stream = torch.cuda.Stream(device=payload.device)
        self._records: dict[tuple[int, int], HybridStateCheckpoint] = {}
        self._free_leases = list(range(max_checkpoints - 1, -1, -1))
        self._free_pages = list(range(geometry.page_count - 1, -1, -1))
        self._compute_events = [torch.cuda.Event() for _ in range(max_checkpoints)]
        self._transfer_events = [torch.cuda.Event() for _ in range(max_checkpoints)]
        # 索引表按 lease 整条写入一次并随传输一起入队；它是唯一独立的 pinned
        # allocation，且已从总预算中扣除。
        self.index_staging = torch.empty(
            (max_checkpoints, max_blocks_per_checkpoint), dtype=torch.int64, device=payload.device
        )
        self.index_host = torch.empty(
            (max_checkpoints, max_blocks_per_checkpoint), dtype=torch.int64, device="cpu", pin_memory=True
        )
        self.host_arena = torch.empty(
            (geometry.page_count, geometry.page_bytes),
            dtype=torch.uint8,
            device="cpu",
            pin_memory=True,
        )

        # GPU staging 是单个 chunk 大小的 gather/scatter 工作区，与 max_model_len 无关。
        # typed host views 只解释 arena storage；每行的 stride 仍是完整页大小，所以
        # payload 与 scale 虽共用一页却不会互相覆盖。
        # payload      (2, num_layers, num_blocks,    block_size, num_kv_heads, head_dim)
        # chunk_shape  (2, num_layers, chunk_blocks,  block_size, num_kv_heads, head_dim)
        chunk_shape = tuple(payload.shape[:2]) + (chunk_blocks,) + tuple(payload.shape[3:])
        self.payload_staging = torch.empty(chunk_shape, dtype=payload.dtype, device=payload.device)
        payload_bytes = self.host_arena[:, : geometry.payload_page_bytes]
        self.payload_host = payload_bytes.view(payload.dtype).view(
            geometry.page_count, *chunk_shape
        )
        if scale_cache is None:
            self.scale_staging = self.scale_host = None
        else:
            # scale_chunk_shape (2, num_layers, chunk_blocks, block_size, num_kv_heads)
            scale_chunk_shape = tuple(scale_cache.shape[:2]) + (chunk_blocks,) + tuple(scale_cache.shape[3:])
            self.scale_staging = torch.empty(
                scale_chunk_shape, dtype=scale_cache.dtype, device=payload.device
            )
            scale_start = geometry.payload_page_bytes
            scale_bytes = self.host_arena[:, scale_start : scale_start + geometry.scale_page_bytes]
            self.scale_host = scale_bytes.view(scale_cache.dtype).view(
                geometry.page_count, *scale_chunk_shape
            )

        # GDN 保持现有连续 GPU staging，但 host 侧按 [conv | recurrent] 逻辑字节流
        # 跨任意物理页搬运；尾页 padding 留在 arena 内，不计入 checkpoint_bytes。
        # conv_staging      (num_gdn_layers, conv_dim, kernel)
        # recurrent_staging (num_gdn_layers, num_value_heads, key_dim, value_dim)
        conv_shape = (*state_pool.conv_states.shape[:1], *state_pool.conv_states.shape[2:])
        self.conv_staging = torch.empty(conv_shape, dtype=state_pool.conv_states.dtype, device=payload.device)
        recurrent_shape = (*state_pool.recurrent_states.shape[:1], *state_pool.recurrent_states.shape[2:])
        self.recurrent_staging = torch.empty(recurrent_shape, dtype=torch.float32, device=payload.device)

    @property
    def active_count(self) -> int:
        return len(self._records)

    @property
    def allocated_host_bytes(self) -> int:
        return self.index_host.untyped_storage().nbytes() + self.host_arena.untyped_storage().nbytes()

    @property
    def leased_page_count(self) -> int:
        return sum(len(record.host_chunks) + len(record.gdn_pages) for record in self._records.values())

    @property
    def leased_host_bytes(self) -> int:
        return self.leased_page_count * self.host_page_bytes

    def host_pool_stats(self) -> dict[str, int]:
        """返回启动日志与测试使用的分配口径，不扩展 serving metrics。"""
        return {
            "budget_bytes": self.host_budget_bytes,
            "allocated_bytes": self.allocated_host_bytes,
            "arena_bytes": self.host_arena.untyped_storage().nbytes(),
            "index_bytes": self.index_host.untyped_storage().nbytes(),
            "page_bytes": self.host_page_bytes,
            "page_count": self.host_page_capacity,
            "gdn_bytes": self.gdn_checkpoint_bytes,
            "gdn_pages": self.gdn_pages_per_checkpoint,
            "gdn_allocated_bytes": self.gdn_pages_per_checkpoint * self.host_page_bytes,
            "gdn_wasted_bytes": (
                self.gdn_pages_per_checkpoint * self.host_page_bytes - self.gdn_checkpoint_bytes
            ),
        }

    def _record(self, seq_id: int, generation: int) -> HybridStateCheckpoint:
        record = self._records.get((seq_id, generation))
        if record is None:
            raise RuntimeError(f"没有 seq={seq_id}, generation={generation} 的 hybrid checkpoint")
        return record

    def _acquire_resources(self, kv_pages: int) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
        total_pages = kv_pages + self.gdn_pages_per_checkpoint
        if not self._free_leases:
            raise HybridSwapCapacityError("hybrid swap checkpoint pool 已耗尽")
        if len(self._free_pages) < total_pages:
            raise HybridSwapCapacityError(
                f"hybrid swap host 页池不足：需要 {total_pages}，剩余 {len(self._free_pages)}"
            )
        lease = self._free_leases.pop()
        pages = tuple(self._free_pages.pop() for _ in range(total_pages))
        return lease, pages[:kv_pages], pages[kv_pages:]

    def _release_lease(self, record: HybridStateCheckpoint) -> None:
        self._records.pop((record.seq_id, record.generation), None)
        self._free_leases.append(record.lease)
        # 页与 lease 同生命周期：只在 completion event 之后归还，飞行中的 copy
        # 不会读到已被另一个 checkpoint 重新解释为 KV 或 GDN 的同一页。
        self._free_pages.extend(record.host_chunks)
        self._free_pages.extend(record.gdn_pages)
        record.host_chunks = ()
        record.gdn_pages = ()

    def _num_chunks(self, num_blocks: int) -> int:
        return -(-num_blocks // self.chunk_blocks)

    def _chunk_spans(self, record: HybridStateCheckpoint):
        """按 chunk 切出 ``(host page id, 起始 block 序号, 本段 block 数)``。"""
        for position, page_id in enumerate(record.host_chunks):
            start = position * self.chunk_blocks
            yield page_id, start, min(self.chunk_blocks, record.num_blocks - start)

    def _gdn_spans(self, record: HybridStateCheckpoint, logical_start: int, length: int):
        """把 GDN 逻辑字节区间切成 ``(page, page offset, tensor offset, count)``。"""
        logical_end = logical_start + length
        cursor = logical_start
        while cursor < logical_end:
            page_position, page_offset = divmod(cursor, self.host_page_bytes)
            count = min(logical_end - cursor, self.host_page_bytes - page_offset)
            yield record.gdn_pages[page_position], page_offset, cursor - logical_start, count
            cursor += count

    def _copy_gdn_to_host(self, record: HybridStateCheckpoint) -> None:
        conv = self.conv_staging.view(torch.uint8).view(-1)
        recurrent = self.recurrent_staging.view(torch.uint8).view(-1)
        for page_id, page_offset, source_offset, count in self._gdn_spans(record, 0, conv.numel()):
            self.host_arena[page_id, page_offset : page_offset + count].copy_(
                conv[source_offset : source_offset + count], non_blocking=True
            )
        for page_id, page_offset, source_offset, count in self._gdn_spans(
            record, conv.numel(), recurrent.numel()
        ):
            self.host_arena[page_id, page_offset : page_offset + count].copy_(
                recurrent[source_offset : source_offset + count], non_blocking=True
            )

    def _copy_gdn_from_host(self, record: HybridStateCheckpoint) -> None:
        conv = self.conv_staging.view(torch.uint8).view(-1)
        recurrent = self.recurrent_staging.view(torch.uint8).view(-1)
        for page_id, page_offset, destination_offset, count in self._gdn_spans(record, 0, conv.numel()):
            conv[destination_offset : destination_offset + count].copy_(
                self.host_arena[page_id, page_offset : page_offset + count], non_blocking=True
            )
        for page_id, page_offset, destination_offset, count in self._gdn_spans(
            record, conv.numel(), recurrent.numel()
        ):
            recurrent[destination_offset : destination_offset + count].copy_(
                self.host_arena[page_id, page_offset : page_offset + count], non_blocking=True
            )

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
            raise HybridSwapCapacityError(
                f"seq {seq_id} 需要 {len(block_ids)} KV blocks，checkpoint 上限为 {self.max_blocks_per_checkpoint}"
            )
        if not block_ids:
            raise ValueError("hybrid swap 不能 checkpoint 空 KV block table")
        key = (seq_id, generation)
        if key in self._records:
            raise RuntimeError(f"seq {seq_id} generation {generation} 已有 checkpoint")
        # 无副作用的 source 校验与容量检查都排在领取之前；内部错误不能被容量
        # overflow 语义吞掉，页不足也不能留下半份 lease。
        source_slot = self.state_pool.slot_for(seq_id)
        lease, host_chunks, gdn_pages = self._acquire_resources(
            self._num_chunks(len(block_ids))
        )
        record = HybridStateCheckpoint(
            seq_id=seq_id,
            generation=generation,
            lease=lease,
            num_blocks=len(block_ids),
            source_slot=source_slot,
            source_blocks=tuple(block_ids),
            host_chunks=host_chunks,
            gdn_pages=gdn_pages,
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
                self.recurrent_staging.copy_(self.state_pool.recurrent_states[:, source_slot], non_blocking=True)
                self._copy_gdn_to_host(record)
                record.event = self._transfer_events[lease]
                record.event.record(self.copy_stream)
        except (RuntimeError, TypeError, ValueError) as error:
            self._mark_failed(record, error)
        return record

    def _transfer_ready(self, record: HybridStateCheckpoint, failure: str) -> bool:
        """查询已排队 copy 的完成情况；设备错误按 fail-stop 抛出，不伪装成未完成。

        失败记录也从这里进：只有确认 copy stream 已经停止，资源才可以回收，否则
        ``_failed_copy_ready`` 会继续返回 False 或升级成 quarantine。
        """
        if record.phase is TransferPhase.FAILED:
            if not self._failed_copy_ready(record):
                return False
            raise RuntimeError(failure) from record.error
        assert record.event is not None
        try:
            return record.event.query()
        except RuntimeError as error:
            record.error = error
            record.phase = TransferPhase.FAILED
            self._confirm_failed_stream_stopped(record)
            raise RuntimeError(failure) from error

    def poll_swap_out(self, seq_id: int, generation: int) -> bool:
        """Publish D2H readiness only when all KV and GDN copies share a completed event."""
        record = self._record(seq_id, generation)
        if record.phase not in (TransferPhase.FAILED, TransferPhase.SWAPPING_OUT):
            # 已发布的 checkpoint 仍算完成；RESTORING 是另一趟传输，不由这里回答。
            return record.phase is TransferPhase.SWAPPED
        if not self._transfer_ready(record, "hybrid swap D2H 失败"):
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

    def start_restore(
        self,
        seq_id: int,
        generation: int,
        block_ids: list[int],
        h2d_blocks: list[bool] | None = None,
    ) -> HybridStateCheckpoint:
        """Reserve new resources and queue the H2D plus KV scatter.

        Args:
            block_ids: 目的块表，与 checkpoint 等长。
            h2d_blocks: 与 ``block_ids`` 等长的掩码；``False`` 的块仍驻留 GPU prefix cache，
                其内容以 GPU 为准、不被 host 副本覆盖。``None`` 表示全部回传。host 页按
                chunk 组织，H2D 仍以 chunk 为粒度，但没有任何 miss 的 chunk 整段跳过；
                scatter 只写 miss 块。GDN state 与掩码无关，总是整份精确恢复。
        """
        record = self._record(seq_id, generation)
        if record.phase is not TransferPhase.SWAPPED:
            raise RuntimeError("只有完整 SWAPPED checkpoint 可以恢复")
        if len(block_ids) != record.num_blocks:
            raise ValueError(f"restore block 数应为 {record.num_blocks}，实际 {len(block_ids)}")
        if h2d_blocks is None:
            h2d_blocks = [True] * record.num_blocks
        elif len(h2d_blocks) != record.num_blocks:
            raise ValueError(f"restore H2D 掩码长度应为 {record.num_blocks}，实际 {len(h2d_blocks)}")
        destination_slot = self.state_pool.reserve_slot(seq_id)
        record.destination_blocks = tuple(block_ids)
        record.destination_slot = destination_slot
        record.phase = TransferPhase.RESTORING
        record.restore_started_at = monotonic()
        record.cleanup_ready = False
        record.restore_h2d_blocks = 0
        record.restore_h2d_chunks = 0
        # 与 swap_out_bytes 同口径：只计 KV payload/scale 与 GDN 的 host↔GPU 数据，
        # 不把内部 index staging 表算作 checkpoint 内容。
        record.restore_h2d_bytes = self.gdn_checkpoint_bytes
        try:
            compute_done = self._compute_events[record.lease]
            compute_done.record(torch.cuda.current_stream(self.payload.device))
            with torch.cuda.stream(self.copy_stream):
                self.copy_stream.wait_event(compute_done)
                indexes = self._fill_indexes(record.lease, block_ids)
                for chunk_id, start, count in self._chunk_spans(record):
                    misses = [i for i in range(count) if h2d_blocks[start + i]]
                    if not misses:
                        continue
                    record.restore_h2d_chunks += 1
                    record.restore_h2d_blocks += len(misses)
                    # staging 按 chunk 预分配，部分命中时仍需整段 H2D；只有后续 scatter
                    # 会过滤命中块。因此字节数按实际搬运的 count 计，而非 miss 数计。
                    record.restore_h2d_bytes += kv_chunk_bytes(self.payload, self.scale_cache, count)
                    chunk_indexes = indexes[start : start + count]
                    self.payload_staging[:, :, :count].copy_(
                        self.payload_host[chunk_id, :, :, :count], non_blocking=True
                    )
                    if len(misses) == count:
                        scatter_indexes, staging_slice = chunk_indexes, slice(0, count)
                    else:
                        scatter_indexes = chunk_indexes[misses]
                        staging_slice = torch.tensor(misses, dtype=torch.int64, device=self.payload.device)
                    # CUDA has no float8 index_copy_ kernel.  Copy raw storage so FP8 remains
                    # lossless and every payload dtype shares the checkpoint byte contract.
                    self.payload.view(torch.uint8).index_copy_(
                        2,
                        scatter_indexes,
                        self.payload_staging[:, :, staging_slice].view(torch.uint8),
                    )
                    if self.scale_cache is not None:
                        assert self.scale_staging is not None and self.scale_host is not None
                        self.scale_staging[:, :, :count].copy_(
                            self.scale_host[chunk_id, :, :, :count], non_blocking=True
                        )
                        self.scale_cache.index_copy_(
                            2, scatter_indexes, self.scale_staging[:, :, staging_slice]
                        )
                self._copy_gdn_from_host(record)
                self.state_pool.conv_states[:, destination_slot].copy_(self.conv_staging, non_blocking=True)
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
        if record.phase not in (TransferPhase.FAILED, TransferPhase.RESTORING):
            return False
        if not self._transfer_ready(record, "hybrid swap H2D 失败"):
            return False
        # 相位仍留在 RESTORING：lease 要等 complete_restore 才归还。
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

    def checkpoint_record(self, seq_id: int, generation: int) -> HybridStateCheckpoint:
        """返回在飞 checkpoint 的记录对象本身，供观测方读取传输里程碑时间戳。

        只读用途。``_release_lease`` 归还 lease 时会把记录从表中移除，但不清空
        ``*_started_at`` / ``*_ready_at``；观测方必须在 D2H 发起后立刻取得引用并一直读
        同一个对象，否则恢复完成时刻会随记录一起消失。记录与 ``(seq_id, generation)``
        绑定，同一 seq 的下一次抢占是另一个对象，不会污染已保留的引用。
        """
        return self._record(seq_id, generation)

    def checkpoint_bytes(self, seq_id: int, generation: int) -> dict[str, int]:
        record = self._record(seq_id, generation)
        blocks = record.num_blocks
        result = {"kv_payload": self.payload[:, :, :blocks].numel() * self.payload.element_size(),
                  "gdn_conv": self.conv_staging.numel() * self.conv_staging.element_size(),
                  "gdn_recurrent": self.recurrent_staging.numel() * self.recurrent_staging.element_size(), "kv_scale": (
                0
                if self.scale_cache is None
                else self.scale_cache[:, :, :blocks].numel() * self.scale_cache.element_size()
            )}
        result["total"] = sum(result.values())
        return result
