"""Qwen3.5 KV + GDN hybrid swap 的异步 Host 传输。"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from time import monotonic

import torch

from myvllm.engine.hybrid.state import HybridStatePool, hybrid_state_bytes
from myvllm.engine.kv.layout import kv_block_bytes


def kv_chunk_bytes(
    payload: torch.Tensor,
    scale_cache: torch.Tensor | None,
    chunk_blocks: int,
) -> int:
    """返回一个 KV chunk 的搬运字节数。"""
    per_block = payload[:, :, 0].numel() * payload.element_size()
    if scale_cache is not None:
        per_block += scale_cache[:, :, 0].numel() * scale_cache.element_size()
    return per_block * chunk_blocks


def _true_runs(mask: list[bool]) -> list[tuple[int, int]]:
    """返回 mask 中连续 True 区间的半开 `(start, end)`。"""
    runs: list[tuple[int, int]] = []
    run_start = -1
    for i, flag in enumerate(mask):
        if flag and run_start < 0:
            run_start = i
        elif not flag and run_start >= 0:
            runs.append((run_start, i))
            run_start = -1
    if run_start >= 0:
        runs.append((run_start, len(mask)))
    return runs


@dataclass(frozen=True)
class HybridSwapHostGeometry:
    """Hybrid swap Host 页池几何。"""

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
    """计算统一 Host 页池几何，不执行实际分配。"""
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
        0 if scale_cache is None else scale_cache[:, :, 0].numel() * scale_cache.element_size() * chunk_blocks
    )
    page_bytes = payload_page_bytes + scale_page_bytes

    if scale_cache is not None and payload_page_bytes % scale_cache.element_size():
        raise ValueError(
            f"KV payload 页偏移 {payload_page_bytes} 未按 scale dtype 的 {scale_cache.element_size()} 字节对齐"
        )

    conv_bytes = state_pool.conv_states[:, 0].numel() * state_pool.conv_states.element_size()
    recurrent_bytes = state_pool.recurrent_states[:, 0].numel() * state_pool.recurrent_states.element_size()
    gdn_bytes = conv_bytes + recurrent_bytes
    gdn_pages = _gdn_pages(gdn_bytes, page_bytes)
    full_checkpoint_pages = -(-max_blocks_per_checkpoint // chunk_blocks) + gdn_pages
    index_bytes = max_checkpoints * max_blocks_per_checkpoint * torch.int64.itemsize
    minimum_bytes = _minimum_host_bytes(page_bytes, gdn_bytes, max_checkpoints, max_blocks_per_checkpoint, chunk_blocks)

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


def _gdn_pages(gdn_bytes: int, page_bytes: int) -> int:
    return -(-gdn_bytes // page_bytes)


def _minimum_host_bytes(page_bytes: int, gdn_bytes: int, max_checkpoints: int, max_blocks: int, chunk_blocks: int) -> int:
    """index 表 + 一份满长度 checkpoint 的页；``host_pool_geometry`` 与 auto 份数共用。"""
    full_checkpoint_pages = -(-max_blocks // chunk_blocks) + _gdn_pages(gdn_bytes, page_bytes)
    return max_checkpoints * max_blocks * torch.int64.itemsize + full_checkpoint_pages * page_bytes


def auto_max_checkpoints(host_bytes: int, page_bytes: int, gdn_bytes: int, max_blocks: int, chunk_blocks: int) -> int:
    """返回让 lease 永远不先于 Host 页耗尽的 checkpoint 份数。

    每份至少占 1 个 KV 页 + GDN 页，每个 lease 另占一行 index。n* 是能同时放下的最小
    checkpoint 的最大份数（整数不等式 ``n(1+g) <= page_count(n)`` 与下式等价）；取 n*+1
    使 N 份在页上不可能同时存在，于是 lease 耗尽分支不可达。只取 n* 时，``page_count(n*)``
    比 ``page_count(n*+1)`` 多一行 index 的字节，边界上可能放得下第 n*+1 份却没有 lease。

    预算仅够「index + 一份满长度」附近时，多出的 index 行会让最小预算校验失败；此时逐份
    回退到仍能通过校验的最大 N（至少 1，1 份也放不下时交给 ``host_pool_geometry`` 报错）。
    这只发生在预算约等于一份满长度 checkpoint 的配置，回退后 lease 可能先于页耗尽。
    """
    per_checkpoint = (1 + _gdn_pages(gdn_bytes, page_bytes)) * page_bytes + max_blocks * torch.int64.itemsize
    checkpoints = host_bytes // per_checkpoint + 1
    while checkpoints > 1 and _minimum_host_bytes(page_bytes, gdn_bytes, checkpoints, max_blocks, chunk_blocks) > host_bytes:
        checkpoints -= 1
    return checkpoints


def kv_block_transfer_bytes(
    hf_config,
    block_size: int,
    kvcache_dtype: str,
    world_size: int = 1,
) -> int:
    """返回一个 KV block 的 swap 字节数。"""
    return kv_block_bytes(
        hf_config,
        block_size,
        kvcache_dtype,
        world_size,
        enable_eviction_score=False,
    )


@dataclass(frozen=True)
class SwapHostGeometry:
    """只由配置决定的 swap host 页几何；auto 份数据此推导，分配后逐项核对。"""

    page_bytes: int
    gdn_bytes: int
    max_blocks: int
    chunk_blocks: int


def planned_swap_geometry(
    hf_config, block_size: int, kvcache_dtype: str, max_model_len: int, chunk_bytes: int
) -> SwapHostGeometry:
    """preflight 推导 ``hybrid_swap_max_checkpoints`` 所用的几何（仅 tp=1）。

    Raises:
        ValueError: ``chunk_bytes`` 装不下一个 KV block。
    """
    max_blocks = -(-max_model_len // block_size)
    transfer_bytes = kv_block_transfer_bytes(hf_config, block_size, kvcache_dtype)
    chunk_blocks = min(chunk_bytes // transfer_bytes, max_blocks)
    if chunk_blocks < 1:
        raise ValueError(
            f"hybrid_swap_chunk_bytes={chunk_bytes} 装不下一个 KV block"
            f"（{transfer_bytes} 字节）；请调高预算或降低 kvcache_block_size"
        )
    return SwapHostGeometry(chunk_blocks * transfer_bytes, hybrid_state_bytes(hf_config, 1), max_blocks, chunk_blocks)


def chunk_blocks_for_budget(
    payload: torch.Tensor,
    scale_cache: torch.Tensor | None,
    chunk_bytes: int,
    max_blocks_per_checkpoint: int,
    expected_block_bytes: int | None = None,
) -> int:
    """按 staging 字节预算计算每个 chunk 的 block 数。"""
    block_bytes = kv_chunk_bytes(payload, scale_cache, 1)
    if expected_block_bytes is not None:
        assert block_bytes == expected_block_bytes, (
            f"swap KV 搬运几何不一致：张量 {block_bytes} 字节，规划 {expected_block_bytes} 字节"
        )
    if chunk_bytes < block_bytes:
        raise ValueError(
            f"hybrid_swap_chunk_bytes={chunk_bytes} 装不下一个 KV block"
            f"（{block_bytes} 字节）；请调高预算或降低 kvcache_block_size"
        )
    return min(chunk_bytes // block_bytes, max_blocks_per_checkpoint)


class HybridSwapCapacityError(RuntimeError):
    """Hybrid swap lease、Host 页或单份 block 容量不足；``reason`` 供统计分拆溢出原因。"""

    def __init__(self, message: str, reason: str) -> None:
        super().__init__(message)
        assert reason in ("lease", "pages", "blocks")
        self.reason = reason


class HybridTransferQuarantined(RuntimeError):
    """无法确认 CUDA stream 已停止，相关 storage 不可复用。"""


class TransferPhase(Enum):
    SWAPPING_OUT = auto()
    SWAPPED = auto()
    RESTORING = auto()
    FAILED = auto()


@dataclass
class HybridStateCheckpoint:
    """绑定到 `(seq_id, generation)` 的 hybrid checkpoint。"""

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

    # Partial restore 仍按 chunk 做 H2D，仅 scatter miss block。
    restore_h2d_blocks: int = 0
    restore_h2d_chunks: int = 0
    restore_h2d_bytes: int = 0


class HybridSwapManager:
    """管理 KV + GDN checkpoint 的 Host page、staging 与异步传输。"""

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

        # index 独立于 Host arena，容量已计入预算。
        self.index_staging = torch.empty(
            (max_checkpoints, max_blocks_per_checkpoint),
            dtype=torch.int64,
            device=payload.device,
        )
        self.index_host = torch.empty(
            (max_checkpoints, max_blocks_per_checkpoint),
            dtype=torch.int64,
            device="cpu",
            pin_memory=True,
        )
        self.host_arena = torch.empty(
            (geometry.page_count, geometry.page_bytes),
            dtype=torch.uint8,
            device="cpu",
            pin_memory=True,
        )

        # host 页与 staging 都按块主序 (chunk_blocks, *payload 其余维) 排：尾部不满的 chunk 与
        # 只搬 miss 的区间都是 [a:b) 块，两侧因此都连续。沿 KV 原布局的块维切片不连续，copy_ 会
        # 先落到临时 pageable 缓冲再搬，pageable D2H 还会阻塞调度线程。转置只发生在 GPU 侧的
        # gather / scatter 里。
        chunk_shape = (chunk_blocks, *payload.shape[:2], *payload.shape[3:])
        self.payload_staging = torch.empty(
            chunk_shape,
            dtype=payload.dtype,
            device=payload.device,
        )
        payload_bytes = self.host_arena[:, : geometry.payload_page_bytes]
        self.payload_host = payload_bytes.view(payload.dtype).view(geometry.page_count, *chunk_shape)

        if scale_cache is None:
            self.scale_staging = self.scale_host = None
        else:
            scale_chunk_shape = (chunk_blocks, *scale_cache.shape[:2], *scale_cache.shape[3:])
            self.scale_staging = torch.empty(
                scale_chunk_shape,
                dtype=scale_cache.dtype,
                device=payload.device,
            )
            scale_start = geometry.payload_page_bytes
            scale_bytes = self.host_arena[:, scale_start : scale_start + geometry.scale_page_bytes]
            self.scale_host = scale_bytes.view(scale_cache.dtype).view(geometry.page_count, *scale_chunk_shape)

        # GDN 在 Host arena 中按 [conv | recurrent] 连续字节流跨页。
        conv_shape = (
            *state_pool.conv_states.shape[:1],
            *state_pool.conv_states.shape[2:],
        )
        self.conv_staging = torch.empty(
            conv_shape,
            dtype=state_pool.conv_states.dtype,
            device=payload.device,
        )
        recurrent_shape = (
            *state_pool.recurrent_states.shape[:1],
            *state_pool.recurrent_states.shape[2:],
        )
        self.recurrent_staging = torch.empty(
            recurrent_shape,
            dtype=torch.float32,
            device=payload.device,
        )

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
        """返回 Host pool 分配统计。"""
        return {
            "budget_bytes": self.host_budget_bytes,
            "allocated_bytes": self.allocated_host_bytes,
            "arena_bytes": self.host_arena.untyped_storage().nbytes(),
            "index_bytes": self.index_host.untyped_storage().nbytes(),
            "page_bytes": self.host_page_bytes,
            "page_count": self.host_page_capacity,
            "gdn_bytes": self.gdn_checkpoint_bytes,
            "gdn_pages": self.gdn_pages_per_checkpoint,
            "gdn_allocated_bytes": (self.gdn_pages_per_checkpoint * self.host_page_bytes),
            "gdn_wasted_bytes": (self.gdn_pages_per_checkpoint * self.host_page_bytes - self.gdn_checkpoint_bytes),
        }

    @staticmethod
    def _assert_outside_graph_capture() -> None:
        # ownership 变更前先拒绝 graph capture 内的 DMA。
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("CUDA graph capture 期间禁止发起 hybrid swap out/restore")

    def _record(self, seq_id: int, generation: int) -> HybridStateCheckpoint:
        record = self._records.get((seq_id, generation))
        if record is None:
            raise RuntimeError(f"没有 seq={seq_id}, generation={generation} 的 hybrid checkpoint")
        return record

    def _acquire_resources(self, kv_pages: int) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
        total_pages = kv_pages + self.gdn_pages_per_checkpoint
        if not self._free_leases:
            raise HybridSwapCapacityError("hybrid swap checkpoint pool 已耗尽", "lease")
        if len(self._free_pages) < total_pages:
            raise HybridSwapCapacityError(
                f"hybrid swap host 页池不足：需要 {total_pages}，剩余 {len(self._free_pages)}",
                "pages",
            )

        lease = self._free_leases.pop()
        pages = tuple(self._free_pages.pop() for _ in range(total_pages))
        return lease, pages[:kv_pages], pages[kv_pages:]

    def _release_lease(self, record: HybridStateCheckpoint) -> None:
        """归还 checkpoint lease 和 Host pages。"""
        self._records.pop((record.seq_id, record.generation), None)
        self._free_leases.append(record.lease)

        # page 只能在 transfer completion 后重新使用。
        self._free_pages.extend(record.host_chunks)
        self._free_pages.extend(record.gdn_pages)
        record.host_chunks = ()
        record.gdn_pages = ()

    def _num_chunks(self, num_blocks: int) -> int:
        return -(-num_blocks // self.chunk_blocks)

    def _chunk_spans(self, record: HybridStateCheckpoint):
        """按 chunk 返回 `(page, start, count)`。"""
        for position, page_id in enumerate(record.host_chunks):
            start = position * self.chunk_blocks
            yield page_id, start, min(self.chunk_blocks, record.num_blocks - start)

    def _gdn_spans(
        self,
        record: HybridStateCheckpoint,
        logical_start: int,
        length: int,
    ):
        """把 GDN 字节区间切分到 Host pages。"""
        logical_end = logical_start + length
        cursor = logical_start
        while cursor < logical_end:
            page_position, page_offset = divmod(cursor, self.host_page_bytes)
            count = min(
                logical_end - cursor,
                self.host_page_bytes - page_offset,
            )
            yield (
                record.gdn_pages[page_position],
                page_offset,
                cursor - logical_start,
                count,
            )
            cursor += count

    def _copy_gdn_to_host(self, record: HybridStateCheckpoint) -> None:
        conv = self.conv_staging.view(torch.uint8).view(-1)
        recurrent = self.recurrent_staging.view(torch.uint8).view(-1)

        for page_id, page_offset, source_offset, count in self._gdn_spans(record, 0, conv.numel()):
            self.host_arena[page_id, page_offset : page_offset + count].copy_(
                conv[source_offset : source_offset + count],
                non_blocking=True,
            )

        for page_id, page_offset, source_offset, count in self._gdn_spans(record, conv.numel(), recurrent.numel()):
            self.host_arena[page_id, page_offset : page_offset + count].copy_(
                recurrent[source_offset : source_offset + count],
                non_blocking=True,
            )

    def _copy_gdn_from_host(self, record: HybridStateCheckpoint) -> None:
        conv = self.conv_staging.view(torch.uint8).view(-1)
        recurrent = self.recurrent_staging.view(torch.uint8).view(-1)

        for page_id, page_offset, destination_offset, count in self._gdn_spans(record, 0, conv.numel()):
            conv[destination_offset : destination_offset + count].copy_(
                self.host_arena[page_id, page_offset : page_offset + count],
                non_blocking=True,
            )

        for page_id, page_offset, destination_offset, count in self._gdn_spans(record, conv.numel(), recurrent.numel()):
            recurrent[destination_offset : destination_offset + count].copy_(
                self.host_arena[page_id, page_offset : page_offset + count],
                non_blocking=True,
            )

    def _mark_failed(
        self,
        record: HybridStateCheckpoint,
        error: BaseException,
    ) -> None:
        """标记失败，并跟踪已排队 copy 的完成状态。"""
        record.error = error
        record.phase = TransferPhase.FAILED
        try:
            with torch.cuda.stream(self.copy_stream):
                record.event = self._transfer_events[record.lease]
                record.event.record(self.copy_stream)
        except (RuntimeError, TypeError, ValueError):
            # event 无法记录时，回收前必须同步确认 stream 已停止。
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
        indexes.copy_(
            self.index_host[lease, : len(block_ids)],
            non_blocking=True,
        )
        return indexes

    def start_swap_out(
        self,
        seq_id: int,
        generation: int,
        block_ids: list[int],
    ) -> HybridStateCheckpoint:
        """排队完整 KV + GDN checkpoint 的 D2H。"""
        self._assert_outside_graph_capture()
        if len(block_ids) > self.max_blocks_per_checkpoint:
            raise HybridSwapCapacityError(
                f"seq {seq_id} 需要 {len(block_ids)} KV blocks，checkpoint 上限为 {self.max_blocks_per_checkpoint}",
                "blocks",
            )
        if not block_ids:
            raise ValueError("hybrid swap 不能 checkpoint 空 KV block table")

        key = (seq_id, generation)
        if key in self._records:
            raise RuntimeError(f"seq {seq_id} generation {generation} 已有 checkpoint")

        # 先校验 source，再领取 lease/page。
        source_slot = self.state_pool.slot_for(seq_id)
        lease, host_chunks, gdn_pages = self._acquire_resources(self._num_chunks(len(block_ids)))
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
                    # out 是块主序 staging 按 KV 布局看的视图：gather 直接写成块主序。
                    torch.index_select(
                        self.payload,
                        2,
                        chunk_indexes,
                        out=self.payload_staging[:count].movedim(0, 2),
                    )
                    self.payload_host[chunk_id, :count].copy_(
                        self.payload_staging[:count],
                        non_blocking=True,
                    )

                    if self.scale_cache is not None:
                        assert self.scale_staging is not None and self.scale_host is not None
                        torch.index_select(
                            self.scale_cache,
                            2,
                            chunk_indexes,
                            out=self.scale_staging[:count].movedim(0, 2),
                        )
                        self.scale_host[chunk_id, :count].copy_(
                            self.scale_staging[:count],
                            non_blocking=True,
                        )

                self.conv_staging.copy_(
                    self.state_pool.conv_states[:, source_slot],
                    non_blocking=True,
                )
                self.recurrent_staging.copy_(
                    self.state_pool.recurrent_states[:, source_slot],
                    non_blocking=True,
                )
                self._copy_gdn_to_host(record)

                # KV 与 GDN 共用一个 completion event。
                record.event = self._transfer_events[lease]
                record.event.record(self.copy_stream)

        except (RuntimeError, TypeError, ValueError) as error:
            self._mark_failed(record, error)

        return record

    def _transfer_ready(
        self,
        record: HybridStateCheckpoint,
        failure: str,
    ) -> bool:
        """非阻塞查询 transfer；失败时显式抛错。"""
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
        """轮询完整 D2H checkpoint 是否完成。"""
        record = self._record(seq_id, generation)
        if record.phase not in (
            TransferPhase.FAILED,
            TransferPhase.SWAPPING_OUT,
        ):
            return record.phase is TransferPhase.SWAPPED
        if not self._transfer_ready(record, "hybrid swap D2H 失败"):
            return False

        record.phase = TransferPhase.SWAPPED
        record.swap_out_ready_at = monotonic()
        record.cleanup_ready = True
        return True

    def release_source(self, seq_id: int, generation: int) -> None:
        """D2H 完成后释放原 GDN slot。"""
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
        """预留目标资源并排队 KV + GDN H2D。"""
        self._assert_outside_graph_capture()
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
        record.restore_h2d_bytes = self.gdn_checkpoint_bytes

        try:
            compute_done = self._compute_events[record.lease]
            compute_done.record(torch.cuda.current_stream(self.payload.device))

            with torch.cuda.stream(self.copy_stream):
                self.copy_stream.wait_event(compute_done)
                # index 只装 miss 目标块，按 chunk 顺序紧排：每个 chunk 的 scatter
                # index 是其中连续一段，不必再在 device 上按 miss 位置 gather。
                miss_block_ids = [block_id for block_id, h2d in zip(block_ids, h2d_blocks) if h2d]
                indexes = self._fill_indexes(record.lease, miss_block_ids)
                index_offset = 0

                for chunk_id, start, count in self._chunk_spans(record):
                    miss_runs = _true_runs(h2d_blocks[start : start + count])
                    if not miss_runs:
                        continue

                    # 只把连续 miss 区间 H2D 到 staging 前部，staging[:num_misses] 与
                    # scatter index 一一对应；命中块的 Host 字节不再搬运。代价是稀疏
                    # miss 会拆成多段小拷贝，典型的前缀命中只剩尾部一段。
                    num_misses = 0
                    for run_start, run_end in miss_runs:
                        run_len = run_end - run_start
                        self.payload_staging[num_misses : num_misses + run_len].copy_(
                            self.payload_host[chunk_id, run_start:run_end],
                            non_blocking=True,
                        )
                        if self.scale_cache is not None:
                            assert self.scale_staging is not None and self.scale_host is not None
                            self.scale_staging[num_misses : num_misses + run_len].copy_(
                                self.scale_host[chunk_id, run_start:run_end],
                                non_blocking=True,
                            )
                        num_misses += run_len

                    record.restore_h2d_chunks += 1
                    record.restore_h2d_blocks += num_misses
                    record.restore_h2d_bytes += kv_chunk_bytes(
                        self.payload,
                        self.scale_cache,
                        num_misses,
                    )
                    scatter_indexes = indexes[index_offset : index_offset + num_misses]
                    index_offset += num_misses

                    # FP8 payload 按 raw bytes scatter，避免 dtype kernel 限制；块主序 staging
                    # 换回 KV 布局的视图后按块维 scatter。
                    self.payload.view(torch.uint8).index_copy_(
                        2,
                        scatter_indexes,
                        self.payload_staging[:num_misses].view(torch.uint8).movedim(0, 2),
                    )
                    if self.scale_cache is not None:
                        self.scale_cache.index_copy_(
                            2,
                            scatter_indexes,
                            self.scale_staging[:num_misses].movedim(0, 2),
                        )

                self._copy_gdn_from_host(record)
                self.state_pool.conv_states[:, destination_slot].copy_(
                    self.conv_staging,
                    non_blocking=True,
                )
                self.state_pool.recurrent_states[:, destination_slot].copy_(
                    self.recurrent_staging,
                    non_blocking=True,
                )

                # KV 与 GDN 恢复完成后统一发布 event。
                record.event = self._transfer_events[record.lease]
                record.event.record(self.copy_stream)

        except (RuntimeError, TypeError, ValueError) as error:
            self._mark_failed(record, error)

        return record

    def poll_restore(self, seq_id: int, generation: int) -> bool:
        """轮询完整 H2D restore 是否完成。"""
        record = self._record(seq_id, generation)
        if record.phase not in (
            TransferPhase.FAILED,
            TransferPhase.RESTORING,
        ):
            return False
        if not self._transfer_ready(record, "hybrid swap H2D 失败"):
            return False

        # lease 在 complete_restore() 后归还。
        record.restore_ready_at = monotonic()
        record.cleanup_ready = True
        return True

    def wait_for_restore(self, seq_id: int, generation: int) -> None:
        """让 compute stream 等待 restore completion event。"""
        record = self._record(seq_id, generation)
        if record.phase is not TransferPhase.RESTORING or record.event is None:
            raise RuntimeError("没有待计算流等待的 hybrid restore event")

        torch.cuda.current_stream(self.payload.device).wait_event(record.event)

    def complete_restore(self, seq_id: int, generation: int) -> None:
        """消费已完成的 restore 并归还 checkpoint lease。"""
        record = self._record(seq_id, generation)
        if record.phase is not TransferPhase.RESTORING or record.restore_ready_at is None:
            raise RuntimeError("H2D 未完成时不能消费 hybrid checkpoint")
        self._release_lease(record)

    def discard_after_completion(self, seq_id: int, generation: int) -> None:
        """等待在途传输完成后清理 checkpoint。"""
        record = self._record(seq_id, generation)

        if record.phase is TransferPhase.FAILED:
            self.discard_failed_after_completion(seq_id, generation)
            return

        if record.phase is TransferPhase.SWAPPING_OUT:
            if not self.poll_swap_out(seq_id, generation):
                raise RuntimeError("D2H 仍 in-flight，不能丢弃 source resource")
        elif record.phase is TransferPhase.RESTORING:
            if not self.poll_restore(seq_id, generation):
                raise RuntimeError("H2D 仍 in-flight，不能丢弃 destination resource")
            assert record.destination_slot is not None
            self.state_pool.release_slot(seq_id, record.destination_slot)

        if record.phase is TransferPhase.SWAPPED and not record.source_released:
            self.state_pool.release_slot(seq_id, record.source_slot)
            record.source_released = True

        self._release_lease(record)

    def discard_failed_after_completion(self, seq_id: int, generation: int) -> None:
        """确认失败 transfer 已停止后回收其资源。"""
        record = self._record(seq_id, generation)
        if record.phase not in (
            TransferPhase.FAILED,
            TransferPhase.SWAPPED,
        ):
            raise RuntimeError(f"hybrid transfer phase={record.phase.name} 不能走失败清理")
        if not self._failed_copy_ready(record):
            raise RuntimeError("失败的 hybrid transfer 仍 in-flight，不能回收资源")

        # 仅释放 ownership 仍匹配的 GDN slot。
        if record.destination_slot is not None:
            self.state_pool.release_slot_if_owned(seq_id, record.destination_slot)
        elif not record.source_released:
            self.state_pool.release_slot_if_owned(seq_id, record.source_slot)
            record.source_released = True

        self._release_lease(record)

    def checkpoint_record(self, seq_id: int, generation: int) -> HybridStateCheckpoint:
        """返回 checkpoint 记录，供观测传输时间戳。"""
        return self._record(seq_id, generation)

    def checkpoint_bytes(self, seq_id: int, generation: int) -> dict[str, int]:
        """返回 checkpoint 内容字节数，不含内部 index staging。"""
        record = self._record(seq_id, generation)
        blocks = record.num_blocks
        result = {
            "kv_payload": (self.payload[:, :, :blocks].numel() * self.payload.element_size()),
            "gdn_conv": (self.conv_staging.numel() * self.conv_staging.element_size()),
            "gdn_recurrent": (self.recurrent_staging.numel() * self.recurrent_staging.element_size()),
            "kv_scale": (
                0
                if self.scale_cache is None
                else self.scale_cache[:, :, :blocks].numel() * self.scale_cache.element_size()
            ),
        }
        result["total"] = sum(result.values())
        return result
