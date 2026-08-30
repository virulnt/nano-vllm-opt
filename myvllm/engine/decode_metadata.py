"""Decode / sampling metadata 的 persistent device buffers 与 pinned staging。"""

from __future__ import annotations

from dataclasses import dataclass

import torch


__all__ = [
    "DecodeMetadataBuffers",
    "DecodeMetadataView",
    "SamplingMetadataBuffers",
]

METADATA_FIELDS = (
    "input_ids",
    "positions",
    "slot_mapping",
    "context_lens",
    "block_tables",
    "state_slots",
)


@dataclass(frozen=True)
class DecodeMetadataView:
    """一次 write 对 persistent device buffers 的只读视图。"""

    input_ids: torch.Tensor
    positions: torch.Tensor
    slot_mapping: torch.Tensor
    context_lens: torch.Tensor
    block_tables: torch.Tensor
    cu_seqlens_q: torch.Tensor
    state_slots: torch.Tensor | None
    batch: int
    padded_batch: int
    owner: int
    generation: int


class _Staging:
    """一个 pinned host staging slot。"""

    def __init__(
        self,
        capacity: int,
        max_num_blocks: int,
        *,
        with_state_slots: bool,
        pinned: bool,
    ) -> None:
        kwargs = {"device": "cpu", "pin_memory": pinned}
        self.input_ids = torch.zeros(capacity, dtype=torch.int64, **kwargs)
        self.positions = torch.zeros(capacity, dtype=torch.int64, **kwargs)
        self.slot_mapping = torch.full((capacity,), -1, dtype=torch.int32, **kwargs)
        self.context_lens = torch.zeros(capacity, dtype=torch.int32, **kwargs)
        self.block_tables = torch.full(
            (capacity, max_num_blocks),
            -1,
            dtype=torch.int32,
            **kwargs,
        )
        self.state_slots = torch.zeros(capacity, dtype=torch.int64, **kwargs) if with_state_slots else None

        # numpy view 直接写 pinned memory，减少 host 侧临时 Tensor。
        self.np = {
            name: getattr(self, name).numpy()
            for name in (
                "input_ids",
                "positions",
                "slot_mapping",
                "context_lens",
                "block_tables",
            )
        }
        if with_state_slots:
            self.np["state_slots"] = self.state_slots.numpy()

        self.event: torch.cuda.Event | None = torch.cuda.Event() if pinned else None
        self.recorded = False


class DecodeMetadataBuffers:
    """固定容量 decode metadata buffers 与 staging ring。"""

    def __init__(
        self,
        capacity: int,
        max_num_blocks: int,
        device: torch.device | str,
        *,
        with_state_slots: bool,
        staging_slots: int = 2,
    ) -> None:
        if capacity < 1 or max_num_blocks < 1 or staging_slots < 1:
            raise ValueError(
                "capacity / max_num_blocks / staging_slots 必须 >= 1，"
                f"实际 {capacity} / {max_num_blocks} / {staging_slots}"
            )

        self.capacity = capacity
        self.max_num_blocks = max_num_blocks
        self.device = torch.device(device)
        self.with_state_slots = with_state_slots
        self.generation = 0

        pinned = self.device.type == "cuda"
        self.input_ids = torch.zeros(capacity, dtype=torch.int64, device=self.device)
        self.positions = torch.zeros(capacity, dtype=torch.int64, device=self.device)
        self.slot_mapping = torch.full(
            (capacity,),
            -1,
            dtype=torch.int32,
            device=self.device,
        )
        self.context_lens = torch.zeros(capacity, dtype=torch.int32, device=self.device)
        self.block_tables = torch.full(
            (capacity, max_num_blocks),
            -1,
            dtype=torch.int32,
            device=self.device,
        )
        self.state_slots = (
            torch.zeros(
                capacity,
                dtype=torch.int64,
                device=self.device,
            )
            if with_state_slots
            else None
        )

        # Decode 每条 sequence 一个 query token。
        self.cu_seqlens_q = torch.arange(
            capacity + 1,
            dtype=torch.int32,
            device=self.device,
        )

        self._staging = [
            _Staging(
                capacity,
                max_num_blocks,
                with_state_slots=with_state_slots,
                pinned=pinned,
            )
            for _ in range(staging_slots)
        ]
        self._next_staging = 0
        self._closed = False

    def device_tensors(self) -> dict[str, torch.Tensor]:
        """返回 CUDA graph 需要保持身份稳定的 device tensors。"""
        tensors = {name: getattr(self, name) for name in METADATA_FIELDS if getattr(self, name) is not None}
        tensors["cu_seqlens_q"] = self.cu_seqlens_q
        return tensors

    def _acquire_staging(self) -> _Staging:
        staging = self._staging[self._next_staging]
        self._next_staging = (self._next_staging + 1) % len(self._staging)

        # 上一次 H2D 未完成前不能覆写同一 pinned slot。
        if staging.event is not None and staging.recorded and not staging.event.query():
            staging.event.synchronize()

        return staging

    def write(
        self,
        seqs,
        block_size: int,
        state_slots: list[int] | None,
        *,
        padded_batch: int,
    ) -> DecodeMetadataView:
        """上传本批 decode metadata 并返回 device views。"""
        if self._closed:
            raise RuntimeError("DecodeMetadataBuffers 已关闭")

        batch = len(seqs)
        if batch < 1 or batch > padded_batch or padded_batch > self.capacity:
            raise ValueError(
                f"batch={batch} padded_batch={padded_batch} 必须满足 1 <= batch <= padded_batch <= {self.capacity}"
            )

        if self.with_state_slots:
            if state_slots is None or len(state_slots) != batch:
                raise ValueError(f"hybrid decode metadata 需要每行一个 state slot，实际 {state_slots}")
            # GDN state 有副作用，不允许 padding 到邻近 graph bucket。
            if padded_batch != batch:
                raise ValueError(f"hybrid decode metadata 不允许 padding：batch={batch} padded_batch={padded_batch}")
        elif state_slots is not None:
            raise ValueError("非 hybrid decode metadata 不接受 state_slots")

        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []
        tables = []

        for seq in seqs:
            table = seq.block_table
            if len(table) > self.max_num_blocks:
                raise ValueError(f"block table 长度 {len(table)} 超过缓冲行宽 {self.max_num_blocks}")

            input_ids.append(seq.last_token)
            positions.append(len(seq) - 1)
            context_lens.append(seq.retained_tokens)
            slot_mapping.append(table[-1] * block_size + seq.last_block_num_tokens - 1)
            tables.append(table)

        padding = padded_batch - batch
        if padding:
            input_ids += [0] * padding
            positions += [0] * padding
            slot_mapping += [-1] * padding
            context_lens += [0] * padding

        staging = self._acquire_staging()
        n = padded_batch
        host = staging.np

        host["input_ids"][:n] = input_ids
        host["positions"][:n] = positions
        host["slot_mapping"][:n] = slot_mapping
        host["context_lens"][:n] = context_lens

        block_rows = host["block_tables"]
        block_rows[:n] = -1
        for row, table in enumerate(tables):
            block_rows[row, : len(table)] = table

        if self.with_state_slots:
            host["state_slots"][:n] = state_slots

        non_blocking = staging.event is not None
        self.input_ids[:n].copy_(
            staging.input_ids[:n],
            non_blocking=non_blocking,
        )
        self.positions[:n].copy_(
            staging.positions[:n],
            non_blocking=non_blocking,
        )
        self.slot_mapping[:n].copy_(
            staging.slot_mapping[:n],
            non_blocking=non_blocking,
        )
        self.context_lens[:n].copy_(
            staging.context_lens[:n],
            non_blocking=non_blocking,
        )
        self.block_tables[:n].copy_(
            staging.block_tables[:n],
            non_blocking=non_blocking,
        )

        if self.with_state_slots:
            self.state_slots[:n].copy_(
                staging.state_slots[:n],
                non_blocking=non_blocking,
            )

        if staging.event is not None:
            staging.event.record(torch.cuda.current_stream(self.device))
            staging.recorded = True

        self.generation += 1
        return DecodeMetadataView(
            input_ids=self.input_ids[:n],
            positions=self.positions[:n],
            slot_mapping=self.slot_mapping[:n],
            context_lens=self.context_lens[:n],
            block_tables=self.block_tables[:n],
            cu_seqlens_q=self.cu_seqlens_q[: n + 1],
            state_slots=(self.state_slots[:n] if self.with_state_slots else None),
            batch=batch,
            padded_batch=n,
            owner=id(self),
            generation=self.generation,
        )

    def write_capture(
        self,
        batch: int,
    ) -> DecodeMetadataView:
        """为 CUDA graph capture 写入合法 dummy metadata。"""
        rows = [_CaptureRow() for _ in range(batch)]
        state_slots = list(range(batch)) if self.with_state_slots else None
        return self.write(
            rows,
            1,
            state_slots,
            padded_batch=batch,
        )

    def close(self) -> None:
        """等待在途 H2D 完成并释放 staging。"""
        if self._closed:
            return

        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()

        self._staging.clear()
        self._closed = True


class _CaptureRow:
    """CUDA graph capture 用 dummy sequence。"""

    last_token = 0
    retained_tokens = 0
    block_table = (0,)
    last_block_num_tokens = 1

    def __len__(self) -> int:
        return 1


SAMPLING_FIELDS = (
    ("temperature", torch.float32),
    ("top_p", torch.float32),
    ("top_k", torch.int64),
    ("min_p", torch.float32),
)


class _SamplingStaging:
    """Sampling metadata 的 pinned host staging slot。"""

    def __init__(
        self,
        capacity: int,
        *,
        pinned: bool,
    ) -> None:
        self.columns = {
            name: torch.zeros(
                capacity,
                dtype=dtype,
                device="cpu",
                pin_memory=pinned,
            )
            for name, dtype in SAMPLING_FIELDS
        }
        self.np = {name: tensor.numpy() for name, tensor in self.columns.items()}
        self.event: torch.cuda.Event | None = torch.cuda.Event() if pinned else None
        self.recorded = False


class SamplingMetadataBuffers:
    """Persistent sampling metadata buffers 与 staging ring。"""

    def __init__(
        self,
        capacity: int,
        device: torch.device | str,
        *,
        staging_slots: int = 2,
    ) -> None:
        if capacity < 1 or staging_slots < 1:
            raise ValueError(f"capacity / staging_slots 必须 >= 1，实际 {capacity} / {staging_slots}")

        self.capacity = capacity
        self.device = torch.device(device)
        pinned = self.device.type == "cuda"

        self.columns = {
            name: torch.zeros(
                capacity,
                dtype=dtype,
                device=self.device,
            )
            for name, dtype in SAMPLING_FIELDS
        }
        self._staging = [
            _SamplingStaging(
                capacity,
                pinned=pinned,
            )
            for _ in range(staging_slots)
        ]
        self._next_staging = 0

    def _acquire_staging(self) -> _SamplingStaging:
        staging = self._staging[self._next_staging]
        self._next_staging = (self._next_staging + 1) % len(self._staging)

        if staging.event is not None and staging.recorded and not staging.event.query():
            staging.event.synchronize()

        return staging

    def write(
        self,
        seqs,
    ) -> tuple[
        torch.Tensor,
        tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ]
        | None,
    ]:
        """上传 sampling 参数并返回 device views。"""
        batch = len(seqs)
        if batch < 1 or batch > self.capacity:
            raise ValueError(f"batch={batch} 必须满足 1 <= batch <= {self.capacity}")

        staging = self._acquire_staging()
        host = staging.np

        host["temperature"][:batch] = [seq.temperature for seq in seqs]

        with_filters = any(seq.top_p < 1 or seq.top_k > 0 or seq.min_p > 0 for seq in seqs)

        if with_filters:
            host["top_p"][:batch] = [seq.top_p for seq in seqs]
            host["top_k"][:batch] = [seq.top_k for seq in seqs]
            host["min_p"][:batch] = [seq.min_p for seq in seqs]

        names = (
            (
                "temperature",
                "top_p",
                "top_k",
                "min_p",
            )
            if with_filters
            else ("temperature",)
        )

        non_blocking = staging.event is not None
        for name in names:
            self.columns[name][:batch].copy_(
                staging.columns[name][:batch],
                non_blocking=non_blocking,
            )

        if staging.event is not None:
            staging.event.record(torch.cuda.current_stream(self.device))
            staging.recorded = True

        temperatures = self.columns["temperature"][:batch]
        if not with_filters:
            return temperatures, None

        return temperatures, (
            self.columns["top_p"][:batch],
            self.columns["top_k"][:batch],
            self.columns["min_p"][:batch],
        )

    def close(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()
        self._staging.clear()
