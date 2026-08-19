"""decode / 采样元数据的持久设备缓冲与 pinned staging。"""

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


def _packed_layout(capacity: int, max_num_blocks: int, with_state_slots: bool):
    """各字段在打包字节缓冲中的 (名, dtype, 元素数, 字节偏移) 与总字节数。

    64-bit 字段在前、页表在最后：一次 H2D 只需拷到第 n 行页表末尾，前面的标量区整段带上（几 KiB）。
    """
    fields = [("input_ids", torch.int64, capacity), ("positions", torch.int64, capacity)]
    if with_state_slots:
        fields.append(("state_slots", torch.int64, capacity))
    fields += [
        ("slot_mapping", torch.int32, capacity),
        ("context_lens", torch.int32, capacity),
        ("block_tables", torch.int32, capacity * max_num_blocks),
    ]
    layout, offset = [], 0
    for name, dtype, numel in fields:
        layout.append((name, dtype, numel, offset))
        offset += numel * dtype.itemsize
    return layout, offset


def _bind_packed(target, packed: torch.Tensor, layout, capacity: int, max_num_blocks: int) -> None:
    """把打包缓冲按 layout 切成各字段的 typed view，挂到 target 上。"""
    for name, dtype, numel, offset in layout:
        view = packed[offset : offset + numel * dtype.itemsize].view(dtype)
        if name == "block_tables":
            view = view.view(capacity, max_num_blocks)
        setattr(target, name, view)


class _Staging:
    """一个 pinned host staging slot，与 device 缓冲同一打包布局。

    ``table_rows[r]`` 记录本 slot 第 r 行页表当前内容（list，持有与序列页表相同的 int 对象）；
    不变式：``block_tables[r, :len(table_rows[r])] == table_rows[r]``，其后全为 -1。
    """

    def __init__(
        self,
        capacity: int,
        max_num_blocks: int,
        layout,
        nbytes: int,
        *,
        pinned: bool,
    ) -> None:
        self.packed = torch.zeros(nbytes, dtype=torch.uint8, device="cpu", pin_memory=pinned)
        _bind_packed(self, self.packed, layout, capacity, max_num_blocks)
        self.block_tables.fill_(-1)
        # numpy view 直接写 pinned memory，减少 host 侧临时 Tensor。
        self.np = {name: getattr(self, name).numpy() for name, *_ in layout}
        self.table_rows: list[list[int]] = [[] for _ in range(capacity)]

        self.event: torch.cuda.Event | None = torch.cuda.Event() if pinned else None
        self.recorded = False


class DecodeMetadataBuffers:
    """固定容量 decode metadata buffers 与 staging ring。

    各字段是同一块打包 device 缓冲的 typed view（CUDA graph 捕获其地址），每次 ``write`` 只发一次 H2D。
    """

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
        self.state_slots: torch.Tensor | None = None

        pinned = self.device.type == "cuda"
        layout, nbytes = _packed_layout(capacity, max_num_blocks, with_state_slots)
        self._block_tables_offset = layout[-1][3]
        self._row_bytes = max_num_blocks * torch.int32.itemsize
        self._packed = torch.zeros(nbytes, dtype=torch.uint8, device=self.device)
        _bind_packed(self, self._packed, layout, capacity, max_num_blocks)
        self.slot_mapping.fill_(-1)
        self.block_tables.fill_(-1)

        # Decode 每条 sequence 一个 query token。
        self.cu_seqlens_q = torch.arange(
            capacity + 1,
            dtype=torch.int32,
            device=self.device,
        )

        self._staging = [
            _Staging(capacity, max_num_blocks, layout, nbytes, pinned=pinned)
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

        tables = [seq.block_table for seq in seqs]
        for table in tables:
            if len(table) > self.max_num_blocks:
                raise ValueError(f"block table 长度 {len(table)} 超过缓冲行宽 {self.max_num_blocks}")

        input_ids = [seq.last_token for seq in seqs]
        positions = [len(seq) - 1 for seq in seqs]
        context_lens = [seq.retained_tokens for seq in seqs]
        slot_mapping = [
            table[-1] * block_size + seq.last_block_num_tokens - 1 for seq, table in zip(seqs, tables, strict=True)
        ]

        padding = padded_batch - batch
        if padding:
            input_ids += [0] * padding
            positions += [0] * padding
            slot_mapping += [-1] * padding
            context_lens += [0] * padding
            tables = tables + [()] * padding

        staging = self._acquire_staging()
        n = padded_batch
        host = staging.np

        host["input_ids"][:n] = input_ids
        host["positions"][:n] = positions
        host["slot_mapping"][:n] = slot_mapping
        host["context_lens"][:n] = context_lens
        if self.with_state_slots:
            host["state_slots"][:n] = state_slots
        self._write_block_rows(staging, tables)

        # 一次拷到第 n 行页表末尾；标量区第 n 行之后的旧值随之覆盖 device，但不在任何视图里。
        nbytes = self._block_tables_offset + n * self._row_bytes
        self._packed[:nbytes].copy_(staging.packed[:nbytes], non_blocking=staging.event is not None)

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

    @staticmethod
    def _write_block_rows(staging: _Staging, tables) -> None:
        """只改写本 staging slot 中与上次内容不同的页表元素。

        decode 期间页表多数步不变、换块时只在末尾追加一页；逐行与该 slot 上次写入的内容比较（list 比较
        先比对象身份，未变时近乎 memcmp），只把变化部分转成 int32。行内容整段比较，因此行换了序列、
        页表被原地改写或缩短都会落到整行重写，不依赖序列身份。
        """
        rows = staging.np["block_tables"]
        for row, table in enumerate(tables):
            old = staging.table_rows[row]
            known = len(old)
            length = len(table)
            if length == known and table == old:
                continue
            if length > known and table[:known] == old:
                rows[row, known:length] = table[known:]
                old.extend(table[known:])
                continue
            rows[row, :length] = table
            if length < known:
                rows[row, length:known] = -1
            staging.table_rows[row] = list(table)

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
