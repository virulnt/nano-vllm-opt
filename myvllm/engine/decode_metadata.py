"""decode 步 metadata 的 persistent device 缓冲与 pinned staging ring（计划 P4 v1）。

persistent 的核心是 **device buffer**：`input_ids` / `positions` / `slot_mapping` / `context_lens` /
`block_tables` / `state_slots` 各占一块固定容量的 device 张量，构造期分配一次、生命周期内 `data_ptr`
恒定；eager 直接消费它的 ``[:padded_batch]`` 视图，CUDA graph 在 capture 时把同一地址录进图，replay
不再回填。host 侧只有一个 2-slot pinned staging ring：每步把本批 metadata 写进一个 staging slot，
按字段整段 ``non_blocking`` H2D 到 device 缓冲，再在当前 stream 上 record 该 slot 的 event；下一次
复用同一 slot 前若 event 未完成就同步等它——这是整个 ring 唯一的等待点，防止 CPU 覆写仍被 DMA
读取的 pinned 内存。device 侧写入与消费都在同一 compute stream，复用只靠 stream 顺序。

这里不记录任何“状态”：调用方（`ModelRunner`）持有当前 `DecodeMetadataView`，切到 prefill 时丢弃；
copy / event 抛异常直接向上传播，走 worker 既有错误路径。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

__all__ = ["DecodeMetadataBuffers", "DecodeMetadataView", "SamplingMetadataBuffers"]

METADATA_FIELDS = ("input_ids", "positions", "slot_mapping", "context_lens", "block_tables", "state_slots")


@dataclass(frozen=True)
class DecodeMetadataView:
    """一次 `write` 之后对 device 缓冲的只读视图；字段都是 ``[:padded_batch]`` 切片。"""

    input_ids: torch.Tensor  # int64 (padded_batch,)
    positions: torch.Tensor  # int64 (padded_batch,)
    slot_mapping: torch.Tensor  # int32 (padded_batch,)
    context_lens: torch.Tensor  # int32 (padded_batch,)
    block_tables: torch.Tensor  # int32 (padded_batch, max_num_blocks)
    cu_seqlens_q: torch.Tensor  # int32 (padded_batch + 1,)，固定 arange 的前缀视图
    state_slots: torch.Tensor | None  # int64 (padded_batch,)
    batch: int
    padded_batch: int
    owner: int  # id(buffers)
    generation: int  # 每次 write 递增


class _Staging:
    """一个 pinned host slot：与 device 缓冲同形状的 host 张量 + 保护它复用的 event。"""

    def __init__(self, capacity: int, max_num_blocks: int, *, with_state_slots: bool, pinned: bool) -> None:
        kwargs = {"device": "cpu", "pin_memory": pinned}
        self.input_ids = torch.zeros(capacity, dtype=torch.int64, **kwargs)
        self.positions = torch.zeros(capacity, dtype=torch.int64, **kwargs)
        self.slot_mapping = torch.full((capacity,), -1, dtype=torch.int32, **kwargs)
        self.context_lens = torch.zeros(capacity, dtype=torch.int32, **kwargs)
        self.block_tables = torch.full((capacity, max_num_blocks), -1, dtype=torch.int32, **kwargs)
        self.state_slots = torch.zeros(capacity, dtype=torch.int64, **kwargs) if with_state_slots else None
        # host 侧按 numpy 视图直写：pinned 张量与 numpy 共享内存，逐字段 `ndarray[:n] = list` 比
        # `torch.as_tensor(list)` + `copy_` 少两次算子分发；每步 prepare 的 host 时间是本缓冲的主要成本。
        self.np = {
            name: getattr(self, name).numpy()
            for name in ("input_ids", "positions", "slot_mapping", "context_lens", "block_tables")
        }
        if with_state_slots:
            self.np["state_slots"] = self.state_slots.numpy()
        self.event: torch.cuda.Event | None = torch.cuda.Event() if pinned else None
        self.recorded = False


class DecodeMetadataBuffers:
    """固定容量的 decode metadata device 缓冲 + 2-slot pinned staging ring。

    Args:
        capacity: 最大 decode batch（`max_num_seqs`）。
        max_num_blocks: block table 固定行宽（``ceil(max_model_len / block_size)``）。
        device: device 缓冲所在设备；CPU 时没有 event，只保留同样的参数校验。
        with_state_slots: hybrid 模型为 True，`write` 必须给每行一个 GDN state slot；否则必须为 None。
        staging_slots: pinned staging 数，默认 2。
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
                f"capacity / max_num_blocks / staging_slots 必须 >= 1，实际 {capacity} / {max_num_blocks} / {staging_slots}"
            )
        self.capacity = capacity
        self.max_num_blocks = max_num_blocks
        self.device = torch.device(device)
        self.with_state_slots = with_state_slots
        self.generation = 0
        pinned = self.device.type == "cuda"
        self.input_ids = torch.zeros(capacity, dtype=torch.int64, device=self.device)
        self.positions = torch.zeros(capacity, dtype=torch.int64, device=self.device)
        self.slot_mapping = torch.full((capacity,), -1, dtype=torch.int32, device=self.device)
        self.context_lens = torch.zeros(capacity, dtype=torch.int32, device=self.device)
        self.block_tables = torch.full((capacity, max_num_blocks), -1, dtype=torch.int32, device=self.device)
        self.state_slots = torch.zeros(capacity, dtype=torch.int64, device=self.device) if with_state_slots else None
        # decode 的 cu_seqlens_q 恒为 arange；每个 bucket 都是它的前缀视图，capture 也直接引用它。
        self.cu_seqlens_q = torch.arange(capacity + 1, dtype=torch.int32, device=self.device)
        self._staging = [
            _Staging(capacity, max_num_blocks, with_state_slots=with_state_slots, pinned=pinned)
            for _ in range(staging_slots)
        ]
        self._next_staging = 0
        self._closed = False

    def device_tensors(self) -> dict[str, torch.Tensor]:
        """graph capture 记录身份用：字段名 -> 整块 device 张量（含 cu_seqlens_q）。"""
        tensors = {name: getattr(self, name) for name in METADATA_FIELDS if getattr(self, name) is not None}
        tensors["cu_seqlens_q"] = self.cu_seqlens_q
        return tensors

    def _acquire_staging(self) -> _Staging:
        staging = self._staging[self._next_staging]
        self._next_staging = (self._next_staging + 1) % len(self._staging)
        # ring 唯一的等待点：这个 slot 上一次提交的 H2D 还没完成时不能覆写 pinned 内存。
        if staging.event is not None and staging.recorded and not staging.event.query():
            staging.event.synchronize()
        return staging

    def write(self, seqs, block_size: int, state_slots: list[int] | None, *, padded_batch: int) -> DecodeMetadataView:
        """把本批 decode 序列的 metadata 写进 device 缓冲，返回 ``[:padded_batch]`` 视图。

        Args:
            seqs: 有 `last_token` / `__len__` / `retained_tokens` / `block_table` / `last_block_num_tokens`
                的序列对象，顺序即 batch 行序。
            block_size: KV block 大小，用于 slot_mapping。
            state_slots: 与 `seqs` 等长的 host GDN slot 编号；非 hybrid 缓冲必须为 None。
            padded_batch: 视图行数。``batch < padded_batch`` 的 padding 行写成 ``slot_mapping=-1`` /
                ``context_lens=0`` / block table 全 -1；带 state_slots 时不允许 padding（hybrid graph 只回放
                exact bucket，padding 行会用陈旧 slot 改写别的请求的 state）。

        Raises:
            ValueError: batch / padded_batch / 表宽 / state_slots 与缓冲不匹配。
        """
        if self._closed:
            raise RuntimeError("DecodeMetadataBuffers 已关闭")
        batch = len(seqs)
        if batch < 1 or batch > padded_batch or padded_batch > self.capacity:
            raise ValueError(f"batch={batch} padded_batch={padded_batch} 必须满足 1 <= batch <= padded_batch <= {self.capacity}")
        if self.with_state_slots:
            if state_slots is None or len(state_slots) != batch:
                raise ValueError(f"hybrid decode metadata 需要每行一个 state slot，实际 {state_slots}")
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
        # 活跃行先整块填 -1 再写实际 block；padding 行保持全 -1。
        block_rows = host["block_tables"]
        block_rows[:n] = -1
        for row, table in enumerate(tables):
            block_rows[row, : len(table)] = table
        if self.with_state_slots:
            host["state_slots"][:n] = state_slots

        non_blocking = staging.event is not None
        self.input_ids[:n].copy_(staging.input_ids[:n], non_blocking=non_blocking)
        self.positions[:n].copy_(staging.positions[:n], non_blocking=non_blocking)
        self.slot_mapping[:n].copy_(staging.slot_mapping[:n], non_blocking=non_blocking)
        self.context_lens[:n].copy_(staging.context_lens[:n], non_blocking=non_blocking)
        self.block_tables[:n].copy_(staging.block_tables[:n], non_blocking=non_blocking)
        if self.with_state_slots:
            self.state_slots[:n].copy_(staging.state_slots[:n], non_blocking=non_blocking)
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
            state_slots=self.state_slots[:n] if self.with_state_slots else None,
            batch=batch,
            padded_batch=n,
            owner=id(self),
            generation=self.generation,
        )

    def write_capture(self, batch: int) -> DecodeMetadataView:
        """走同一 `write` 路径为 graph capture 写合法 dummy 值：token 0、位置 0、slot 0、上下文 0、
        state slot 为 ``arange(batch)``。不直接触碰 host 映射。"""
        rows = [_CaptureRow() for _ in range(batch)]
        state_slots = list(range(batch)) if self.with_state_slots else None
        return self.write(rows, 1, state_slots, padded_batch=batch)

    def close(self) -> None:
        """等当前 stream 上尚在途的传输完成后释放引用；重复调用无害。"""
        if self._closed:
            return
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()
        self._staging.clear()
        self._closed = True


class _CaptureRow:
    """capture 用的 dummy 序列：block table ``[0]``、最后 block 1 个 token → slot_mapping 0。"""

    last_token = 0
    retained_tokens = 0
    block_table = (0,)
    last_block_num_tokens = 1

    def __len__(self) -> int:
        return 1


SAMPLING_FIELDS = (("temperature", torch.float32), ("top_p", torch.float32), ("top_k", torch.int64), ("min_p", torch.float32))


class _SamplingStaging:
    """一个 pinned host slot：四个 sampling 参数列 + 保护复用的 event。"""

    def __init__(self, capacity: int, *, pinned: bool) -> None:
        self.columns = {
            name: torch.zeros(capacity, dtype=dtype, device="cpu", pin_memory=pinned) for name, dtype in SAMPLING_FIELDS
        }
        self.np = {name: tensor.numpy() for name, tensor in self.columns.items()}
        self.event: torch.cuda.Event | None = torch.cuda.Event() if pinned else None
        self.recorded = False


class SamplingMetadataBuffers:
    """每步 sampling 参数（temperature / top_p / top_k / min_p）的 persistent device 缓冲 + pinned staging ring。

    与 `DecodeMetadataBuffers` 同一模式：device 张量构造期分配一次，每步按 ``[:batch]`` 整段
    ``non_blocking`` H2D，staging slot 复用前等它上一次的 event。取代原来每步为每个参数各建一个
    pinned 临时张量再上传（1–4 次 alloc + H2D），prefill 与 decode 都走这里。device 侧消费者
    （sampler）与下一步的覆写在同一 compute stream 上，复用只靠 stream 顺序。
    """

    def __init__(self, capacity: int, device: torch.device | str, *, staging_slots: int = 2) -> None:
        if capacity < 1 or staging_slots < 1:
            raise ValueError(f"capacity / staging_slots 必须 >= 1，实际 {capacity} / {staging_slots}")
        self.capacity = capacity
        self.device = torch.device(device)
        pinned = self.device.type == "cuda"
        self.columns = {name: torch.zeros(capacity, dtype=dtype, device=self.device) for name, dtype in SAMPLING_FIELDS}
        self._staging = [_SamplingStaging(capacity, pinned=pinned) for _ in range(staging_slots)]
        self._next_staging = 0

    def _acquire_staging(self) -> _SamplingStaging:
        staging = self._staging[self._next_staging]
        self._next_staging = (self._next_staging + 1) % len(self._staging)
        if staging.event is not None and staging.recorded and not staging.event.query():
            staging.event.synchronize()
        return staging

    def write(self, seqs) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None]:
        """上传本批的 sampling 参数，返回 ``(temperatures, filters)``：没有任何序列开 top_p / top_k /
        min_p 时 ``filters`` 为 None，且这三列不上传。返回的都是 device 缓冲的 ``[:batch]`` 视图。"""
        batch = len(seqs)
        if batch < 1 or batch > self.capacity:
            raise ValueError(f"batch={batch} 必须满足 1 <= batch <= {self.capacity}")
        staging = self._acquire_staging()
        host = staging.np
        host["temperature"][:batch] = [seq.temperature for seq in seqs]
        with_filters = any(seq.top_p < 1 or seq.top_k > 0 or seq.min_p > 0 for seq in seqs)
        names = ("temperature", "top_p", "top_k", "min_p") if with_filters else ("temperature",)
        if with_filters:
            host["top_p"][:batch] = [seq.top_p for seq in seqs]
            host["top_k"][:batch] = [seq.top_k for seq in seqs]
            host["min_p"][:batch] = [seq.min_p for seq in seqs]
        non_blocking = staging.event is not None
        for name in names:
            self.columns[name][:batch].copy_(staging.columns[name][:batch], non_blocking=non_blocking)
        if staging.event is not None:
            staging.event.record(torch.cuda.current_stream(self.device))
            staging.recorded = True
        temperatures = self.columns["temperature"][:batch]
        if not with_filters:
            return temperatures, None
        return temperatures, (self.columns["top_p"][:batch], self.columns["top_k"][:batch], self.columns["min_p"][:batch])

    def close(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()
        self._staging.clear()
