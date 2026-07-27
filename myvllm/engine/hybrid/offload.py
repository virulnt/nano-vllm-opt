"""GDN 前缀检查点的异步 Host capture / restore。

Capture: active state -> [编码] -> GPU staging -> pinned host
Demote:  GPU checkpoint 槽 -> GPU staging -> pinned host（GPU 淘汰降级）
Restore: pinned host -> GPU staging -> [解码] -> active state [-> GPU checkpoint 回填槽]

staging 隔离 active state，保证异步传输期间数据稳定。host 池、staging 与 GPU 检查点池同一格式
（``CheckpointLayout``）：检查点之间只搬字节，编码与解码只发生在与 FP32 活动态交界的两处。
"""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, auto
from time import monotonic

import torch

from myvllm.engine.hybrid.state import (
    CheckpointLayout,
    HybridStateCheckpointPool,
    HybridStatePool,
    decode_state,
    encode_state,
)

# 与既有测试和观测保持同名：字段名 → host / staging 属性名。
_HOST_ATTR = {"conv_states": "conv_host", "recurrent_states": "recurrent_host"}
_STAGING_ATTR = {"conv_states": "conv_staging", "recurrent_states": "recurrent_staging"}


class HybridPrefixStagingBusy(RuntimeError):
    """当前没有可用 staging；调用方可跳过本次传输。"""


class HybridPrefixTransferQuarantined(RuntimeError):
    """无法确认传输已停止，相关 staging 不可安全复用。"""


class TransferKind(Enum):
    CAPTURE = auto()
    RESTORE = auto()
    DEMOTE = auto()


class TransferPhase(Enum):
    RUNNING = auto()
    DONE = auto()
    FAILED = auto()


_RELEASED = -1


@dataclass
class HybridPrefixTransfer:
    """一次异步 GDN 检查点传输的状态。"""

    kind: TransferKind
    host_slot: int
    staging: int
    sequence_id: int
    # capture 时为源 active slot，restore 时为目标 active slot，demote 时为源 GPU 检查点槽。
    state_slot: int
    phase: TransferPhase
    started_at: float
    event: torch.cuda.Event | None = None
    error: BaseException | None = None
    ready_at: float | None = None
    cleanup_ready: bool = False


class HybridPrefixOffloadPool:
    """固定容量的 pinned host 检查点池和 GPU staging 池。"""

    def __init__(
        self,
        state_pool: HybridStatePool,
        hf_config,
        capacity: int,
        staging_slots: int,
        world_size: int = 1,
        checkpoints: HybridStateCheckpointPool | None = None,
        checkpoint_dtype: str = "fp32",
    ) -> None:
        if capacity < 1:
            raise ValueError("HybridPrefixOffloadPool capacity 必须 >= 1")
        if staging_slots < 1:
            raise ValueError("HybridPrefixOffloadPool staging_slots 必须 >= 1")

        self.state_pool = state_pool
        # 仅作 restore 回填的目标；为 None 时 restore 不能要求回填。
        self.checkpoints = checkpoints
        self.capacity = capacity
        self.staging_slots = staging_slots

        if checkpoints is not None and checkpoints.dtype != checkpoint_dtype:
            raise ValueError(f"host 层格式 {checkpoint_dtype!r} 与 GPU 检查点池 {checkpoints.dtype!r} 不一致")
        self.checkpoint_dtype = checkpoint_dtype
        self.device = state_pool.conv_states.device
        self.layout = CheckpointLayout.from_config(hf_config, checkpoint_dtype, world_size)

        # 检查点字段的层内形状必须与 active state pool 一致，编码 / 解码才能直接对位。
        conv_shape = (state_pool.conv_states.shape[0], *state_pool.conv_states.shape[2:])
        recurrent_shape = (state_pool.recurrent_states.shape[0], *state_pool.recurrent_states.shape[2:])
        fields = {name: shape for name, shape, _ in self.layout.fields}
        conv_dtype = self.layout.fields[0][2]
        state_field = "recurrent_states" if checkpoint_dtype == "fp32" else "recurrent_q"
        if (
            fields["conv_states"] != conv_shape
            or fields[state_field] != recurrent_shape
            or conv_dtype != state_pool.conv_states.dtype
        ):
            raise RuntimeError(
                f"GDN 检查点 geometry 不一致：active pool 为 conv {conv_shape} {state_pool.conv_states.dtype} / "
                f"recurrent {recurrent_shape}，按 hf_config 为 conv {fields['conv_states']} {conv_dtype} / "
                f"recurrent {fields[state_field]}"
            )

        # pinned memory 必须显式分配在 CPU。
        self.host_fields = self.layout.alloc(capacity, "cpu", slot_first=True, pin_memory=True)
        self.staging_fields = self.layout.alloc(staging_slots, self.device, slot_first=True)
        for name in self.host_fields:
            setattr(self, _HOST_ATTR.get(name, f"{name}_host"), self.host_fields[name])
            setattr(self, _STAGING_ATTR.get(name, f"{name}_staging"), self.staging_fields[name])

        self.copy_stream = torch.cuda.Stream(device=self.device)
        # 每份 staging 独占快照就绪和传输完成事件。
        self._snapshot_events = [torch.cuda.Event() for _ in range(staging_slots)]
        self._transfer_events = [torch.cuda.Event() for _ in range(staging_slots)]
        self._free_staging: deque[int] = deque(range(staging_slots))
        self._in_flight: dict[int, HybridPrefixTransfer] = {}

    @property
    def host_bytes(self) -> int:
        return sum(tensor.numel() * tensor.element_size() for tensor in self.host_fields.values())

    @property
    def staging_bytes(self) -> int:
        return sum(tensor.numel() * tensor.element_size() for tensor in self.staging_fields.values())

    def _host_at(self, host_slot: int) -> tuple[torch.Tensor, ...]:
        return tuple(tensor[host_slot] for tensor in self.host_fields.values())

    def _staging_at(self, staging: int) -> tuple[torch.Tensor, ...]:
        return tuple(tensor[staging] for tensor in self.staging_fields.values())

    def free_staging(self) -> int:
        return len(self._free_staging)

    def in_flight(self) -> int:
        return len(self._in_flight)

    @staticmethod
    def _assert_outside_graph_capture() -> None:
        # DMA 在 graph capture 外调度，必须在领取 staging 前拒绝。
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("CUDA graph capture 期间禁止发起 GDN 检查点 capture/restore")

    def _check_host_slot(self, host_slot: int) -> None:
        if not 0 <= host_slot < self.capacity:
            raise IndexError(f"host 检查点槽位 {host_slot} 越界，容量 {self.capacity}")

    def _lease(self) -> int:
        if not self._free_staging:
            raise HybridPrefixStagingBusy(f"{self.staging_slots} 份 GDN staging 全部在用，本次传输跳过")
        return self._free_staging.popleft()

    def _begin(
        self, kind: TransferKind, host_slot: int, sequence_id: int, state_slot: int | None = None
    ) -> HybridPrefixTransfer:
        """校验资源、领取 staging 并登记传输。"""
        # 无副作用校验先于 staging lease。
        self._check_host_slot(host_slot)
        if state_slot is None:
            state_slot = self.state_pool.slot_for(sequence_id)
        staging = self._lease()
        transfer = HybridPrefixTransfer(
            kind=kind,
            host_slot=host_slot,
            staging=staging,
            sequence_id=sequence_id,
            state_slot=state_slot,
            phase=TransferPhase.RUNNING,
            started_at=monotonic(),
        )
        self._in_flight[staging] = transfer
        return transfer

    def _mark_failed(self, transfer: HybridPrefixTransfer, error: BaseException) -> None:
        """标记失败，并跟踪 copy stream 何时可安全回收。"""
        transfer.error = error
        transfer.phase = TransferPhase.FAILED
        transfer.cleanup_ready = False
        try:
            transfer.event = self._transfer_events[transfer.staging]
            transfer.event.record(self.copy_stream)
        except RuntimeError:
            # event 无法记录时只能同步确认 DMA 已停止。
            transfer.event = None

    def _confirm_failed_stream_stopped(self, transfer: HybridPrefixTransfer) -> None:
        try:
            self.copy_stream.synchronize()
        except RuntimeError as error:
            transfer.error = error
            raise HybridPrefixTransferQuarantined(
                f"seq={transfer.sequence_id} 的 GDN copy stream 无法确认停止，"
                f"staging {transfer.staging} 保留到 teardown"
            ) from error
        transfer.cleanup_ready = True

    def _failed_copy_ready(self, transfer: HybridPrefixTransfer) -> bool:
        if transfer.cleanup_ready:
            return True
        if transfer.event is None:
            self._confirm_failed_stream_stopped(transfer)
            return True
        try:
            ready = transfer.event.query()
        except RuntimeError as error:
            transfer.error = error
            self._confirm_failed_stream_stopped(transfer)
            return True
        transfer.cleanup_ready = ready
        return ready

    def start_capture(self, host_slot: int, sequence_id: int) -> HybridPrefixTransfer:
        """快照 active state，并异步写入 host。"""
        self._assert_outside_graph_capture()
        transfer = self._begin(TransferKind.CAPTURE, host_slot, sequence_id)
        source_slot = transfer.state_slot
        conv_source = self.state_pool.conv_states[:, source_slot]
        recurrent_source = self.state_pool.recurrent_states[:, source_slot]
        return self._snapshot_to_host(
            transfer,
            lambda staging: encode_state(self.checkpoint_dtype, conv_source, recurrent_source, staging),
        )

    def start_demotion(self, host_slot: int, checkpoint_slot: int) -> HybridPrefixTransfer:
        """快照一个刚被淘汰的 GPU 检查点槽，并异步写入 host。

        调用方必须在该槽的任何新写入（步末保存或回填）入队之前调用：快照排在 compute
        stream 上，新写入要么同在 compute stream 之后，要么在 copy stream 上等待一个
        晚于快照记录的 compute 事件。
        """
        self._assert_outside_graph_capture()
        if self.checkpoints is None:
            raise RuntimeError("没有 GPU 检查点池，不能降级")
        if not 0 <= checkpoint_slot < self.checkpoints.capacity:
            raise IndexError(f"GDN 检查点槽位 {checkpoint_slot} 越界，容量 {self.checkpoints.capacity}")
        transfer = self._begin(TransferKind.DEMOTE, host_slot, -1, checkpoint_slot)
        source = self.checkpoints.slot_fields(checkpoint_slot)

        def copy_fields(staging: tuple[torch.Tensor, ...]) -> None:
            # 两层同格式：降级只搬字节，不经过编码。
            for destination, field in zip(staging, source, strict=True):
                destination.copy_(field)

        return self._snapshot_to_host(transfer, copy_fields)

    def _snapshot_to_host(
        self, transfer: HybridPrefixTransfer, fill_staging: Callable[[tuple[torch.Tensor, ...]], None]
    ) -> HybridPrefixTransfer:
        staging = transfer.staging
        host_slot = transfer.host_slot
        try:
            # 先在 compute stream 上 D2D 快照（capture 时顺带编码），源随后被覆盖也不影响这一份。
            staging_fields = self._staging_at(staging)
            fill_staging(staging_fields)
            snapshot_ready = self._snapshot_events[staging]
            snapshot_ready.record(torch.cuda.current_stream(self.device))

            # 快照完成后由 copy stream 异步 D2H。
            with torch.cuda.stream(self.copy_stream):
                self.copy_stream.wait_event(snapshot_ready)
                for host, field in zip(self._host_at(host_slot), staging_fields, strict=True):
                    host.copy_(field, non_blocking=True)
                transfer.event = self._transfer_events[staging]
                transfer.event.record(self.copy_stream)
        except (RuntimeError, TypeError, ValueError) as error:
            self._mark_failed(transfer, error)

        return transfer

    def start_restore(self, host_slot: int, sequence_id: int, backfill_slot: int = -1) -> HybridPrefixTransfer:
        """把 host 检查点异步恢复到已预留的 active slot，可选同时回填一个 GPU 检查点槽。

        回填拷贝排在完成事件之前：这个事件同时覆盖 staging 的最后一次读取与回填槽的
        写入，staging 的回收条件和回填槽的发布条件因此是同一个。
        """
        self._assert_outside_graph_capture()
        if backfill_slot != -1:
            if self.checkpoints is None:
                raise RuntimeError("没有 GPU 检查点池，restore 不能回填")
            # 越界检查先于 staging lease，保持 _begin 的无副作用校验顺序。
            if not 0 <= backfill_slot < self.checkpoints.capacity:
                raise IndexError(f"GDN 检查点回填槽位 {backfill_slot} 越界，容量 {self.checkpoints.capacity}")
        transfer = self._begin(TransferKind.RESTORE, host_slot, sequence_id)
        staging = transfer.staging
        destination_slot = transfer.state_slot

        try:
            # 目标 slot 与回填槽都可能仍被此前的 compute kernel 访问，覆盖写入排在其后。
            compute_done = self._snapshot_events[staging]
            compute_done.record(torch.cuda.current_stream(self.device))

            with torch.cuda.stream(self.copy_stream):
                self.copy_stream.wait_event(compute_done)
                staging_fields = self._staging_at(staging)
                for field, host in zip(staging_fields, self._host_at(host_slot), strict=True):
                    field.copy_(host, non_blocking=True)
                # 解码在 copy stream 上、完成事件之前：事件同时覆盖解码对 staging 的读取。
                decode_state(
                    self.checkpoint_dtype,
                    staging_fields,
                    self.state_pool.conv_states[:, destination_slot],
                    self.state_pool.recurrent_states[:, destination_slot],
                )
                if backfill_slot != -1:
                    for destination, field in zip(
                        self.checkpoints.slot_fields(backfill_slot), staging_fields, strict=True
                    ):
                        destination.copy_(field)
                transfer.event = self._transfer_events[staging]
                transfer.event.record(self.copy_stream)
        except (RuntimeError, TypeError, ValueError) as error:
            self._mark_failed(transfer, error)

        return transfer

    def poll(self, transfer: HybridPrefixTransfer) -> bool:
        """非阻塞查询传输状态；失败时显式抛错。"""
        if transfer.phase is TransferPhase.DONE:
            return True
        if transfer.phase is TransferPhase.FAILED:
            if not self._failed_copy_ready(transfer):
                return False
            raise RuntimeError("GDN 检查点传输失败") from transfer.error

        assert transfer.event is not None
        try:
            ready = transfer.event.query()
        except RuntimeError as error:
            transfer.error = error
            transfer.phase = TransferPhase.FAILED
            self._confirm_failed_stream_stopped(transfer)
            raise RuntimeError("GDN 检查点传输失败") from error

        if not ready:
            return False
        transfer.phase = TransferPhase.DONE
        transfer.ready_at = monotonic()
        transfer.cleanup_ready = True
        return True

    def wait_on_compute(self, transfer: HybridPrefixTransfer) -> None:
        """让当前 compute stream 等待本次传输完成。"""
        if transfer.phase is TransferPhase.FAILED:
            raise RuntimeError("失败的 GDN 检查点传输不能作为前向的依赖") from transfer.error
        assert transfer.event is not None
        torch.cuda.current_stream(self.device).wait_event(transfer.event)

    def release(self, transfer: HybridPrefixTransfer) -> None:
        """在传输可安全回收后归还 staging。"""
        if transfer.staging == _RELEASED:
            raise RuntimeError("这次 GDN 检查点传输的 staging 已归还，拒绝重复归还")
        # DMA 未完成时 staging 仍可能正在被访问。
        if transfer.phase is TransferPhase.RUNNING:
            raise RuntimeError("GDN 检查点传输未完成，不能归还 staging")
        if transfer.phase is TransferPhase.FAILED and not transfer.cleanup_ready:
            raise HybridPrefixTransferQuarantined(
                f"seq={transfer.sequence_id} 的失败传输尚未确认停止，staging {transfer.staging} 不能回收"
            )

        self._in_flight.pop(transfer.staging, None)
        self._free_staging.append(transfer.staging)
        transfer.staging = _RELEASED

    def drain_transfer(self, transfer: HybridPrefixTransfer) -> None:
        """同步结束并回收一趟被取消的传输。"""
        if transfer.staging == _RELEASED:
            return

        # 取消时先停止 DMA，目标资源才能安全复用。
        if transfer.phase is TransferPhase.RUNNING and transfer.event is not None:
            try:
                transfer.event.synchronize()
                transfer.phase = TransferPhase.DONE
                transfer.cleanup_ready = True
            except RuntimeError as error:
                self._mark_failed(transfer, error)

        if transfer.phase is TransferPhase.FAILED and not transfer.cleanup_ready:
            self._confirm_failed_stream_stopped(transfer)
        self.release(transfer)

    def drain(self) -> None:
        """在 reset、abort 或退出时结束所有在途传输。"""
        for transfer in list(self._in_flight.values()):
            self.drain_transfer(transfer)
