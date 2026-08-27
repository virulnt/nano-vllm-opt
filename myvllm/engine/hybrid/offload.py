"""GDN 前缀检查点的 host 传输原语：capture（D2H）与 restore（H2D）。

存储层与身份层分工照旧：这里只管 pinned host 张量、GPU staging、stream/event 和
lease，「哪份 state 对应哪个 token 前缀」由 ``hybrid_prefix.HostCheckpointIndex``
持有，放置与准入策略由 scheduler 持有。本模块不认识 token、块哈希或请求状态机。

**为什么不复用 ``HybridSwapManager``。** 那条路径搬的是被抢占、已经冻结的请求：源
state 在整个 D2H 期间没有人会写，因此可以让 copy stream 直接读 active slot。前缀
检查点是周期性落点，producer 不暂停——下一步前向就会把同一块 active state 覆盖掉。
所以这里多一个不可省略的阶段：

    阶段 1（compute stream）：active slot --D2D--> 独立 staging，record snapshot_ready
    阶段 2（copy stream）   ：wait(snapshot_ready) --D2H--> pinned host，record done

producer 的下一步前向排在阶段 1 之后即可，不必等阶段 2；而 staging 在阶段 2 完成
之前不可复用。把阶段 1 去掉，实现就退化成 swap 那套「读冻结源」的假设，而这里的源
并没有被冻结——`tests/engine/hybrid_prefix/test_offload_transfer.py` 里的
``test_capture_survives_immediate_producer_mutation`` 就是这条不变式的证伪用例。

restore 方向同样经 staging 中转：active slot 的跨层视图
``conv_states[:, slot]`` 是非连续的，pinned host 直接写进去会退化成逐层小拷贝，
而且非连续目标的 ``non_blocking`` 语义不可靠。

传输不做 dtype 转换：conv 保持模型 dtype、recurrent 保持 FP32，恢复出来的 state
必须与「一路算过来」逐字节一致，否则前缀命中与未命中会给出不同输出，缓存就不再是
纯粹的性能优化。
"""

from collections import deque
from dataclasses import dataclass
from enum import Enum, auto
from time import monotonic

import torch

from myvllm.engine.hybrid.state import HybridStatePool, hybrid_state_bytes


class HybridPrefixStagingBusy(RuntimeError):
    """没有空闲 staging，本次 capture/restore 只能跳过。

    这是**正常策略分支**，不是设备错误：周期性 write-through 是有界 best-effort
    缓存，调用方记一笔原因后继续跑就行。与它区分开的设备错误一律显式抛出。
    """


class HybridPrefixTransferQuarantined(RuntimeError):
    """无法确认 copy stream 已停止，相关 staging 保留到 teardown，禁止放回空闲池。"""


class TransferKind(Enum):
    CAPTURE = auto()
    RESTORE = auto()


class TransferPhase(Enum):
    RUNNING = auto()
    DONE = auto()
    FAILED = auto()


_RELEASED = -1


@dataclass
class HybridPrefixTransfer:
    """一次 in-flight 的 GDN 检查点传输及其 staging lease。"""

    kind: TransferKind
    host_slot: int
    staging: int
    sequence_id: int
    # active pool 里的槽位：capture 时是 source，restore 时是 destination。
    state_slot: int
    phase: TransferPhase
    started_at: float
    event: torch.cuda.Event | None = None
    error: BaseException | None = None
    ready_at: float | None = None
    cleanup_ready: bool = False


class HybridPrefixOffloadPool:
    """固定容量的 pinned GDN 检查点存储与有界 staging。

    ``capacity`` 份 host 检查点由调用方按槽位号寻址（槽位分配属于
    ``HostCheckpointIndex``），``staging_slots`` 份 GPU staging 决定同时能有几趟
    in-flight 传输。两者的字节数都在构造期定死，热路径不再分配任何大张量。
    """

    def __init__(
        self,
        state_pool: HybridStatePool,
        hf_config,
        capacity: int,
        staging_slots: int,
        world_size: int = 1,
    ) -> None:
        if capacity < 1:
            raise ValueError("HybridPrefixOffloadPool capacity 必须 >= 1")
        if staging_slots < 1:
            raise ValueError("HybridPrefixOffloadPool staging_slots 必须 >= 1")
        self.state_pool = state_pool
        self.capacity = capacity
        self.staging_slots = staging_slots
        conv_states = state_pool.conv_states
        recurrent_states = state_pool.recurrent_states
        self.device = conv_states.device
        # 一份检查点就是某个 active slot 的跨层快照，geometry 直接取自 active pool，
        # 不另算一遍：两者的形状必须永远相同，重算一次就多一个会漂移的事实源。
        layers, _, conv_dim, kernel = conv_states.shape
        _, _, value_heads, key_dim, value_dim = recurrent_states.shape
        # ModelRunner 会把 CUDA 设为进程默认设备，host 张量必须显式要 CPU，
        # 否则 pin_memory 会拒绝一个 CUDA 分配。
        self.conv_host = torch.empty(
            (capacity, layers, conv_dim, kernel),  # (capacity, layers, conv_dim, kernel)
            dtype=conv_states.dtype,
            device="cpu",
            pin_memory=True,
        )
        self.recurrent_host = torch.empty(
            (capacity, layers, value_heads, key_dim, value_dim),
            dtype=recurrent_states.dtype,
            device="cpu",
            pin_memory=True,
        )
        self.conv_staging = torch.empty(
            (staging_slots, layers, conv_dim, kernel),
            dtype=conv_states.dtype,
            device=self.device,
        )
        self.recurrent_staging = torch.empty(
            (staging_slots, layers, value_heads, key_dim, value_dim),
            dtype=recurrent_states.dtype,
            device=self.device,
        )
        expected = hybrid_state_bytes(hf_config, 1, world_size)
        per_checkpoint = self.host_bytes // capacity
        if per_checkpoint != expected:
            raise RuntimeError(
                f"GDN 检查点 geometry 不一致：按 active pool 算出 {per_checkpoint} 字节，"
                f"按 hf_config 算出 {expected} 字节"
            )
        self.copy_stream = torch.cuda.Stream(device=self.device)
        # 每份 staging 各自一对 event：snapshot_ready 让 copy stream 等 D2D 落地，
        # transfer_done 让调用方判断这份 staging 能不能收回、目标能不能读。
        self._snapshot_events = [torch.cuda.Event() for _ in range(staging_slots)]
        self._transfer_events = [torch.cuda.Event() for _ in range(staging_slots)]
        self._free_staging: deque[int] = deque(range(staging_slots))
        self._in_flight: dict[int, HybridPrefixTransfer] = {}

    @property
    def host_bytes(self) -> int:
        return (
            self.conv_host.numel() * self.conv_host.element_size()
            + self.recurrent_host.numel() * self.recurrent_host.element_size()
        )

    @property
    def staging_bytes(self) -> int:
        return (
            self.conv_staging.numel() * self.conv_staging.element_size()
            + self.recurrent_staging.numel() * self.recurrent_staging.element_size()
        )

    def free_staging(self) -> int:
        return len(self._free_staging)

    def in_flight(self) -> int:
        return len(self._in_flight)

    @staticmethod
    def _assert_outside_graph_capture() -> None:
        # graph capture 无法表达跨 stream 的异步传输，而入口随后会领 staging lease：
        # 必须在任何 lease 副作用之前拒绝。replay 前后在 compute stream 上正常发起不受限。
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("CUDA graph capture 期间禁止发起 GDN 检查点 capture/restore")

    def _check_host_slot(self, host_slot: int) -> None:
        if not 0 <= host_slot < self.capacity:
            raise IndexError(f"host 检查点槽位 {host_slot} 越界，容量 {self.capacity}")

    def _lease(self) -> int:
        if not self._free_staging:
            raise HybridPrefixStagingBusy(f"{self.staging_slots} 份 GDN staging 全部在用，本次传输跳过")
        return self._free_staging.popleft()

    def _begin(self, kind: TransferKind, host_slot: int, sequence_id: int) -> HybridPrefixTransfer:
        """登记一趟 in-flight 传输并领取 staging。

        无副作用的校验全部排在领取 staging 之前：越界或没有 active slot 是调用方的
        bug，不能留下半份 lease，也不能被 ``HybridPrefixStagingBusy`` 的容量语义吞掉。
        """
        self._check_host_slot(host_slot)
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
        """标记失败并尽力记一个可轮询的 event，用来确认 DMA 真的停了。"""
        transfer.error = error
        transfer.phase = TransferPhase.FAILED
        transfer.cleanup_ready = False
        try:
            transfer.event = self._transfer_events[transfer.staging]
            transfer.event.record(self.copy_stream)
        except RuntimeError:
            # 连 record 都失败时只能退回同步确认，绝不假定拷贝已经结束。
            transfer.event = None

    def _confirm_failed_stream_stopped(self, transfer: HybridPrefixTransfer) -> None:
        try:
            self.copy_stream.synchronize()
        except RuntimeError as error:
            transfer.error = error
            raise HybridPrefixTransferQuarantined(
                f"seq={transfer.sequence_id} 的 GDN copy stream 无法确认停止，staging "
                f"{transfer.staging} 保留到 teardown"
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
        """把请求当前的 active state 快照下来并异步搬到 host。"""
        self._assert_outside_graph_capture()
        transfer = self._begin(TransferKind.CAPTURE, host_slot, sequence_id)
        staging = transfer.staging
        source_slot = transfer.state_slot
        try:
            # 阶段 1（compute stream）：先把 active slot 定格成一份不可变快照。
            # producer 的下一步前向排在这行之后，因此它覆盖 source 也伤不到副本。
            self.conv_staging[staging].copy_(self.state_pool.conv_states[:, source_slot])
            self.recurrent_staging[staging].copy_(self.state_pool.recurrent_states[:, source_slot])
            snapshot_ready = self._snapshot_events[staging]
            snapshot_ready.record(torch.cuda.current_stream(self.device))
            # 阶段 2（copy stream）：快照落地后异步 D2H，不占用 compute stream。
            with torch.cuda.stream(self.copy_stream):
                self.copy_stream.wait_event(snapshot_ready)
                self.conv_host[host_slot].copy_(self.conv_staging[staging], non_blocking=True)
                self.recurrent_host[host_slot].copy_(self.recurrent_staging[staging], non_blocking=True)
                transfer.event = self._transfer_events[staging]
                transfer.event.record(self.copy_stream)
        except (RuntimeError, TypeError, ValueError) as error:
            self._mark_failed(transfer, error)
        return transfer

    def start_restore(self, host_slot: int, sequence_id: int) -> HybridPrefixTransfer:
        """把一份 host 检查点异步写进请求已预留的 active slot。

        目标槽位在 ``reserve_slot`` 时刚被 compute stream 清零，所以 copy stream
        必须先等那次清零落地，否则 H2D 写进去的内容会被清零覆盖。
        """
        self._assert_outside_graph_capture()
        transfer = self._begin(TransferKind.RESTORE, host_slot, sequence_id)
        staging = transfer.staging
        destination_slot = transfer.state_slot
        try:
            compute_done = self._snapshot_events[staging]
            compute_done.record(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(self.copy_stream):
                self.copy_stream.wait_event(compute_done)
                self.conv_staging[staging].copy_(self.conv_host[host_slot], non_blocking=True)
                self.recurrent_staging[staging].copy_(self.recurrent_host[host_slot], non_blocking=True)
                self.state_pool.conv_states[:, destination_slot].copy_(self.conv_staging[staging])
                self.state_pool.recurrent_states[:, destination_slot].copy_(self.recurrent_staging[staging])
                transfer.event = self._transfer_events[staging]
                transfer.event.record(self.copy_stream)
        except (RuntimeError, TypeError, ValueError) as error:
            self._mark_failed(transfer, error)
        return transfer

    def poll(self, transfer: HybridPrefixTransfer) -> bool:
        """查询传输是否完成；**不同步 CPU**，失败路径显式抛错而不是当作未完成。"""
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
        """让当前 compute stream 排在这次传输之后，消费者据此才能读目标 slot。"""
        if transfer.phase is TransferPhase.FAILED:
            raise RuntimeError("失败的 GDN 检查点传输不能作为前向的依赖") from transfer.error
        assert transfer.event is not None
        torch.cuda.current_stream(self.device).wait_event(transfer.event)

    def release(self, transfer: HybridPrefixTransfer) -> None:
        """交还 staging lease。

        **完成不等于交还**：调用方可能还要读 staging 或按身份做最后一次校验，所以
        归还必须显式。反过来，未完成就归还会让下一次 capture 当场写坏正在被 D2H
        读取的那份快照，因此这里拒绝。
        """
        if transfer.staging == _RELEASED:
            raise RuntimeError("这次 GDN 检查点传输的 staging 已归还，拒绝重复归还")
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
        """同步等一趟传输结束并交还 staging；用于取消已排队的 capture/restore。

        这里允许同步：取消是异常路径，而不同步就无法证明写目标的 DMA 已经停止——
        目标 slot 还在被写的时候还给别的请求，会让那个请求的 state 中途被改写。
        """
        if transfer.staging == _RELEASED:
            return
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
        """结束所有 in-flight 传输并收回 staging；用于 cache reset、abort 与 engine exit。

        这里允许同步——正常路径不会走到，而不同步就无法证明 DMA 已经停止。无法确认
        停止的 staging 保留到 teardown，不放回空闲池。
        """
        for transfer in list(self._in_flight.values()):
            self.drain_transfer(transfer)
