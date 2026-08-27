"""协调 hybrid prefix 的 in-flight 传输与 GDN active-state slot 生命周期。"""

from __future__ import annotations

from myvllm.engine.hybrid.offload import (
    HybridPrefixOffloadPool,
    HybridPrefixStagingBusy,
    HybridPrefixTransfer,
)
from myvllm.engine.hybrid.state import HybridStatePool


class HybridPrefixTransferManager:
    """持有 prefix capture/restore 的传输表，维护 staging 与 state slot 的回收顺序。"""

    def __init__(self, offload: HybridPrefixOffloadPool, states: HybridStatePool) -> None:
        self.offload = offload
        self.states = states
        # scheduler 只认槽位号，event 与 staging 归本管理器。capture 按 host_slot 索引
        # （同一身份同时只会有一趟）；restore 必须按 (seq_id, host_slot) 索引——一份
        # host 检查点可以被多个请求同时读，只按槽位号会互相覆盖。
        self._prefix_captures: dict[int, HybridPrefixTransfer] = {}
        self._prefix_restores: dict[tuple[int, int], HybridPrefixTransfer] = {}

    def capture_available(self) -> bool:
        """还有没有空闲 staging 可以再排一趟 D2H。

        调用方据此在**动目录之前**决定放弃：`reserve_capture` 在池满时会淘汰一份
        READY checkpoint，而那次写入根本不会发生。
        """
        return self.offload.free_staging() > 0

    def start_capture(self, seq_id: int, host_slot: int) -> bool:
        """由 scheduler 在 postprocess 发起 GDN 快照 + D2H；没有 staging 时返回 False。

        返回 False 是“本次缓存写入跳过”这一条正常策略分支，不是错误：设备错误由
        `HybridPrefixOffloadPool` 显式抛出，不会被折叠成容量语义。
        """
        try:
            transfer = self.offload.start_capture(host_slot, seq_id)
        except HybridPrefixStagingBusy:
            return False
        self._prefix_captures[host_slot] = transfer
        return True

    def restore_available(self) -> bool:
        """还有没有资源再接一趟 H2D：一份 staging 加一个空闲 active slot。"""
        return self.offload.free_staging() > 0 and self.states.free_slots > 0

    def start_restore(self, seq_id: int, host_slot: int) -> bool:
        """为请求预留 active slot 并排一趟 H2D；资源不足时完整回滚后返回 False。"""
        if not self.restore_available():
            return False
        destination_slot = self.states.reserve_slot(seq_id)
        try:
            transfer = self.offload.start_restore(host_slot, seq_id)
        except HybridPrefixStagingBusy:
            self.states.release_slot(seq_id, destination_slot)
            return False
        self._prefix_restores[seq_id, host_slot] = transfer
        return True

    def order_restore_before_compute(self, seq_id: int, host_slot: int) -> None:
        """让 compute stream 排在 H2D 之后；不同步 CPU。入队已失败的传输在此抛错。"""
        self.offload.wait_on_compute(self._prefix_restores[seq_id, host_slot])

    def release_restore(self, seq_id: int, host_slot: int) -> None:
        """DMA 已落地：交还 staging；active slot 归请求所有，随请求结束回收。"""
        self.offload.release(self._prefix_restores.pop((seq_id, host_slot)))

    def cancel_restore(self, seq_id: int, host_slot: int) -> None:
        """放弃一趟 in-flight 的 H2D：先确认拷贝停了，再回收 staging 与 active slot。

        顺序不能反——目标 slot 还在被 DMA 写的时候把它还给别的请求，会让那个请求的
        state 在前向中途被改写。
        """
        transfer = self._prefix_restores.pop((seq_id, host_slot), None)
        if transfer is not None:
            self.offload.drain_transfer(transfer)
        self.states.release_slot_if_owned(seq_id, transfer.state_slot if transfer else -1)

    def poll_capture(self, host_slot: int) -> bool:
        """轮询指定 capture 的完成状态。"""
        return self.offload.poll(self._prefix_captures[host_slot])

    def release_capture(self, host_slot: int) -> None:
        """发布 capture 后归还其 staging。"""
        self.offload.release(self._prefix_captures.pop(host_slot))

    def poll_restore(self, seq_id: int, host_slot: int) -> bool:
        """轮询指定 restore 的完成状态。"""
        return self.offload.poll(self._prefix_restores[seq_id, host_slot])
