"""协调 hybrid prefix 传输与 GDN active slot 生命周期。"""

from __future__ import annotations

from myvllm.engine.hybrid.offload import (
    HybridPrefixOffloadPool,
    HybridPrefixStagingBusy,
    HybridPrefixTransfer,
)
from myvllm.engine.hybrid.state import HybridStatePool


class HybridPrefixTransferManager:
    """管理 prefix capture/restore 及其资源回收；直接实现 ``Scheduler`` 的 ``HybridPrefixHooks``。"""

    def __init__(
        self,
        offload: HybridPrefixOffloadPool,
        states: HybridStatePool,
    ) -> None:
        self.offload = offload
        self.states = states
        self._prefix_captures: dict[int, HybridPrefixTransfer] = {}
        # 同一 host checkpoint 可被多个请求同时 restore。
        self._prefix_restores: dict[tuple[int, int], HybridPrefixTransfer] = {}

    def prefix_capture_available(self) -> bool:
        """是否有 staging 可发起 capture。"""
        return self.offload.free_staging() > 0

    def start_prefix_capture(self, seq_id: int, host_slot: int) -> bool:
        """发起 GDN capture；无 staging 时返回 False。"""
        try:
            transfer = self.offload.start_capture(host_slot, seq_id)
        except HybridPrefixStagingBusy:
            return False
        self._prefix_captures[host_slot] = transfer
        return True

    def prefix_staging_free(self) -> int:
        """空闲 staging 份数；降级要给同一次准入里的恢复留出一份时需要确切数量。"""
        return self.offload.free_staging()

    def start_prefix_demotion(self, checkpoint_slot: int, host_slot: int) -> bool:
        """发起 GPU 检查点降级；无 staging 时返回 False。与 capture 共用按 host 槽位的轮询与回收。"""
        try:
            transfer = self.offload.start_demotion(host_slot, checkpoint_slot)
        except HybridPrefixStagingBusy:
            return False
        self._prefix_captures[host_slot] = transfer
        return True

    def prefix_restore_available(self) -> bool:
        """是否有 staging 和 active slot 可发起 restore。"""
        return self.offload.free_staging() > 0 and self.states.can_bind

    def start_prefix_restore(self, seq_id: int, host_slot: int, backfill_slot: int = -1) -> bool:
        """预留 active slot 并发起 restore；``backfill_slot`` 为 -1 时不回填 GPU 检查点。"""
        if not self.prefix_restore_available():
            return False
        if (seq_id, host_slot) in self._prefix_restores:
            # 同键再登记会顶掉在途的那一趟：它的 staging 再也没人归还。scheduler 对重新入场的
            # 请求会推迟到旧租约落地，走到这里说明调用方违反了这个约定。
            raise RuntimeError(f"seq {seq_id} 对 host 槽位 {host_slot} 已有一趟未归还的 restore")

        destination_slot = self.states.reserve_slot(seq_id)
        try:
            transfer = self.offload.start_restore(host_slot, seq_id, backfill_slot)
        except HybridPrefixStagingBusy:
            self.states.release_slot(seq_id, destination_slot)
            return False

        self._prefix_restores[seq_id, host_slot] = transfer
        return True

    def order_prefix_restore_before_compute(self, seq_id: int, host_slot: int) -> None:
        """让 compute stream 等待 restore 完成。"""
        self.offload.wait_on_compute(self._prefix_restores[seq_id, host_slot])

    def release_prefix_restore(self, seq_id: int, host_slot: int) -> None:
        """restore 完成后归还 staging。"""
        self.offload.release(self._prefix_restores.pop((seq_id, host_slot)))

    def cancel_prefix_restore(self, seq_id: int, host_slot: int) -> None:
        """取消 restore，并安全回收 staging 与 active slot。"""
        transfer = self._prefix_restores.pop((seq_id, host_slot), None)
        if transfer is not None:
            # 必须先停止 DMA，再允许目标 slot 被复用。
            self.offload.drain_transfer(transfer)

        self.states.release_slot_if_owned(
            seq_id,
            transfer.state_slot if transfer else -1,
        )

    def poll_prefix_capture(self, host_slot: int) -> bool:
        """轮询 capture。"""
        return self.offload.poll(self._prefix_captures[host_slot])

    def release_prefix_capture(self, host_slot: int) -> None:
        """归还已完成 capture 的 staging。"""
        self.offload.release(self._prefix_captures.pop(host_slot))

    def poll_prefix_restore(self, seq_id: int, host_slot: int) -> bool:
        """轮询 restore。"""
        return self.offload.poll(self._prefix_restores[seq_id, host_slot])
