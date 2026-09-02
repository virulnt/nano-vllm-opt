"""GDN 前缀检查点目录。

使用 KV 链式块哈希索引 GPU / Host 检查点，并管理复用边界与生命周期。
"""

from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from myvllm.engine.sequence import Sequence


def is_hybrid_model(hf_config) -> bool:
    """模型是否包含需要跨步保留状态的 linear-attention 层。"""
    return "linear_attention" in (getattr(hf_config, "layer_types", None) or [])


@dataclass
class HybridStateIndexStats:
    """GPU GDN 检查点统计。"""

    lookups: int = 0
    hits: int = 0
    # KV 已命中的查询数。
    lookups_with_kv_prefix: int = 0
    # 实际跳过前向的块数。
    reused_blocks: int = 0
    published: int = 0
    # 非固定 interval 的 KV 边界检查点。
    kv_frontier_reserved: int = 0
    # KV 已命中但缺少 GDN 检查点的块数。
    clamped_blocks: int = 0
    duplicates_dropped: int = 0
    evictions: int = 0
    reserve_failures: int = 0
    aborted: int = 0
    arc_b1_ghost_hits: int = 0
    arc_b2_ghost_hits: int = 0
    pinned_victim_skips: int = 0


class HybridStateIndex:
    """固定容量的 GPU GDN 检查点目录，支持 LRU 或 pin-aware ARC。

    ``reserve`` 先占用物理槽位，``publish`` 才赋予 canonical 内容身份。因此 ARC
    将 pending save 单独记入 T1/T2 的逻辑容量，不能复用 KV block 的 active/free 队列。
    """

    def __init__(
        self,
        capacity: int,
        interval: int,
        block_size: int,
        policy: str = "lru",
    ) -> None:
        if capacity < 1:
            raise ValueError("HybridStateIndex capacity 必须 >= 1")
        if interval < block_size or interval % block_size != 0:
            raise ValueError(f"检查点间隔 {interval} 必须是 block size {block_size} 的正整数倍")
        if policy not in ("lru", "arc"):
            raise ValueError("hybrid_state_gpu_eviction_policy 必须是 'lru' 或 'arc'")

        self.capacity = capacity
        self.interval = interval
        self.block_size = block_size
        self.policy = policy
        self.stats = HybridStateIndexStats()
        self._hash_to_slot: dict[int, int] = {}
        self._slot_hash: list[int] = [-1] * capacity
        self._free: deque[int] = deque(range(capacity))
        # LRU: slot -> None，左端最旧。ARC: hash -> slot，左端最旧。
        self._lru: OrderedDict[int, None] = OrderedDict()
        self._t1: OrderedDict[int, int] = OrderedDict()
        self._t2: OrderedDict[int, int] = OrderedDict()
        self._b1: OrderedDict[int, None] = OrderedDict()
        self._b2: OrderedDict[int, None] = OrderedDict()
        self._pending_t1: dict[int, int] = {}
        self._pending_t2: dict[int, int] = {}
        self.target_t1 = 0
        self._pins: dict[int, int] = {}

    def __len__(self) -> int:
        return len(self._hash_to_slot)

    def lookup(self, content_hash: int) -> int:
        """查询已发布槽位；未命中返回 -1。"""
        return self._hash_to_slot.get(content_hash, -1)

    def longest_checkpointed_prefix(self, block_hashes: list[int]) -> int:
        """返回 KV 命中范围内最深的 GDN 检查点边界。"""
        for num_blocks in range(len(block_hashes), 0, -1):
            if self.lookup(block_hashes[num_blocks - 1]) != -1:
                return num_blocks
        return 0

    def record_allocation(self, kv_hit_blocks: int, cached_blocks: int) -> None:
        """记录一次真实的前缀分配结果。"""
        self.stats.lookups += 1
        if kv_hit_blocks > 0:
            self.stats.lookups_with_kv_prefix += 1
        if cached_blocks > 0:
            self.stats.hits += 1
        self.stats.reused_blocks += cached_blocks
        self.stats.clamped_blocks += kv_hit_blocks - cached_blocks

    def orphan_slots(self, live_block_hashes) -> int:
        """统计已无对应 KV 哈希的已发布槽位。"""
        return sum(1 for content_hash in self._hash_to_slot if content_hash not in live_block_hashes)

    def policy_stats(self) -> dict[str, int | str]:
        """返回 replacement policy 的瞬时分区快照。"""
        return {
            "policy": self.policy,
            "target_t1": self.target_t1 if self.policy == "arc" else 0,
            "t1_size": len(self._t1),
            "t2_size": len(self._t2),
            "pending_t1_size": len(self._pending_t1),
            "pending_t2_size": len(self._pending_t2),
            "b1_size": len(self._b1),
            "b2_size": len(self._b2),
        }

    def acquire(self, content_hash: int) -> int:
        """命中并 pin 槽位；未命中返回 -1。"""
        slot = self._hash_to_slot.get(content_hash, -1)
        if slot == -1:
            return -1
        self._pins[slot] = self._pins.get(slot, 0) + 1
        if self.policy == "lru":
            self._lru.move_to_end(slot)
        elif content_hash in self._t1:
            del self._t1[content_hash]
            self._t2[content_hash] = slot
        else:
            self._t2.move_to_end(content_hash)
        return slot

    def release(self, slot: int) -> None:
        """归还一次 pin。"""
        remaining = self._pins.get(slot, 0) - 1
        if remaining < 0:
            raise RuntimeError(f"GDN 检查点槽位 {slot} 的 pin 计数已归零，拒绝重复 release")
        if remaining == 0:
            self._pins.pop(slot)
        else:
            self._pins[slot] = remaining

    def reserve(self, hash_hint: int = -1) -> int:
        """预留 pending 槽位；ARC 必须提供 reserve 前的内容哈希 hint。"""
        if self.policy == "lru":
            if self._free:
                slot = self._free.popleft()
            else:
                slot = self._evict_lru_one()
                if slot == -1:
                    self.stats.reserve_failures += 1
                    return -1
            self._pins[slot] = self._pins.get(slot, 0) + 1
            return slot

        if hash_hint == -1:
            raise ValueError("ARC reserve 必须提供 canonical hash preview")
        return self._reserve_arc(hash_hint)

    def _evict_lru_one(self) -> int:
        for slot in self._lru:
            if slot not in self._pins:
                self._lru.pop(slot)
                del self._hash_to_slot[self._slot_hash[slot]]
                self._slot_hash[slot] = -1
                self.stats.evictions += 1
                return slot
        return -1

    def _arc_partition_sizes(self) -> tuple[int, int]:
        return (
            len(self._t1) + len(self._pending_t1),
            len(self._t2) + len(self._pending_t2),
        )

    def _arc_find_victim(self, partition: OrderedDict[int, int]) -> tuple[int, int] | None:
        for content_hash, slot in partition.items():
            if slot not in self._pins:
                return content_hash, slot
            self.stats.pinned_victim_skips += 1
        return None

    def _arc_replace(self, incoming_in_b2: bool) -> int:
        n1, _ = self._arc_partition_sizes()
        prefer_t1 = n1 > self.target_t1 or (incoming_in_b2 and n1 == self.target_t1)
        first, second = (self._t1, self._t2) if prefer_t1 else (self._t2, self._t1)
        victim = self._arc_find_victim(first) or self._arc_find_victim(second)
        if victim is None:
            return -1

        content_hash, slot = victim
        actual = self._t1 if content_hash in self._t1 else self._t2
        del actual[content_hash]
        del self._hash_to_slot[content_hash]
        self._slot_hash[slot] = -1
        ghost, other_ghost = (self._b1, self._b2) if actual is self._t1 else (self._b2, self._b1)
        other_ghost.pop(content_hash, None)
        ghost[content_hash] = None
        self.stats.evictions += 1
        return slot

    def _arc_prune_ghosts(self) -> None:
        n1, n2 = self._arc_partition_sizes()
        while self._b1 and n1 + len(self._b1) > self.capacity:
            self._b1.popitem(last=False)
        while self._b2 and n2 + len(self._b2) > self.capacity:
            self._b2.popitem(last=False)
        while self._b2 and n1 + n2 + len(self._b1) + len(self._b2) > 2 * self.capacity:
            self._b2.popitem(last=False)
        while self._b1 and n1 + n2 + len(self._b1) + len(self._b2) > 2 * self.capacity:
            self._b1.popitem(last=False)

    def _reserve_arc(self, hash_hint: int) -> int:
        in_b1 = hash_hint in self._b1
        in_b2 = hash_hint in self._b2
        if self._free:
            slot = self._free.popleft()
        else:
            slot = self._arc_replace(in_b2)
            if slot == -1:
                self.stats.reserve_failures += 1
                return -1

        # 只在物理槽位已成功拿到后改变 ghost / target；失败 reserve 必须无副作用。
        if in_b1:
            self.target_t1 = min(
                self.capacity,
                self.target_t1 + max(1, len(self._b2) // max(1, len(self._b1))),
            )
            self._b1.pop(hash_hint)
            self.stats.arc_b1_ghost_hits += 1
            self._pending_t2[slot] = hash_hint
        elif in_b2:
            self.target_t1 = max(
                0,
                self.target_t1 - max(1, len(self._b1) // max(1, len(self._b2))),
            )
            self._b2.pop(hash_hint)
            self.stats.arc_b2_ghost_hits += 1
            self._pending_t2[slot] = hash_hint
        else:
            self._pending_t1[slot] = hash_hint
        self._pins[slot] = self._pins.get(slot, 0) + 1
        self._arc_prune_ghosts()
        return slot

    def publish(self, slot: int, content_hash: int) -> None:
        """发布 pending 槽位；重复内容保留已有槽位。"""
        if self.policy == "lru":
            self.release(slot)
            existing = self._hash_to_slot.get(content_hash, -1)
            if existing != -1:
                self._lru.move_to_end(existing)
                self._slot_hash[slot] = -1
                self._free.append(slot)
                self.stats.duplicates_dropped += 1
                return

            self._hash_to_slot[content_hash] = slot
            self._slot_hash[slot] = content_hash
            self._lru[slot] = None
            self._lru.move_to_end(slot)
            self.stats.published += 1
            return

        pending = self._pending_t1.pop(slot, None)
        destination = self._t1
        if pending is None:
            pending = self._pending_t2.pop(slot, None)
            destination = self._t2
        if pending is None:
            raise RuntimeError(f"GDN 检查点槽位 {slot} 不处于 pending ARC 分区，拒绝发布")
        self.release(slot)
        existing = self._hash_to_slot.get(content_hash, -1)
        if existing != -1:
            if content_hash in self._t1:
                del self._t1[content_hash]
                self._t2[content_hash] = existing
            else:
                self._t2.move_to_end(content_hash)
            self._slot_hash[slot] = -1
            self._free.append(slot)
            self.stats.duplicates_dropped += 1
            self._arc_prune_ghosts()
            return

        self._hash_to_slot[content_hash] = slot
        self._slot_hash[slot] = content_hash
        destination[content_hash] = slot
        self.stats.published += 1
        self._arc_prune_ghosts()

    def abort(self, slot: int) -> None:
        """放弃一个 pending 槽位。"""
        if self.policy == "arc":
            pending = self._pending_t1.pop(slot, None)
            if pending is None and slot not in self._pending_t2:
                raise RuntimeError(f"GDN 检查点槽位 {slot} 不处于 pending ARC 分区，拒绝放弃")
            self._pending_t2.pop(slot, None)
        self.release(slot)
        self._slot_hash[slot] = -1
        self._free.append(slot)
        self.stats.aborted += 1

    def reset(self) -> None:
        """清空目录；存在 pin 时禁止重置。"""
        if self._pins:
            raise RuntimeError(f"仍有 {len(self._pins)} 个 GDN 检查点槽位被钉住，不能重置目录")
        self._hash_to_slot.clear()
        self._slot_hash = [-1] * self.capacity
        self._lru.clear()
        self._t1.clear()
        self._t2.clear()
        self._b1.clear()
        self._b2.clear()
        self._pending_t1.clear()
        self._pending_t2.clear()
        self.target_t1 = 0
        self._free = deque(range(self.capacity))


@dataclass(frozen=True)
class HybridPrefixMatch:
    """GPU / Host 两层检查点匹配结果。"""

    num_blocks: int
    tier: str
    content_hash: int


_NO_MATCH = HybridPrefixMatch(0, "none", -1)


def match_checkpoint_prefix(
    block_hashes: list[int],
    gpu_index: HybridStateIndex,
    host_index: "HostCheckpointIndex | None" = None,
) -> HybridPrefixMatch:
    """返回两层中最深的可恢复边界，同深度优先 GPU。"""
    for num_blocks in range(len(block_hashes), 0, -1):
        content_hash = block_hashes[num_blocks - 1]
        if gpu_index.lookup(content_hash) != -1:
            return HybridPrefixMatch(num_blocks, "gpu", content_hash)
        if host_index is not None and host_index.lookup(content_hash) != -1:
            return HybridPrefixMatch(num_blocks, "host", content_hash)
    return _NO_MATCH


@dataclass(frozen=True)
class HostCheckpointHandle:
    """Host 检查点身份，用于拒绝 stale completion。"""

    slot: int
    generation: int
    epoch: int
    content_hash: int


@dataclass
class GDNPrefixState:
    """单个请求的 GDN 前缀检查点状态。"""

    # 前向前读取 / 前向后写回的 GPU checkpoint。
    load_slot: int = -1
    save_slot: int = -1
    # reserve 前预览的链式哈希；只留在 scheduler 侧，不随 Sequence 过进 worker。
    save_hash_hint: int = -1
    # 当前命中的检查点层级。
    tier: str = "none"
    # 已 pin 的 Host checkpoint。
    handle: HostCheckpointHandle | None = None
    # Host restore 完成前不可推进到该边界。
    pending_tokens: int = 0
    # KV 命中的最深边界，可作为额外检查点位置。
    kv_frontier_tokens: int = -1

    def bind_host(self, handle: HostCheckpointHandle, pending_tokens: int) -> None:
        """绑定一次已 pin 的 Host 命中。"""
        if pending_tokens <= 0:
            raise ValueError(f"host 命中的 pending 边界必须为正，实际 {pending_tokens}")
        if self.handle is not None:
            raise RuntimeError("已持有 host 检查点 handle，重复 bind 会漏还前一个 pin")
        self.handle = handle
        self.pending_tokens = pending_tokens

    def release_host(self) -> int:
        """清除 Host restore 状态并返回对应边界。"""
        pending = self.pending_tokens
        self.handle = None
        self.pending_tokens = 0
        return pending


@dataclass
class HostCheckpointIndexStats:
    """Host GDN 检查点统计。"""

    probes: int = 0
    hits: int = 0
    admitted: int = 0
    completed: int = 0
    # 仅 restore 完成后计入。
    restored_blocks: int = 0
    # staging 忙导致 Host restore 等待的次数。
    lease_waits: int = 0
    published: int = 0
    duplicates_dropped: int = 0
    evictions: int = 0
    reserve_failures: int = 0
    aborted: int = 0
    # 设备或传输错误。
    transfer_failures: int = 0
    # staging 不足且目录尚未改变时跳过。
    skipped_no_staging: int = 0


_HOST_FREE = 0
_HOST_CAPTURING = 1
_HOST_READY = 2


class HostCheckpointIndex:
    """固定容量的 Host GDN 检查点目录。"""

    def __init__(self, capacity: int, interval: int, block_size: int) -> None:
        if capacity < 1:
            raise ValueError("HostCheckpointIndex capacity 必须 >= 1")
        if interval < block_size or interval % block_size != 0:
            raise ValueError(f"检查点间隔 {interval} 必须是 block size {block_size} 的正整数倍")

        self.capacity = capacity
        self.interval = interval
        self.block_size = block_size
        self.stats = HostCheckpointIndexStats()
        # epoch 处理 reset，generation 处理 slot 身份复用。
        self._epoch = 0
        self._hash_to_slot: dict[int, int] = {}
        self._slot_hash: list[int] = [-1] * capacity
        self._slot_phase: list[int] = [_HOST_FREE] * capacity
        self._slot_generation: list[int] = [0] * capacity
        self._capturing: dict[int, int] = {}
        self._free: deque[int] = deque(range(capacity))
        # 仅 READY slot 进入 LRU，最左端最旧。
        self._lru: OrderedDict[int, None] = OrderedDict()
        self._pins: dict[int, int] = {}

    def __len__(self) -> int:
        return len(self._hash_to_slot)

    @property
    def epoch(self) -> int:
        """当前目录 epoch。"""
        return self._epoch

    def lookup(self, content_hash: int) -> int:
        """查询 READY 检查点；未命中返回 -1。"""
        return self._hash_to_slot.get(content_hash, -1)

    def reserve_capture(self, content_hash: int) -> int:
        """为 D2H capture 预留槽位。"""
        if content_hash in self._hash_to_slot or content_hash in self._capturing:
            self.stats.duplicates_dropped += 1
            return -1

        if self._free:
            slot = self._free.popleft()
        else:
            slot = self._evict_one()
            if slot == -1:
                self.stats.reserve_failures += 1
                return -1

        self._slot_phase[slot] = _HOST_CAPTURING
        self._slot_hash[slot] = content_hash
        self._capturing[content_hash] = slot
        return slot

    def _evict_one(self) -> int:
        for slot in self._lru:
            if slot not in self._pins:
                self._lru.pop(slot)
                del self._hash_to_slot[self._slot_hash[slot]]
                self._discard_identity(slot)
                self.stats.evictions += 1
                return slot
        return -1

    def _discard_identity(self, slot: int) -> None:
        """销毁 slot 身份，使旧 handle 失效。"""
        self._slot_hash[slot] = -1
        self._slot_phase[slot] = _HOST_FREE
        self._slot_generation[slot] += 1

    def _check_capturing(self, slot: int) -> int:
        if not 0 <= slot < self.capacity:
            raise IndexError(f"host 检查点槽位 {slot} 越界，容量 {self.capacity}")
        if self._slot_phase[slot] != _HOST_CAPTURING:
            raise RuntimeError(f"host 检查点槽位 {slot} 不处于 CAPTURING，拒绝发布或放弃")
        return self._slot_hash[slot]

    def publish(self, slot: int, content_hash: int) -> None:
        """将完成 D2H 的槽位发布为 READY。"""
        reserved = self._check_capturing(slot)
        if reserved != content_hash:
            raise RuntimeError(f"host 检查点槽位 {slot} 预留身份 {reserved}，拒绝以 {content_hash} 发布")

        del self._capturing[content_hash]
        self._slot_phase[slot] = _HOST_READY
        self._hash_to_slot[content_hash] = slot
        self._lru[slot] = None
        self._lru.move_to_end(slot)
        self.stats.published += 1

    def abort(self, slot: int) -> None:
        """放弃一个 CAPTURING 槽位。"""
        self._discard_capturing(slot)
        self.stats.aborted += 1

    def fail_capture(self, slot: int) -> None:
        """因设备或传输错误放弃 capture。"""
        self._discard_capturing(slot)
        self.stats.transfer_failures += 1

    def _discard_capturing(self, slot: int) -> None:
        content_hash = self._check_capturing(slot)
        del self._capturing[content_hash]
        self._discard_identity(slot)
        self._free.append(slot)

    def acquire(self, content_hash: int) -> HostCheckpointHandle | None:
        """命中并 pin Host 检查点。"""
        slot = self._hash_to_slot.get(content_hash, -1)
        if slot == -1:
            return None

        self._pins[slot] = self._pins.get(slot, 0) + 1
        self._lru.move_to_end(slot)
        return HostCheckpointHandle(
            slot,
            self._slot_generation[slot],
            self._epoch,
            content_hash,
        )

    def release(self, handle: HostCheckpointHandle) -> None:
        """归还 pin；stale handle 显式报错。"""
        slot = handle.slot
        if not 0 <= slot < self.capacity:
            raise IndexError(f"host 检查点槽位 {slot} 越界，容量 {self.capacity}")

        if handle.epoch != self._epoch or self._slot_generation[slot] != handle.generation:
            raise RuntimeError(
                f"host 检查点槽位 {slot} 的身份已变"
                f"（epoch {handle.epoch}→{self._epoch}，"
                f"generation {handle.generation}→{self._slot_generation[slot]}），"
                "拒绝 stale release"
            )

        remaining = self._pins.get(slot, 0) - 1
        if remaining < 0:
            raise RuntimeError(f"host 检查点槽位 {slot} 的 pin 计数已归零，拒绝重复 release")
        if remaining == 0:
            self._pins.pop(slot)
        else:
            self._pins[slot] = remaining

    def reset(self) -> None:
        """清空目录；存在 pin 或 capture 时禁止重置。"""
        if self._pins:
            raise RuntimeError(f"仍有 {len(self._pins)} 个 host 检查点槽位被钉住，不能重置目录")
        if self._capturing:
            raise RuntimeError(f"仍有 {len(self._capturing)} 份 host 检查点在传输，不能重置目录")

        self._epoch += 1
        self._hash_to_slot.clear()
        self._slot_hash = [-1] * self.capacity
        self._slot_phase = [_HOST_FREE] * self.capacity
        # reset 后所有旧 handle 都必须失效。
        self._slot_generation = [generation + 1 for generation in self._slot_generation]
        self._lru.clear()
        self._free = deque(range(self.capacity))


class GDNCheckpointManager:
    """协调 GPU / Host 检查点和 GDN 可恢复边界。"""

    def __init__(
        self,
        gpu: HybridStateIndex,
        host: HostCheckpointIndex | None,
        block_size: int,
        host_lookup: bool = True,
    ) -> None:
        self.gpu = gpu
        self.host = host
        self.block_size = block_size
        # 仅控制 Host 是否参与命中查找。
        self.host_lookup = host_lookup

    def clamp(self, seq: "Sequence", block_hashes: list[int]) -> int:
        """将 KV 命中夹紧到最深的 GDN 检查点边界。"""
        seq.gdn.kv_frontier_tokens = len(block_hashes) * self.block_size if block_hashes else -1
        match = match_checkpoint_prefix(
            block_hashes,
            self.gpu,
            self.host if self.host_lookup else None,
        )
        seq.gdn.tier = match.tier
        return match.num_blocks

    def bind(self, seq: "Sequence", content_hash: int, num_blocks: int) -> bool:
        """兑现命中并 pin 对应检查点。

        GPU 命中可直接继续；Host 命中需等待 H2D，因此返回 False。
        """
        frontier = seq.gdn.kv_frontier_tokens
        kv_hit_blocks = frontier // self.block_size if frontier > 0 else 0
        self.gpu.record_allocation(kv_hit_blocks, num_blocks)

        if self.host is not None and self.host_lookup:
            # 只在真实分配时记账，避免 clamp 重试重复计数。
            self.host.stats.probes += 1
            if seq.gdn.tier == "host":
                self.host.stats.hits += 1

        if num_blocks == 0:
            return True

        if seq.gdn.tier == "host":
            handle = self.host.acquire(content_hash)
            if handle is None:
                raise RuntimeError(f"seq {seq.seq_id} 的 CPU 检查点在 allocate 前消失，前缀命中不可兑现")
            seq.gdn.bind_host(handle, num_blocks * self.block_size)
            return False

        slot = self.gpu.acquire(content_hash)
        if slot == -1:
            raise RuntimeError(f"seq {seq.seq_id} 的 GDN 检查点在 allocate 前消失，前缀命中不可兑现")
        seq.gdn.load_slot = slot
        return True

    def reset(self) -> None:
        """清空 GPU / Host 两层目录。"""
        self.gpu.reset()
        if self.host is not None:
            self.host.reset()

    def orphan_slots(self, live_block_hashes) -> int:
        """统计已失去对应 KV 块的 GPU 检查点。"""
        return self.gpu.orphan_slots(live_block_hashes)

    def chunk_limit(self, seq: "Sequence", num_tokens: int) -> int:
        """将 prefill 截断到下一个检查点边界。"""
        if num_tokens <= 0:
            return num_tokens

        boundary = (seq.num_cached_tokens // self.gpu.interval + 1) * self.gpu.interval
        frontier = seq.gdn.kv_frontier_tokens
        # KV frontier 也可作为内容驱动的检查点位置。
        if frontier > seq.num_cached_tokens:
            boundary = min(boundary, frontier)
        return min(num_tokens, boundary - seq.num_cached_tokens)

    def boundary(self, seq: "Sequence") -> int:
        """返回本步结束时的检查点边界，否则返回 0。"""
        if seq.eviction_dirty or seq.draft_tokens:
            return 0

        boundary = seq.num_cached_tokens + seq.num_scheduled_tokens
        if boundary == 0:
            return 0
        if boundary % self.gpu.interval and boundary != seq.gdn.kv_frontier_tokens:
            return 0
        return boundary

    def reserve(
        self,
        seq: "Sequence",
        preview_block_hash_at: "Callable[[Sequence, int], int]",
    ) -> None:
        """在检查点边界预留写回槽位，并冻结 ARC admission 使用的 hash hint.

        canonical 身份仍由 postprocess 中 ``hash_blocks`` 后的查询决定；preview 只在
        reserve 阶段为 replacement policy 提供 incoming key。
        """
        boundary = self.boundary(seq)
        if boundary == 0:
            return

        hash_hint = preview_block_hash_at(seq, boundary)
        if hash_hint == -1:
            raise RuntimeError(f"seq {seq.seq_id} 的 GDN 检查点边界 {boundary} 无法预览 canonical hash")
        slot = self.gpu.reserve(hash_hint)
        if slot == -1:
            return

        seq.gdn.save_slot = slot
        seq.gdn.save_hash_hint = hash_hint
        if boundary % self.gpu.interval:
            self.gpu.stats.kv_frontier_reserved += 1

    def settle(
        self,
        seq: "Sequence",
        block_hash_at: "Callable[[Sequence, int], int]",
    ) -> int:
        """前向完成后释放读取 pin，并提交本步检查点。

        必须在 KV 哈希注册后、num_cached_tokens 推进前调用。
        """
        if seq.gdn.load_slot != -1:
            self.gpu.release(seq.gdn.load_slot)
            seq.gdn.load_slot = -1

        boundary = self.boundary(seq)
        content_hash = block_hash_at(seq, boundary) if boundary else -1
        slot = seq.gdn.save_slot
        hash_hint = seq.gdn.save_hash_hint
        if slot != -1:
            seq.gdn.save_slot = -1
            seq.gdn.save_hash_hint = -1
            if boundary == 0:
                # 运行中发生 KV eviction 会使链式身份整体失效；沿用旧生命周期，丢弃
                # 这次 best-effort checkpoint，而不是把正常请求离场变成异常。
                self.gpu.abort(slot)
            elif content_hash != hash_hint:
                self.gpu.abort(slot)
                raise RuntimeError(
                    f"seq {seq.seq_id} 的 GDN 检查点边界 {boundary} hash preview {hash_hint} "
                    f"与 canonical hash {content_hash} 不一致"
                )
            else:
                self.gpu.publish(slot, content_hash)
        return content_hash

    def drop(self, seq: "Sequence") -> None:
        """请求离场时释放其持有的检查点资源。"""
        if seq.gdn.load_slot != -1:
            self.gpu.release(seq.gdn.load_slot)
            seq.gdn.load_slot = -1
        if seq.gdn.save_slot != -1:
            self.gpu.abort(seq.gdn.save_slot)
            seq.gdn.save_slot = -1
        seq.gdn.save_hash_hint = -1
        # 重新入场后由 clamp 重新计算 KV frontier。
        seq.gdn.kv_frontier_tokens = -1
