"""GDN 前缀检查点目录：链式内容哈希映射到固定容量的设备或 host 槽位。

本模块只管理检查点身份、复用边界和生命周期；张量存储由
``hybrid_state.HybridStateCheckpointPool`` 负责。检查点间隔必须对齐 KV block，
使其能复用 ``BlockManager`` 的链式块哈希，无需额外内容寻址。
"""

from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from myvllm.engine.sequence import Sequence


def is_hybrid_model(hf_config) -> bool:
    """模型是否含 linear-attention 层，即是否存在需要跨步保留的 GDN state。"""
    return "linear_attention" in (getattr(hf_config, "layer_types", None) or [])


@dataclass
class HybridStateIndexStats:
    """GDN 前缀检查点目录的命中与周转统计。"""

    lookups: int = 0
    hits: int = 0
    # 仅统计 KV 已命中的请求，供区分检查点兑现率与总命中率。
    lookups_with_kv_prefix: int = 0
    # 真正跳过前向的块数。
    reused_blocks: int = 0
    published: int = 0
    # 内容驱动的 KV 前缀边界上额外落的检查点数。
    kv_frontier_reserved: int = 0
    # KV 命中但因检查点稀疏无法复用的块数。
    clamped_blocks: int = 0
    duplicates_dropped: int = 0
    evictions: int = 0
    reserve_failures: int = 0
    aborted: int = 0


class HybridStateIndex:
    """固定容量的 GPU GDN 检查点目录，按链式块哈希 LRU 淘汰。

    槽位在 free、pending、published 间转换；pin 与状态正交，受 pin 的槽位不能淘汰。
    pending 只有在前向完成后才由 ``publish`` 对查找可见。
    """

    def __init__(self, capacity: int, interval: int, block_size: int) -> None:
        if capacity < 1:
            raise ValueError("HybridStateIndex capacity 必须 >= 1")
        if interval < block_size or interval % block_size != 0:
            raise ValueError(f"检查点间隔 {interval} 必须是 block size {block_size} 的正整数倍")
        self.capacity = capacity
        # interval 只控制定期放置；查找还要覆盖内容驱动的边界。
        self.interval = interval
        self.block_size = block_size
        self.stats = HybridStateIndexStats()
        self._hash_to_slot: dict[int, int] = {}
        self._slot_hash: list[int] = [-1] * capacity
        self._free: deque[int] = deque(range(capacity))
        # 仅收录 published 槽位；lru算法, 最左端最旧。
        self._lru: OrderedDict[int, None] = OrderedDict()
        self._pins: dict[int, int] = {}

    def __len__(self) -> int:
        return len(self._hash_to_slot)

    def lookup(self, content_hash: int) -> int:
        """查询已发布槽位；供可重试的 admission 路径使用。"""
        return self._hash_to_slot.get(content_hash, -1)

    def longest_checkpointed_prefix(self, block_hashes: list[int]) -> int:
        """返回 KV 命中范围内最深的检查点边界。

        从右向左回扫，兼容内容驱动的非 interval 边界；不记账，避免重试重复计数。
        """
        for num_blocks in range(len(block_hashes), 0, -1):
            if self.lookup(block_hashes[num_blocks - 1]) != -1:
                return num_blocks
        return 0

    def record_allocation(self, kv_hit_blocks: int, cached_blocks: int) -> None:
        """在真实分配时记录一次 KV 命中和实际复用量。"""
        self.stats.lookups += 1
        if kv_hit_blocks > 0:
            self.stats.lookups_with_kv_prefix += 1
        if cached_blocks > 0:
            self.stats.hits += 1
        self.stats.reused_blocks += cached_blocks
        self.stats.clamped_blocks += kv_hit_blocks - cached_blocks

    def orphan_slots(self, live_block_hashes) -> int:
        """返回没有对应可用 KV 哈希的已发布槽位数下界。

        目录与 KV 独立淘汰；这些槽位不会被命中，会自然沉到 LRU 队首。该指标只用于
        评估联合淘汰，不能发现祖先块丢失造成的不可兑现状态。
        """
        return sum(1 for content_hash in self._hash_to_slot if content_hash not in live_block_hashes)

    def acquire(self, content_hash: int) -> int:
        """钉住并返回命中槽位，保证它在本步载入完成前不被淘汰；未命中返回 -1。"""
        slot = self._hash_to_slot.get(content_hash, -1)
        if slot == -1:
            return -1
        self._pins[slot] = self._pins.get(slot, 0) + 1
        self._lru.move_to_end(slot)
        return slot

    def release(self, slot: int) -> None:
        """归还一次 ``acquire`` 的 pin。"""
        remaining = self._pins.get(slot, 0) - 1
        if remaining < 0:
            raise RuntimeError(f"GDN 检查点槽位 {slot} 的 pin 计数已归零，拒绝重复 release")
        if remaining == 0:
            self._pins.pop(slot)
        else:
            self._pins[slot] = remaining

    def reserve(self) -> int:
        """预留 pending 槽位；无可淘汰槽位时返回 ``-1``。"""
        if self._free:
            slot = self._free.popleft()
        else:
            slot = self._evict_one()
            if slot == -1:
                self.stats.reserve_failures += 1
                return -1
        self._pins[slot] = self._pins.get(slot, 0) + 1
        return slot

    def _evict_one(self) -> int:
        for slot in self._lru:
            if slot not in self._pins:
                self._lru.pop(slot)
                del self._hash_to_slot[self._slot_hash[slot]]
                self._slot_hash[slot] = -1
                self.stats.evictions += 1
                return slot
        return -1

    def publish(self, slot: int, content_hash: int) -> None:
        """发布 pending 槽位并归还 pin；重复内容保留已有槽位。"""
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

    def abort(self, slot: int) -> None:
        """放弃一个 pending 槽位（本步没能形成可寻址的检查点）。"""
        self.release(slot)
        self._slot_hash[slot] = -1
        self._free.append(slot)
        self.stats.aborted += 1

    def reset(self) -> None:
        """清空目录；只允许在没有 pin 时调用，与 ``reset_prefix_cache`` 同一时机。"""
        if self._pins:
            raise RuntimeError(f"仍有 {len(self._pins)} 个 GDN 检查点槽位被钉住，不能重置目录")
        self._hash_to_slot.clear()
        self._slot_hash = [-1] * self.capacity
        self._lru.clear()
        self._free = deque(range(self.capacity))


@dataclass(frozen=True)
class HybridPrefixMatch:
    """两层检查点查找结果。

    无命中时 ``num_blocks == 0``、``tier == "none"``、``content_hash == -1`` 必须同时成立。
    """

    num_blocks: int
    tier: str
    content_hash: int


_NO_MATCH = HybridPrefixMatch(0, "none", -1)


def match_checkpoint_prefix(
    block_hashes: list[int],
    gpu_index: HybridStateIndex,
    host_index: "HostCheckpointIndex | None" = None,
) -> HybridPrefixMatch:
    """返回两层中最深的可兑现边界，同深度优先 GPU。

    ``block_hashes`` 已限定为 KV 连续命中范围。自右向左查 GPU、再查 host，同时满足
    最深边界和 D2D 优先；函数不 pin、不记账，可安全重试。
    """
    for num_blocks in range(len(block_hashes), 0, -1):
        content_hash = block_hashes[num_blocks - 1]
        if gpu_index.lookup(content_hash) != -1:
            return HybridPrefixMatch(num_blocks, "gpu", content_hash)
        if host_index is not None and host_index.lookup(content_hash) != -1:
            return HybridPrefixMatch(num_blocks, "host", content_hash)
    return _NO_MATCH


@dataclass(frozen=True)
class HostCheckpointHandle:
    """异步 host 命中的槽位身份，用 ``generation`` 和 ``epoch`` 拒绝 stale completion。"""

    slot: int
    generation: int
    epoch: int
    content_hash: int


@dataclass
class GDNPrefixState:
    """一条请求的 GDN 检查点状态。

    ``handle`` 与 ``pending_tokens`` 必须通过 ``bind_host`` / ``release_host`` 成对维护，
    防止 pin 或可复用边界残留。
    """

    # ``load_slot`` 前向前消费，``save_slot`` 前向后写回；均在 postprocess 归还。
    load_slot: int = -1
    save_slot: int = -1
    # ``can_allocate`` 幂等写入的命中层级。
    tier: str = "none"
    # 已 pin 住的 CPU 检查点身份，None 表示本请求不走 host 恢复。
    handle: HostCheckpointHandle | None = None
    # H2D 完成前不能推进到 ``num_cached_tokens``。
    pending_tokens: int = 0
    # KV 命中边界（非内容分叉点），可作为内容驱动的检查点位置。
    kv_frontier_tokens: int = -1

    def bind_host(self, handle: HostCheckpointHandle, pending_tokens: int) -> None:
        """记下一次已 pin 住的 host 命中：身份与它承诺的边界一起写入。"""
        if pending_tokens <= 0:
            raise ValueError(f"host 命中的 pending 边界必须为正，实际 {pending_tokens}")
        if self.handle is not None:
            raise RuntimeError("已持有 host 检查点 handle，重复 bind 会漏还前一个 pin")
        self.handle = handle
        self.pending_tokens = pending_tokens

    def release_host(self) -> int:
        """清除 host 恢复状态并返回边界；目录 pin 由调用方归还。"""
        pending = self.pending_tokens
        self.handle = None
        self.pending_tokens = 0
        return pending


@dataclass
class HostCheckpointIndexStats:
    """host 层的探测、准入和兑现计数，避免将命中与实际恢复混为一谈。"""

    probes: int = 0
    hits: int = 0
    admitted: int = 0
    completed: int = 0
    # 只在 completed 之后累加，不在 admission 时预记。
    restored_blocks: int = 0
    # staging 被上一趟恢复占满、准入时忙等它落地的次数：非零说明 staging 份数在限流。
    lease_waits: int = 0
    published: int = 0
    duplicates_dropped: int = 0
    evictions: int = 0
    reserve_failures: int = 0
    aborted: int = 0
    # 传输错误与正常 abort 分开统计，避免故障伪装成 cache miss。
    transfer_failures: int = 0
    # staging 不足时目录尚未变动的跳过次数。
    skipped_no_staging: int = 0


_HOST_FREE = 0
_HOST_CAPTURING = 1
_HOST_READY = 2


class HostCheckpointIndex:
    """固定容量的 host GDN 检查点目录，不持有张量。

    槽位按 ``FREE → CAPTURING → READY`` 转换，CAPTURING 不入 LRU，避免在 D2H 期间
    被复用。预留时按内容哈希去重，``acquire`` 返回带 generation/epoch 的 handle，
    防止异步恢复使用被复用或 reset 的槽位。
    """

    def __init__(self, capacity: int, interval: int, block_size: int) -> None:
        if capacity < 1:
            raise ValueError("HostCheckpointIndex capacity 必须 >= 1")
        if interval < block_size or interval % block_size != 0:
            raise ValueError(f"检查点间隔 {interval} 必须是 block size {block_size} 的正整数倍")
        self.capacity = capacity
        self.interval = interval
        self.block_size = block_size
        self.stats = HostCheckpointIndexStats()
        self._epoch = 0
        self._hash_to_slot: dict[int, int] = {}
        self._slot_hash: list[int] = [-1] * capacity
        self._slot_phase: list[int] = [_HOST_FREE] * capacity
        # 身份销毁时递增，供旧 handle 的 stale 检查使用。
        self._slot_generation: list[int] = [0] * capacity
        self._capturing: dict[int, int] = {}
        self._free: deque[int] = deque(range(capacity))
        # 仅收录 READY 槽位；最左端最旧。
        self._lru: OrderedDict[int, None] = OrderedDict()
        self._pins: dict[int, int] = {}

    def __len__(self) -> int:
        return len(self._hash_to_slot)

    @property
    def epoch(self) -> int:
        """目录代次；``reset`` 后递增以拒绝旧 capture。"""
        return self._epoch

    def lookup(self, content_hash: int) -> int:
        """查询已发布检查点的槽位；未命中返回 -1。**无副作用**，可安全重试。"""
        return self._hash_to_slot.get(content_hash, -1)

    def reserve_capture(self, content_hash: int) -> int:
        """为 D2H capture 预留槽位；重复或无容量时返回 ``-1``。"""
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
        """销毁槽位的内容身份并推进代次；任何持有旧 handle 的人自此变成 stale。"""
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
        """将已完成 D2H 的槽位发布为预留时指定的内容。"""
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
        """放弃一个 CAPTURING 槽位（快照没形成，或身份没能提交）。"""
        self._discard_capturing(slot)
        self.stats.aborted += 1

    def fail_capture(self, slot: int) -> None:
        """因设备或传输错误放弃槽位，并与正常 abort 分开记账。"""
        self._discard_capturing(slot)
        self.stats.transfer_failures += 1

    def _discard_capturing(self, slot: int) -> None:
        content_hash = self._check_capturing(slot)
        del self._capturing[content_hash]
        self._discard_identity(slot)
        self._free.append(slot)

    def acquire(self, content_hash: int) -> HostCheckpointHandle | None:
        """钉住命中槽位并返回其完整身份；未命中返回 ``None``。"""
        slot = self._hash_to_slot.get(content_hash, -1)
        if slot == -1:
            return None
        self._pins[slot] = self._pins.get(slot, 0) + 1
        self._lru.move_to_end(slot)
        return HostCheckpointHandle(slot, self._slot_generation[slot], self._epoch, content_hash)

    def release(self, handle: HostCheckpointHandle) -> None:
        """按 handle 归还一次 pin；stale handle 必须显式报错。"""
        slot = handle.slot
        if not 0 <= slot < self.capacity:
            raise IndexError(f"host 检查点槽位 {slot} 越界，容量 {self.capacity}")
        if handle.epoch != self._epoch or self._slot_generation[slot] != handle.generation:
            raise RuntimeError(
                f"host 检查点槽位 {slot} 的身份已变（epoch {handle.epoch}→{self._epoch}，"
                f"generation {handle.generation}→{self._slot_generation[slot]}），拒绝 stale release"
            )
        remaining = self._pins.get(slot, 0) - 1
        if remaining < 0:
            raise RuntimeError(f"host 检查点槽位 {slot} 的 pin 计数已归零，拒绝重复 release")
        if remaining == 0:
            self._pins.pop(slot)
        else:
            self._pins[slot] = remaining

    def reset(self) -> None:
        """清空目录并推进 epoch；有 pin 或 in-flight capture 时拒绝。"""
        if self._pins:
            raise RuntimeError(f"仍有 {len(self._pins)} 个 host 检查点槽位被钉住，不能重置目录")
        if self._capturing:
            raise RuntimeError(f"仍有 {len(self._capturing)} 份 host 检查点在传输，不能重置目录")
        self._epoch += 1
        self._hash_to_slot.clear()
        self._slot_hash = [-1] * self.capacity
        self._slot_phase = [_HOST_FREE] * self.capacity
        self._slot_generation = [generation + 1 for generation in self._slot_generation]
        self._lru.clear()
        self._free = deque(range(self.capacity))


class GDNCheckpointManager:
    """协调两层检查点目录和 GDN 可恢复边界。

    作为 ``PrefixConstraint`` 将 KV 命中夹紧到检查点边界，并为 Scheduler 提供 chunk
    停靠和发布决策。D2H/H2D、staging 与 CUDA event 由调用方管理。
    """

    def __init__(
        self,
        gpu: HybridStateIndex,
        host: HostCheckpointIndex | None,
        block_size: int,
        host_lookup: bool = True,
    ) -> None:
        self.gpu = gpu
        # ``None`` 时退化为单层 GPU 查找。
        self.host = host
        self.block_size = block_size
        # 只影响 host 可见性；目录所有权和 reset 不变。
        self.host_lookup = host_lookup

    def clamp(self, seq: "Sequence", block_hashes: list[int]) -> int:
        """将 KV 命中夹紧到最深的 GDN 检查点边界。

        除对 ``seq`` 的幂等写入外无副作用；记账在真实分配的 ``bind`` 中完成。
        """
        # KV 命中边界可作为内容驱动的检查点位置，但不等同于内容分叉点。
        seq.gdn.kv_frontier_tokens = len(block_hashes) * self.block_size if block_hashes else -1
        match = match_checkpoint_prefix(block_hashes, self.gpu, self.host if self.host_lookup else None)
        seq.gdn.tier = match.tier
        return match.num_blocks

    def bind(self, seq: "Sequence", content_hash: int, num_blocks: int) -> bool:
        """兑现命中、钉住槽位并记账。

        GPU 命中可立即跳过前向；host 命中须等待 H2D，因此返回 ``False``。
        """
        frontier = seq.gdn.kv_frontier_tokens
        kv_hit_blocks = frontier // self.block_size if frontier > 0 else 0
        self.gpu.record_allocation(kv_hit_blocks, num_blocks)
        if self.host is not None and self.host_lookup:
            # 只在真实分配时记账，避免 ``clamp`` 重试重复计数。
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
        """随 ``reset_prefix_cache`` 清空两层目录。"""
        self.gpu.reset()
        if self.host is not None:
            self.host.reset()

    def orphan_slots(self, live_block_hashes) -> int:
        """已发布但其 KV 块已不在前缀缓存里的槽位数下界；语义见 ``HybridStateIndex``。"""
        return self.gpu.orphan_slots(live_block_hashes)

    def chunk_limit(self, seq: "Sequence", num_tokens: int) -> int:
        """将 prefill 截断到下一个检查点边界。

        停靠点取固定 interval 与 KV 命中边界中更近者：前者保证冷请求播种，后者覆盖
        短于 interval 的共享前缀。
        """
        if num_tokens <= 0:
            return num_tokens
        boundary = (seq.num_cached_tokens // self.gpu.interval + 1) * self.gpu.interval
        frontier = seq.gdn.kv_frontier_tokens
        if frontier > seq.num_cached_tokens:
            # 内容驱动边界可能不对齐 interval，须单独作为停靠点。
            boundary = min(boundary, frontier)
        return min(num_tokens, boundary - seq.num_cached_tokens)

    def boundary(self, seq: "Sequence") -> int:
        """若本步末尾是检查点边界则返回该边界，否则返回 0。

        ``reserve`` 和 ``settle`` 共用此判定；含 draft 或 eviction dirty 的序列不能发布状态。
        """
        if seq.eviction_dirty or seq.draft_tokens:
            return 0
        boundary = seq.num_cached_tokens + seq.num_scheduled_tokens
        if boundary == 0:
            return 0
        if boundary % self.gpu.interval and boundary != seq.gdn.kv_frontier_tokens:
            return 0
        return boundary

    def reserve(self, seq: "Sequence") -> None:
        """本步末尾正好落在检查点边界时预留一个写回槽位；预留失败只是没缓存成。"""
        boundary = self.boundary(seq)
        if boundary == 0:
            return
        slot = self.gpu.reserve()
        if slot == -1:
            return
        seq.gdn.save_slot = slot
        if boundary % self.gpu.interval:
            # 仅统计非 interval 的内容驱动检查点。
            self.gpu.stats.kv_frontier_reserved += 1

    def settle(self, seq: "Sequence", block_hash_at: "Callable[[Sequence, int], int]") -> int:
        """前向完成后归还 pin，并发布或放弃写回槽位。

        必须在 KV 块哈希注册后、``num_cached_tokens`` 推进前调用。

        Args:
            seq: 本步已完成前向的请求。
            block_hash_at: 从 KV 侧取得边界内容哈希的回调；不可用时返回 ``-1``。

        Returns:
            已发布检查点的内容哈希；没有则为 ``-1``。
        """
        if seq.gdn.load_slot != -1:
            self.gpu.release(seq.gdn.load_slot)
            seq.gdn.load_slot = -1
        boundary = self.boundary(seq)
        content_hash = block_hash_at(seq, boundary) if boundary else -1
        slot = seq.gdn.save_slot
        if slot != -1:
            seq.gdn.save_slot = -1
            if content_hash == -1:
                self.gpu.abort(slot)
            else:
                self.gpu.publish(slot, content_hash)
        return content_hash

    def drop(self, seq: "Sequence") -> None:
        """请求在本步前向之外离场：无条件归还它占住的检查点槽位。"""
        if seq.gdn.load_slot != -1:
            self.gpu.release(seq.gdn.load_slot)
            seq.gdn.load_slot = -1
        if seq.gdn.save_slot != -1:
            self.gpu.abort(seq.gdn.save_slot)
            seq.gdn.save_slot = -1
        # 块表归还后旧边界失效，重新入场时由 ``clamp`` 重测。
        seq.gdn.kv_frontier_tokens = -1
