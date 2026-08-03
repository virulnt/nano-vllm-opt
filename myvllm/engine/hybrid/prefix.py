"""GDN 前缀检查点目录。

使用 KV 链式块哈希索引 GPU / Host 检查点，并管理复用边界与生命周期。
"""

from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .cache_policy import ReplacementPolicy, make_replacement_policy

if TYPE_CHECKING:
    from myvllm.engine.sequence import Sequence


def is_hybrid_model(hf_config) -> bool:
    """模型是否包含需要跨步保留状态的 linear-attention 层。"""
    return "linear_attention" in (getattr(hf_config, "layer_types", None) or [])


# GPU 检查点的放置原因。前三类是语义点（多轮续写或已证明的共享位置），淘汰时值得降级到
# CPU 层；固定间隔点只有在发生过复用时才值得。
PLACEMENT_FORK = "fork"
PLACEMENT_PROMPT_TAIL = "prompt_tail"
PLACEMENT_DECODE = "decode"
PLACEMENT_INTERVAL = "interval"
PLACEMENT_BACKFILL = "backfill"
_SEMANTIC_PLACEMENTS = frozenset({PLACEMENT_FORK, PLACEMENT_PROMPT_TAIL, PLACEMENT_DECODE})

# 预留顺序：已证明共享的分叉点最先，其次重放 / 续写点，固定间隔点最后。
_PLACEMENT_PRIORITY = {PLACEMENT_FORK: 0, PLACEMENT_PROMPT_TAIL: 1, PLACEMENT_DECODE: 2, PLACEMENT_INTERVAL: 3}

# FLA gated delta rule 的分块大小（fla/ops/gated_delta_rule/chunk.py 的 chunk_size=64）：
# ``in_kernel`` 只能在本次调用的块起点取到状态。
GDN_CHUNK_SIZE = 64

RESERVE_OK = "ok"
RESERVE_DUPLICATE_PUBLISHED = "duplicate_published"
RESERVE_DUPLICATE_PENDING = "duplicate_pending"
RESERVE_NO_EVICTABLE = "no_evictable"


@dataclass
class _EntryMeta:
    """已发布 GPU 条目的目录属性；替换策略看不到，也不应被上层从策略里反推。"""

    placement: str
    # 发生过成功的前缀复用：GPU acquire，或本身来自一次成功的 CPU 命中回填。
    reused: bool
    # 链上各 KV 块的链式哈希，供淘汰时检查前缀是否仍可达。
    chain: tuple[int, ...]


@dataclass(frozen=True)
class GPUCheckpointVictim:
    """reserve 淘汰出的已发布条目；属性在目录身份删除之前取出。"""

    slot: int
    content_hash: int
    placement: str
    reused: bool
    chain: tuple[int, ...]

    @property
    def worth_keeping(self) -> bool:
        return self.reused or self.placement in _SEMANTIC_PLACEMENTS


@dataclass(frozen=True)
class ReserveResult:
    """一次 reserve 的结果；slot 为 -1 时 reason 说明原因。"""

    slot: int
    reason: str
    victim: GPUCheckpointVictim | None = None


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
    # reserve 时已发布或正在保存同一内容，未占用槽位。
    duplicate_reserves_skipped: int = 0
    evictions: int = 0
    reserve_failures: int = 0
    aborted: int = 0
    arc_b1_ghost_hits: int = 0
    arc_b2_ghost_hits: int = 0
    pinned_victim_skips: int = 0
    # in_kernel 导出（按去重后的实际落点计）：落点即候选位置 / 向下取整到合法点 / 本步没有合法点
    # 而截断调度步（走步末保存）/ 多个候选合并到同一落点的次数。
    export_exact: int = 0
    export_rounded: int = 0
    export_truncated_no_legal_point: int = 0
    export_merged: int = 0
    # 导出点的预留：全部钉住跳过 / 已有同一身份跳过 / 发布 / 放弃。
    export_reserve_failed: int = 0
    export_duplicate_skipped: int = 0
    export_published: int = 0
    export_aborted: int = 0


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
        self._replacement: ReplacementPolicy = make_replacement_policy(policy, capacity)
        # 物理 pending 是 owner 的生命周期事实；ARC 的逻辑 admission 由 policy 单独维护。
        self._pending_slots: dict[int, int] = {}
        # hint 反向索引，reserve 去重不再线性扫描 pending。
        self._pending_hashes: set[int] = set()
        self._pins: dict[int, int] = {}
        self._pending_placement: dict[int, str] = {}
        self._meta: list[_EntryMeta | None] = [None] * capacity

    def __len__(self) -> int:
        return len(self._hash_to_slot)

    def lookup(self, content_hash: int) -> int:
        """查询已发布槽位；未命中返回 -1。"""
        return self._hash_to_slot.get(content_hash, -1)

    def entry_reused(self, content_hash: int) -> bool:
        """已发布条目是否发生过成功复用；未命中返回 False。"""
        slot = self._hash_to_slot.get(content_hash, -1)
        return slot != -1 and self._meta[slot] is not None and self._meta[slot].reused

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
        return self._replacement.stats()

    def acquire(self, content_hash: int) -> int:
        """命中并 pin 槽位；未命中返回 -1。"""
        slot = self._hash_to_slot.get(content_hash, -1)
        if slot == -1:
            return -1
        self._pins[slot] = self._pins.get(slot, 0) + 1
        self._replacement.on_hit(content_hash, slot)
        self._meta[slot].reused = True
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
        """``admit`` 的简写：只要槽位号，放置原因记为固定间隔。"""
        return self.admit(hash_hint).slot

    def admit(self, hash_hint: int = -1, placement: str = PLACEMENT_INTERVAL) -> ReserveResult:
        """预留 pending 槽位；ARC 必须提供 reserve 前的内容哈希 hint。

        hint 已发布或已有 pending save 时不预留：池满时先淘汰再在 publish 丢弃重复副本，
        会白丢一份无关检查点。publish 的去重仍保留，覆盖无 hint 的 LRU 预留。

        淘汰了已发布条目时，结果带回 victim 及其目录属性；调用方若要降级它，必须在任何
        对该槽的新写入入队之前完成快照入队。
        """
        if self.policy == "arc" and hash_hint == -1:
            raise ValueError("ARC reserve 必须提供 canonical hash preview")

        if hash_hint != -1:
            existing = self._hash_to_slot.get(hash_hint, -1)
            if existing != -1 or hash_hint in self._pending_hashes:
                if existing != -1:
                    # 与 publish 去重一致：重算出已有内容视为一次访问。
                    self._replacement.on_hit(hash_hint, existing)
                self.stats.duplicate_reserves_skipped += 1
                reason = RESERVE_DUPLICATE_PUBLISHED if existing != -1 else RESERVE_DUPLICATE_PENDING
                return ReserveResult(-1, reason)

        decision = self._replacement.plan_admission(
            hash_hint,
            lambda candidate: candidate not in self._pins,
            need_victim=not self._free,
        )
        self.stats.pinned_victim_skips += decision.pinned_skips
        if not decision.feasible:
            self.stats.reserve_failures += 1
            return ReserveResult(-1, RESERVE_NO_EVICTABLE)

        victim = None
        if decision.victim_slot == -1:
            slot = self._free.popleft()
        else:
            slot = decision.victim_slot
            content_hash = self._slot_hash[slot]
            meta = self._meta[slot]
            if content_hash == -1 or meta is None:
                raise RuntimeError(f"GDN 检查点槽位 {slot} 缺少 published identity")
            victim = GPUCheckpointVictim(slot, content_hash, meta.placement, meta.reused, meta.chain)
            del self._hash_to_slot[content_hash]
            self._slot_hash[slot] = -1
            self._meta[slot] = None
            self.stats.evictions += 1

        self._replacement.apply_admission(decision, slot)
        if decision.ghost == "b1":
            self.stats.arc_b1_ghost_hits += 1
        elif decision.ghost == "b2":
            self.stats.arc_b2_ghost_hits += 1
        self._pending_slots[slot] = hash_hint
        self._pending_placement[slot] = placement
        if hash_hint != -1:
            self._pending_hashes.add(hash_hint)
        self._pins[slot] = self._pins.get(slot, 0) + 1
        return ReserveResult(slot, RESERVE_OK, victim)

    def publish(
        self,
        slot: int,
        content_hash: int,
        chain: tuple[int, ...] = (),
        reused: bool = False,
    ) -> None:
        """发布 pending 槽位；重复内容保留已有槽位。

        Args:
            chain: 链上 KV 块哈希，由调用方在生产者 KV 引用仍有效时冻结。
            reused: 条目本身来自一次成功复用（CPU 命中回填）。
        """
        if slot not in self._pending_slots:
            raise RuntimeError(f"GDN 检查点槽位 {slot} 不处于 pending 状态，拒绝发布")
        self._pending_hashes.discard(self._pending_slots.pop(slot))
        placement = self._pending_placement.pop(slot)
        self.release(slot)
        existing = self._hash_to_slot.get(content_hash, -1)
        if existing != -1:
            self._replacement.cancel(slot)
            self._replacement.on_hit(content_hash, existing)
            if reused:
                self._meta[existing].reused = True
            self._slot_hash[slot] = -1
            self._free.append(slot)
            self.stats.duplicates_dropped += 1
            return

        self._replacement.commit(slot, content_hash)
        self._hash_to_slot[content_hash] = slot
        self._slot_hash[slot] = content_hash
        self._meta[slot] = _EntryMeta(placement, reused, tuple(chain))
        self.stats.published += 1

    def abort(self, slot: int) -> None:
        """放弃一个 pending 槽位。"""
        if slot not in self._pending_slots:
            raise RuntimeError(f"GDN 检查点槽位 {slot} 不处于 pending 状态，拒绝放弃")
        self._pending_hashes.discard(self._pending_slots.pop(slot))
        self._pending_placement.pop(slot)
        self._replacement.cancel(slot)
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
        self._pending_slots.clear()
        self._pending_hashes.clear()
        self._pending_placement.clear()
        self._meta = [None] * self.capacity
        self._replacement.reset()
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
class ExportPoint:
    """``in_kernel`` 模式下本步前向中途的一个导出点。

    ``tokens`` 是实际落点（绝对 token 数）；``origin_tokens`` 是取整前的候选位置。取整后的
    落点未必被任何请求共享过，放置原因沿用候选的原因，但不能据此认定落点已被复用。
    """

    tokens: int
    placement: str
    origin_tokens: int
    hash_hint: int = -1
    # 预留到的 GPU 槽位；-1 表示预留失败或尚未预留，本点跳过。
    slot: int = -1


@dataclass
class GDNPrefixState:
    """单个请求的 GDN 前缀检查点状态。"""

    # 前向前读取 / 前向后写回的 GPU checkpoint。
    load_slot: int = -1
    save_slot: int = -1
    # reserve 前预览的链式哈希与绝对 token 边界；runner 只用边界定位投机验证的源槽。
    save_hash_hint: int = -1
    save_tokens: int = -1
    # 当前命中的检查点层级。
    tier: str = "none"
    # 已 pin 的 Host checkpoint。
    handle: HostCheckpointHandle | None = None
    # Host restore 完成前不可推进到该边界。
    pending_tokens: int = 0
    # KV 命中的最深边界，可作为额外检查点位置。
    kv_frontier_tokens: int = -1
    # 本步边界的 GPU 预留因全部钉住而失败；CPU 直写只在这种情况下仍有必要。
    save_no_evictable: bool = False
    # 本步的前向中途导出点（in_kernel）；由 chunk_limit 计划、reserve_step 预留、settle / drop 清空。
    # 与 save_slot 同属本步写入，所有未发布槽位的回收都经 GDNCheckpointManager。
    exports: list[ExportPoint] = field(default_factory=list)

    def export_slots(self) -> tuple[tuple[int, int], ...]:
        """worker 侧需要的 ``(落点 token 数, 槽位)``；只含预留成功的点。"""
        return tuple((point.tokens, point.slot) for point in self.exports if point.slot != -1)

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
    # 准入策略判定不写入 CPU 层的边界（见 GDNCheckpointManager.host_admits）。
    skipped_not_admitted: int = 0
    # host 命中回填 GPU：预留成功 / 预留失败跳过（原因见 GPU 目录的重复与 reserve 失败计数）/
    # 传输完成后发布 / 传输终止后放弃。
    backfill_reserved: int = 0
    backfill_skipped: int = 0
    backfill_published: int = 0
    backfill_aborted: int = 0
    # GPU 淘汰降级：入队成功 / 各类跳过。成功入队后的发布与失败沿用 published / transfer_failures。
    demoted: int = 0
    demote_skipped_not_worth: int = 0
    demote_skipped_host_has: int = 0
    demote_skipped_unreachable: int = 0
    demote_skipped_no_staging: int = 0
    demote_skipped_host_full: int = 0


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

    def contains(self, content_hash: int) -> bool:
        """已发布或正在 capture。"""
        return content_hash in self._hash_to_slot or content_hash in self._capturing

    def touch(self, content_hash: int) -> None:
        """GPU 层命中同一内容时刷新 CPU 层 LRU：它是更深一层的同一份热点。"""
        slot = self._hash_to_slot.get(content_hash, -1)
        if slot != -1:
            self._lru.move_to_end(slot)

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
        materialization: str = "step_end",
    ) -> None:
        if materialization not in ("step_end", "in_kernel"):
            raise ValueError(f"未知检查点取得方式 {materialization!r}")
        self.gpu = gpu
        self.host = host
        self.block_size = block_size
        # 仅控制 Host 是否参与命中查找。
        self.host_lookup = host_lookup
        self.materialization = materialization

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
        if self.host is not None:
            self.host.touch(content_hash)
        return True

    def reset(self) -> None:
        """清空 GPU / Host 两层目录。"""
        self.gpu.reset()
        if self.host is not None:
            self.host.reset()

    def orphan_slots(self, live_block_hashes) -> int:
        """统计已失去对应 KV 块的 GPU 检查点。"""
        return self.gpu.orphan_slots(live_block_hashes)

    def prompt_tail(self, seq: "Sequence") -> int:
        """prompt 的尾部检查点位置：最后一个可共享 KV 块的边界。

        ``can_allocate`` 不共享最后一块，同一 prompt 重放时 KV 最多命中到
        ``floor((L - 1) / block_size)`` 块；尾部检查点放在这里，重放最多重算一个块。
        按间隔取整会让长度恰为间隔倍数的 prompt 把检查点落在输入末端，重放用不上。
        """
        return (seq.num_prompt_tokens - 1) // self.block_size * self.block_size

    def chunk_limit(self, seq: "Sequence", num_tokens: int) -> int:
        """让本步 prefill 停在可存 checkpoint 的位置，一步可以跨过多个间隔边界。

        检查点只能取前向末端的 state，所以停在哪里就决定存哪一份。仿 vLLM
        ``mamba_cache_mode="align"``（commit 73a78e6f 的 ``_mamba_block_aligned_split``）：
        未收尾时末端向下取整到间隔边界，跨过的中间边界不存；跨过 prompt 尾部（见
        ``prompt_tail``）时先停在尾部，留下重放与多轮续写的复用点；KV frontier 始终是
        强制停靠点。若每步只推进到下一个边界，prefill 会被限在一个间隔一步，实际 chunk
        大小就不再由 token 预算决定。预算不足一个间隔时照常推进、本步不存。
        """
        if num_tokens <= 0:
            return num_tokens
        if self.materialization == "in_kernel":
            return self._plan_in_kernel(seq, num_tokens)

        interval = self.gpu.interval
        start = seq.num_cached_tokens
        end = start + num_tokens
        tail = self.prompt_tail(seq)
        if start < tail < end:
            # 未收尾的步末向下取整到间隔边界不会越过尾部：end < L 时取整结果不超过尾部，
            # 所以这里直接停在尾部，不会因此多出一次停靠。
            end = tail
        elif end < seq.num_tokens:
            aligned = end // interval * interval
            if aligned > start:
                end = aligned
        frontier = seq.gdn.kv_frontier_tokens
        if start < frontier < end:
            end = frontier
        return end - start

    def ends_prefill_admission(self, seq: "Sequence") -> bool:
        """本步已定的计划是否结束本步 prefill 准入（``chunk_limit`` 之后调用）。

        间隔边界与 KV frontier 的停靠 / 导出会让多条 prompt 同时处于分块中途、一起占着
        检查点槽位，所以刻意串行：这类行结束本步准入。prompt 尾部停靠不同——余下至多
        一块，下一步必然收尾——若也串行，每条超过一块的 prompt 都会独占一步准入，
        同一步本可一起排的短 prompt 被拆成逐条推进。尾部导出同理。
        """
        tail = self.prompt_tail(seq)
        end = seq.num_cached_tokens + seq.num_scheduled_tokens
        if end < seq.num_tokens and end != tail:
            return True
        return any(point.origin_tokens != tail for point in seq.gdn.exports)

    def _plan_in_kernel(self, seq: "Sequence", num_tokens: int) -> int:
        """``in_kernel``：把本步的检查点候选换成前向中途的导出点，只在没有合法点时截断。

        候选与 ``step_end`` 相同——prompt 尾部、KV frontier、未收尾步里最大的一个间隔边界——
        但不再让调度步停在那里。合法落点须同时满足 ``p % block_size == 0``（身份可预览）与
        ``(p - s) % 64 == 0``（FLA 以本次调用的起点 ``s`` 重新分块，块起点才有状态），且
        ``s < p < 步末``。每个候选向下取最近的合法点；取不到时本步截断到该候选，走步末保存，
        更深的候选留给下一步。候选按位置升序处理，截断后的候选自然不再考虑。

        非收尾步先把本步 token 数向下取整到 64 的倍数：decode 行挤占预算后步长不再
        是 64 的倍数，会让下一步起点偏离导出网格（块 16 时起点模 64 须为 16 的倍数才有合法点），
        取整保持起点对齐，候选因此几乎总能导出而不再截断。收尾步不取整；取整后不足一个分块时
        保留原步长，按原有候选逻辑处理。
        """
        seq.gdn.exports = []
        start = seq.num_cached_tokens
        if start + num_tokens < seq.num_tokens:
            rounded = num_tokens // GDN_CHUNK_SIZE * GDN_CHUNK_SIZE
            if rounded >= GDN_CHUNK_SIZE:
                num_tokens = rounded
        end = start + num_tokens
        interval = self.gpu.interval
        candidates = {self.prompt_tail(seq), seq.gdn.kv_frontier_tokens}
        if end < seq.num_tokens:
            candidates.add(end // interval * interval)
        by_tokens: dict[int, ExportPoint] = {}
        for candidate in sorted(c for c in candidates if start < c < end):
            tokens = self._legal_export_point(start, candidate)
            if tokens == -1:
                self.gpu.stats.export_truncated_no_legal_point += 1
                end = candidate
                break
            placement = self.placement(seq, candidate)
            existing = by_tokens.get(tokens)
            if existing is None:
                by_tokens[tokens] = ExportPoint(tokens, placement, candidate)
                continue
            # 多个候选落到同一点：只留一份，放置原因取优先级最高者。
            self.gpu.stats.export_merged += 1
            if _PLACEMENT_PRIORITY[placement] < _PLACEMENT_PRIORITY[existing.placement]:
                existing.placement, existing.origin_tokens = placement, candidate
        for point in by_tokens.values():
            if point.tokens == point.origin_tokens:
                self.gpu.stats.export_exact += 1
            else:
                self.gpu.stats.export_rounded += 1
        seq.gdn.exports = sorted(by_tokens.values(), key=lambda point: point.tokens)
        return end - start

    def _legal_export_point(self, start: int, candidate: int) -> int:
        """不超过 ``candidate`` 的最近合法导出点；不存在返回 -1。

        合法点以 ``lcm(block_size, 64)`` 为周期出现在 ``start`` 的某个固定余数上（也可能永不
        出现，例如块大小 256 而 ``start % 64 != 0``），所以向下至多检查 64 个块边界。
        """
        tokens = candidate // self.block_size * self.block_size
        for _ in range(GDN_CHUNK_SIZE):
            if tokens <= start:
                return -1
            if (tokens - start) % GDN_CHUNK_SIZE == 0:
                return tokens
            tokens -= self.block_size
        return -1

    def boundary(self, seq: "Sequence") -> int:
        """返回本步结束时的检查点边界，否则返回 0。

        带 draft 的验证行步末含未验证 token，边界改由 ``reserve_speculative`` 在接受后选定。
        """
        if seq.eviction_dirty or seq.draft_tokens:
            return 0

        boundary = seq.num_cached_tokens + seq.num_scheduled_tokens
        if boundary == 0:
            return 0
        if boundary % self.gpu.interval and boundary not in (seq.gdn.kv_frontier_tokens, self.prompt_tail(seq)):
            return 0
        return boundary

    def speculative_boundary(self, seq: "Sequence", accepted_tokens: int) -> int:
        """返回一次投机提交区间内最值得保存的合法边界，否则返回 0。

        验证步可能一次跨过多个 token；候选仍只来自固定间隔、KV frontier 与 prompt 尾部，
        但状态源是验证产生的中间槽，不要求候选恰好等于本步末端。
        """
        if seq.eviction_dirty or accepted_tokens <= 0:
            return 0
        start = seq.num_cached_tokens
        end = start + accepted_tokens
        candidates = set()
        interval = end // self.gpu.interval * self.gpu.interval
        if start < interval <= end:
            candidates.add(interval)
        for boundary in (seq.gdn.kv_frontier_tokens, self.prompt_tail(seq)):
            if start < boundary <= end:
                candidates.add(boundary)
        if not candidates:
            return 0
        return min(candidates, key=lambda boundary: (_PLACEMENT_PRIORITY[self.placement(seq, boundary)], -boundary))

    def placement(self, seq: "Sequence", boundary: int) -> str:
        """边界的放置原因。

        KV frontier——已有第二条请求在此命中 KV，共享已被证明；prompt 尾部（见
        ``prompt_tail``）与 decode 阶段的边界是重放与多轮续写点；其余是固定间隔点。
        """
        if boundary == seq.gdn.kv_frontier_tokens:
            return PLACEMENT_FORK
        if boundary == self.prompt_tail(seq):
            return PLACEMENT_PROMPT_TAIL
        if boundary > seq.num_prompt_tokens:
            return PLACEMENT_DECODE
        return PLACEMENT_INTERVAL

    def host_admits(self, seq: "Sequence") -> bool:
        """本步边界是否从步末 active state 直写 CPU 层；GPU 层的放置不受影响。

        只在 GPU 预留因全部钉住（``no_evictable``）失败时兜底：GPU 存下的边界等被淘汰时
        再由 selective demotion 决定是否降级，不在产生时重复写 CPU 层。重复预留说明该身份
        已在 GPU 层，同样不写。投机步的中间边界不能从最终 active state 捕获，GPU 预留失败时
        直接跳过，而不是给中间边界发布错误状态。
        """
        boundary = seq.gdn.save_tokens
        step_end = seq.num_cached_tokens + seq.num_scheduled_tokens
        return (
            seq.gdn.save_no_evictable
            and boundary == step_end
            and self.placement(seq, boundary) != PLACEMENT_INTERVAL
        )

    def reserve(
        self,
        seq: "Sequence",
        preview_block_hash_at: "Callable[[Sequence, int], int]",
    ) -> GPUCheckpointVictim | None:
        """在检查点边界预留写回槽位，并冻结 ARC admission 使用的 hash hint。

        canonical 身份仍由 postprocess 中 ``hash_blocks`` 后的查询决定；preview 只在
        reserve 阶段为 replacement policy 提供 incoming key。返回被淘汰的已发布条目，
        调用方决定是否在新写入前降级它。
        """
        seq.gdn.save_no_evictable = False
        seq.gdn.save_tokens = -1
        boundary = self.boundary(seq)
        return None if boundary == 0 else self._reserve_boundary(seq, boundary, preview_block_hash_at)

    def reserve_speculative(
        self,
        seq: "Sequence",
        accepted_tokens: int,
        preview_block_hash_at: "Callable[[Sequence, int], int]",
    ) -> GPUCheckpointVictim | None:
        """在已接受区间内预留一个检查点；调用方随后从对应验证槽保存状态。"""
        seq.gdn.save_no_evictable = False
        seq.gdn.save_tokens = -1
        boundary = self.speculative_boundary(seq, accepted_tokens)
        return None if boundary == 0 else self._reserve_boundary(seq, boundary, preview_block_hash_at)

    def _reserve_boundary(
        self,
        seq: "Sequence",
        boundary: int,
        preview_block_hash_at: "Callable[[Sequence, int], int]",
    ) -> GPUCheckpointVictim | None:
        hash_hint = self._preview_hash(seq, boundary, preview_block_hash_at)
        result = self.gpu.admit(hash_hint, self.placement(seq, boundary))
        self._bind_boundary_reservation(seq, boundary, hash_hint, result)
        return result.victim

    @staticmethod
    def _preview_hash(seq: "Sequence", tokens: int, preview_block_hash_at: "Callable[[Sequence, int], int]") -> int:
        hash_hint = preview_block_hash_at(seq, tokens)
        if hash_hint == -1:
            raise RuntimeError(f"seq {seq.seq_id} 的 GDN 检查点位置 {tokens} 无法预览 canonical hash")
        return hash_hint

    def _bind_boundary_reservation(self, seq: "Sequence", boundary: int, hash_hint: int, result: ReserveResult) -> None:
        """把边界预留结果写回请求状态；预留失败时记下是否因全部钉住。"""
        seq.gdn.save_tokens = boundary
        if result.slot == -1:
            seq.gdn.save_no_evictable = result.reason == RESERVE_NO_EVICTABLE
            return
        seq.gdn.save_slot = result.slot
        seq.gdn.save_hash_hint = hash_hint
        if boundary % self.gpu.interval and boundary == seq.gdn.kv_frontier_tokens:
            self.gpu.stats.kv_frontier_reserved += 1

    def reserve_step(
        self,
        seqs: "list[Sequence]",
        preview_block_hash_at: "Callable[[Sequence, int], int]",
    ) -> list[GPUCheckpointVictim]:
        """为本步全部检查点写入预留槽位，按预留顺序返回被淘汰的已发布条目。

        ``step_end`` 保持逐序列顺序（与此前完全相同）。``in_kernel`` 下导出点与步末点一起按
        放置优先级、同类更深者优先排序后预留，避免固定间隔点抢走分叉点的槽位。预留失败只
        跳过该点，不改变本步已定的 token 数与准入结果。
        """
        if self.materialization == "step_end":
            return [victim for seq in seqs if (victim := self.reserve(seq, preview_block_hash_at)) is not None]

        requests = []
        for seq in seqs:
            seq.gdn.save_no_evictable = False
            seq.gdn.save_tokens = -1
            boundary = self.boundary(seq)
            if boundary:
                requests.append((self.placement(seq, boundary), boundary, seq, None))
            requests.extend((point.placement, point.tokens, seq, point) for point in seq.gdn.exports)
        requests.sort(key=lambda request: (_PLACEMENT_PRIORITY[request[0]], -request[1]))

        victims = []
        for placement, tokens, seq, point in requests:
            hash_hint = self._preview_hash(seq, tokens, preview_block_hash_at)
            result = self.gpu.admit(hash_hint, placement)
            if point is None:
                self._bind_boundary_reservation(seq, tokens, hash_hint, result)
            elif result.slot == -1:
                # 内部点只写 GPU：没有步末活动槽可供 CPU 直写（那时活动槽已是步末状态）。
                if result.reason == RESERVE_NO_EVICTABLE:
                    self.gpu.stats.export_reserve_failed += 1
                else:
                    self.gpu.stats.export_duplicate_skipped += 1
            else:
                point.slot, point.hash_hint = result.slot, hash_hint
            if result.victim is not None:
                victims.append(result.victim)
        return victims

    def _settle_exports(
        self,
        seq: "Sequence",
        block_hash_at: "Callable[[Sequence, int], int]",
        chain_hashes: "Callable[[Sequence, int], tuple[int, ...]]",
    ) -> None:
        """先校验本步全部导出点，再逐点发布；任一点身份不符则整批放弃并报错。"""
        points = [point for point in seq.gdn.exports if point.slot != -1]
        seq.gdn.exports = []
        if not points:
            return
        if seq.eviction_dirty:
            # 与步末保存相同：链式身份整体失效，丢弃这批 best-effort 写入。
            for point in points:
                self._abort_export(point)
            return
        mismatched = [
            (point.tokens, point.hash_hint, content_hash)
            for point in points
            if (content_hash := block_hash_at(seq, point.tokens)) != point.hash_hint
        ]
        if mismatched:
            for point in points:
                self._abort_export(point)
            if seq.gdn.save_slot != -1:
                self.gpu.abort(seq.gdn.save_slot)
                seq.gdn.save_slot = -1
                seq.gdn.save_hash_hint = -1
            raise RuntimeError(f"seq {seq.seq_id} 的 GDN 导出点 (位置, preview, canonical) {mismatched} 不一致")
        for point in points:
            self.gpu.publish(point.slot, point.hash_hint, chain_hashes(seq, point.tokens))
            self.gpu.stats.export_published += 1

    def _abort_export(self, point: ExportPoint) -> None:
        self.gpu.abort(point.slot)
        point.slot = -1
        self.gpu.stats.export_aborted += 1

    def settle(
        self,
        seq: "Sequence",
        block_hash_at: "Callable[[Sequence, int], int]",
        chain_hashes: "Callable[[Sequence, int], tuple[int, ...]]" = lambda seq, tokens: (),
    ) -> int:
        """前向完成后释放读取 pin，并提交本步检查点（前向中途的导出点先于步末点）。

        必须在 KV 哈希注册后、num_cached_tokens 推进前调用。
        """
        if seq.gdn.load_slot != -1:
            self.gpu.release(seq.gdn.load_slot)
            seq.gdn.load_slot = -1
        self._settle_exports(seq, block_hash_at, chain_hashes)

        boundary = 0 if seq.eviction_dirty else seq.gdn.save_tokens
        if boundary == -1:
            boundary = self.boundary(seq)
        content_hash = block_hash_at(seq, boundary) if boundary else -1
        slot = seq.gdn.save_slot
        hash_hint = seq.gdn.save_hash_hint
        # ``_start_host_capture`` 随后还要判断预留边界是否就是 active state 的步末位置；
        # save_tokens 留到下一次 reserve 或 drop 再清理。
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
                self.gpu.publish(slot, content_hash, chain_hashes(seq, boundary))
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
        seq.gdn.save_tokens = -1
        for point in seq.gdn.exports:
            if point.slot != -1:
                self._abort_export(point)
        seq.gdn.exports = []
        # 重新入场后由 clamp 重新计算 KV frontier。
        seq.gdn.kv_frontier_tokens = -1
