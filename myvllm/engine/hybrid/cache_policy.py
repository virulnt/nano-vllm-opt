"""GDN checkpoint replacement policy 与 KV/GDN 共用的 ARC 决策。"""

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol


def adapt_target_t1(
    target_t1: int,
    capacity: int,
    *,
    hit_size: int,
    other_size: int,
    grow: bool,
) -> int:
    """Apply the repository's integer ARC ghost-hit adaptation rule."""
    delta = max(1, other_size // max(1, hit_size))
    if grow:
        return min(target_t1 + delta, capacity)
    return max(target_t1 - delta, 0)


def prefers_t1_victim(
    t1_size: int,
    target_t1: int,
    incoming_in_b2: bool,
) -> bool:
    """Return whether ARC's replacement rule should scan T1 before T2."""
    return t1_size > target_t1 or (incoming_in_b2 and t1_size == target_t1)


@dataclass(frozen=True)
class Admission:
    """一次 reserve 的只读 replacement 决策。

    ``target_t1`` 已按本次 ghost hit 调整，victim 按调整后的目标选出；``feasible`` 为假
    表示需要 victim 但候选全被 pin。owner 取得物理 slot 后再调用 ``apply_admission``
    一次性提交，决策期间不改变策略状态。
    """

    incoming_key: int
    target_t1: int = 0
    ghost: str | None = None
    victim_hash: int = -1
    victim_slot: int = -1
    pinned_skips: int = 0
    feasible: bool = True


class ReplacementPolicy(Protocol):
    """Published checkpoint 的 replacement 决策接口。

    ``plan_admission`` 不改变策略状态，使全 pin 的 reserve failure 没有副作用；owner 只有在
    物理 slot 确实可取得后才调用 ``apply_admission``。
    """

    name: str

    def plan_admission(
        self,
        incoming_key: int,
        evictable: Callable[[int], bool],
        need_victim: bool,
    ) -> Admission: ...

    def apply_admission(self, decision: Admission, slot: int) -> None: ...
    def commit(self, slot: int, content_hash: int) -> None: ...
    def cancel(self, slot: int) -> None: ...
    def on_hit(self, content_hash: int, slot: int) -> None: ...
    def reset(self) -> None: ...
    def stats(self) -> dict[str, int | str]: ...


class LRUPolicy:
    """按 published checkpoint 最近访问顺序选 victim。"""

    name = "lru"

    def __init__(self) -> None:
        self._lru: OrderedDict[int, None] = OrderedDict()

    def plan_admission(
        self,
        incoming_key: int,
        evictable: Callable[[int], bool],
        need_victim: bool,
    ) -> Admission:
        if not need_victim:
            return Admission(incoming_key)
        skipped = 0
        for slot in self._lru:
            if evictable(slot):
                return Admission(incoming_key, victim_slot=slot, pinned_skips=skipped)
            skipped += 1
        return Admission(incoming_key, pinned_skips=skipped, feasible=False)

    def apply_admission(self, decision: Admission, slot: int) -> None:
        del slot
        if decision.victim_slot != -1:
            self._lru.pop(decision.victim_slot)

    def commit(self, slot: int, content_hash: int) -> None:
        del content_hash
        self._lru[slot] = None
        self._lru.move_to_end(slot)

    def cancel(self, slot: int) -> None:
        del slot

    def on_hit(self, content_hash: int, slot: int) -> None:
        del content_hash
        self._lru.move_to_end(slot)

    def reset(self) -> None:
        self._lru.clear()

    def stats(self) -> dict[str, int | str]:
        return {
            "policy": self.name,
            "target_t1": 0,
            "t1_size": 0,
            "t2_size": 0,
            "pending_t1_size": 0,
            "pending_t2_size": 0,
            "b1_size": 0,
            "b2_size": 0,
        }


class ARCPolicy:
    """Pin-aware GDN ARC admission and replacement state machine."""

    name = "arc"

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._t1: OrderedDict[int, int] = OrderedDict()
        self._t2: OrderedDict[int, int] = OrderedDict()
        self._b1: OrderedDict[int, None] = OrderedDict()
        self._b2: OrderedDict[int, None] = OrderedDict()
        # A reservation occupies logical ARC capacity before it has a canonical identity;
        # the identity itself belongs to the owner, the policy only tracks the partition.
        self._pending_t1: set[int] = set()
        self._pending_t2: set[int] = set()
        self.target_t1 = 0

    def _partition_sizes(self) -> tuple[int, int]:
        return len(self._t1) + len(self._pending_t1), len(self._t2) + len(self._pending_t2)

    def plan_admission(
        self,
        incoming_key: int,
        evictable: Callable[[int], bool],
        need_victim: bool,
    ) -> Admission:
        """Adapt ``target_t1`` for a ghost hit first, then pick the victim under the new target."""
        ghost = None
        target = self.target_t1
        if incoming_key in self._b1:
            ghost = "b1"
            target = adapt_target_t1(target, self.capacity, hit_size=len(self._b1), other_size=len(self._b2), grow=True)
        elif incoming_key in self._b2:
            ghost = "b2"
            target = adapt_target_t1(
                target, self.capacity, hit_size=len(self._b2), other_size=len(self._b1), grow=False
            )
        if not need_victim:
            return Admission(incoming_key, target, ghost)

        n1, _ = self._partition_sizes()
        prefer_t1 = prefers_t1_victim(n1, target, ghost == "b2")
        skipped = 0
        for partition in (self._t1, self._t2) if prefer_t1 else (self._t2, self._t1):
            for content_hash, slot in partition.items():
                if evictable(slot):
                    return Admission(incoming_key, target, ghost, content_hash, slot, skipped)
                skipped += 1
        return Admission(incoming_key, target, ghost, pinned_skips=skipped, feasible=False)

    def _evict(self, content_hash: int, slot: int) -> None:
        actual = self._t1 if content_hash in self._t1 else self._t2
        if actual.get(content_hash) != slot:
            raise RuntimeError(f"ARC victim {content_hash} / slot {slot} 不在 published 分区")
        del actual[content_hash]
        ghost, other = (self._b1, self._b2) if actual is self._t1 else (self._b2, self._b1)
        other.pop(content_hash, None)
        ghost[content_hash] = None

    def _prune_ghosts(self) -> None:
        n1, n2 = self._partition_sizes()
        while self._b1 and n1 + len(self._b1) > self.capacity:
            self._b1.popitem(last=False)
        while self._b2 and n2 + len(self._b2) > self.capacity:
            self._b2.popitem(last=False)
        while self._b2 and n1 + n2 + len(self._b1) + len(self._b2) > 2 * self.capacity:
            self._b2.popitem(last=False)
        while self._b1 and n1 + n2 + len(self._b1) + len(self._b2) > 2 * self.capacity:
            self._b1.popitem(last=False)

    def apply_admission(self, decision: Admission, slot: int) -> None:
        """Commit a feasible decision once the owner holds the physical slot."""
        if not decision.feasible:
            raise RuntimeError("ARC 不可行的 admission 决策不能提交")
        if decision.victim_slot != -1:
            self._evict(decision.victim_hash, decision.victim_slot)
        self.target_t1 = decision.target_t1
        if decision.ghost is None:
            self._pending_t1.add(slot)
        else:
            ghost = self._b1 if decision.ghost == "b1" else self._b2
            del ghost[decision.incoming_key]
            self._pending_t2.add(slot)
        self._prune_ghosts()

    def commit(self, slot: int, content_hash: int) -> None:
        if slot in self._pending_t1:
            self._pending_t1.remove(slot)
            self._t1[content_hash] = slot
        elif slot in self._pending_t2:
            self._pending_t2.remove(slot)
            self._t2[content_hash] = slot
        else:
            raise RuntimeError(f"GDN 检查点槽位 {slot} 不处于 pending ARC 分区，拒绝发布")

    def cancel(self, slot: int) -> None:
        if slot in self._pending_t1:
            self._pending_t1.remove(slot)
        elif slot in self._pending_t2:
            self._pending_t2.remove(slot)
        else:
            raise RuntimeError(f"GDN 检查点槽位 {slot} 不处于 pending ARC 分区，拒绝放弃")

    def on_hit(self, content_hash: int, slot: int) -> None:
        if content_hash in self._t1:
            del self._t1[content_hash]
            self._t2[content_hash] = slot
        elif self._t2.get(content_hash) == slot:
            self._t2.move_to_end(content_hash)
        else:
            raise RuntimeError(f"GDN 检查点 {content_hash} / slot {slot} 不在 ARC published 分区")

    def reset(self) -> None:
        self._t1.clear()
        self._t2.clear()
        self._b1.clear()
        self._b2.clear()
        self._pending_t1.clear()
        self._pending_t2.clear()
        self.target_t1 = 0

    def stats(self) -> dict[str, int | str]:
        return {
            "policy": self.name,
            "target_t1": self.target_t1,
            "t1_size": len(self._t1),
            "t2_size": len(self._t2),
            "pending_t1_size": len(self._pending_t1),
            "pending_t2_size": len(self._pending_t2),
            "b1_size": len(self._b1),
            "b2_size": len(self._b2),
        }


def make_replacement_policy(policy: str, capacity: int) -> ReplacementPolicy:
    """Create a GDN replacement policy for a fixed physical-slot capacity."""
    if policy == "lru":
        return LRUPolicy()
    if policy == "arc":
        return ARCPolicy(capacity)
    raise ValueError(f"unknown GDN replacement policy: {policy!r}")
