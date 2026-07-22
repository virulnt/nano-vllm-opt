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
class Victim:
    """一次 replacement 决策的 published entry。"""

    content_hash: int
    slot: int
    pinned_skips: int = 0


class ReplacementPolicy(Protocol):
    """Published checkpoint 的 replacement 决策接口。

    ``choose_victim`` 不改变策略状态。owner 只有在物理 slot 确实可取得后才依次调用
    ``on_evict`` 和 ``admit``，使全 pin 的 reserve failure 没有 ARC 副作用。
    """

    name: str

    def choose_victim(
        self,
        incoming_key: int,
        evictable: Callable[[int], bool],
    ) -> Victim | None: ...

    def on_evict(self, content_hash: int, slot: int) -> None: ...
    def admit(self, content_hash: int, slot: int) -> str | None: ...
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

    def choose_victim(
        self,
        incoming_key: int,
        evictable: Callable[[int], bool],
    ) -> Victim | None:
        del incoming_key
        for slot in self._lru:
            if evictable(slot):
                return Victim(content_hash=-1, slot=slot)
        return None

    def on_evict(self, content_hash: int, slot: int) -> None:
        del content_hash
        self._lru.pop(slot)

    def admit(self, content_hash: int, slot: int) -> str | None:
        del content_hash, slot
        return None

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
        # A reservation occupies logical ARC capacity before it has a canonical identity.
        self._pending_t1: dict[int, int] = {}
        self._pending_t2: dict[int, int] = {}
        self.target_t1 = 0

    def _partition_sizes(self) -> tuple[int, int]:
        return len(self._t1) + len(self._pending_t1), len(self._t2) + len(self._pending_t2)

    @staticmethod
    def _find_victim(
        partition: OrderedDict[int, int],
        evictable: Callable[[int], bool],
    ) -> Victim | None:
        skipped = 0
        for content_hash, slot in partition.items():
            if evictable(slot):
                return Victim(content_hash, slot, skipped)
            skipped += 1
        return Victim(-1, -1, skipped)

    def choose_victim(
        self,
        incoming_key: int,
        evictable: Callable[[int], bool],
    ) -> Victim | None:
        """Return a legal victim without consuming ghosts or changing ``target_t1``."""
        n1, _ = self._partition_sizes()
        prefer_t1 = prefers_t1_victim(n1, self.target_t1, incoming_key in self._b2)
        first, second = (self._t1, self._t2) if prefer_t1 else (self._t2, self._t1)
        first_victim = self._find_victim(first, evictable)
        if first_victim is not None and first_victim.slot != -1:
            return first_victim
        second_victim = self._find_victim(second, evictable)
        if second_victim is not None and second_victim.slot != -1:
            return Victim(
                second_victim.content_hash,
                second_victim.slot,
                (first_victim.pinned_skips if first_victim else 0) + second_victim.pinned_skips,
            )
        return Victim(
            -1,
            -1,
            (first_victim.pinned_skips if first_victim else 0) + (second_victim.pinned_skips if second_victim else 0),
        )

    def on_evict(self, content_hash: int, slot: int) -> None:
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

    def admit(self, content_hash: int, slot: int) -> str | None:
        """Record a successful physical reservation and return its ghost-hit partition."""
        if content_hash in self._b1:
            self.target_t1 = adapt_target_t1(
                self.target_t1,
                self.capacity,
                hit_size=len(self._b1),
                other_size=len(self._b2),
                grow=True,
            )
            self._b1.pop(content_hash)
            self._pending_t2[slot] = content_hash
            ghost_hit = "b1"
        elif content_hash in self._b2:
            self.target_t1 = adapt_target_t1(
                self.target_t1,
                self.capacity,
                hit_size=len(self._b2),
                other_size=len(self._b1),
                grow=False,
            )
            self._b2.pop(content_hash)
            self._pending_t2[slot] = content_hash
            ghost_hit = "b2"
        else:
            self._pending_t1[slot] = content_hash
            ghost_hit = None
        self._prune_ghosts()
        return ghost_hit

    def commit(self, slot: int, content_hash: int) -> None:
        pending = self._pending_t1.pop(slot, None)
        destination = self._t1
        if pending is None:
            pending = self._pending_t2.pop(slot, None)
            destination = self._t2
        if pending is None:
            raise RuntimeError(f"GDN 检查点槽位 {slot} 不处于 pending ARC 分区，拒绝发布")
        destination[content_hash] = slot

    def cancel(self, slot: int) -> None:
        pending = self._pending_t1.pop(slot, None)
        if pending is None and slot not in self._pending_t2:
            raise RuntimeError(f"GDN 检查点槽位 {slot} 不处于 pending ARC 分区，拒绝放弃")
        self._pending_t2.pop(slot, None)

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
