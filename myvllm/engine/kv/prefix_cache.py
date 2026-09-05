"""Prefix Cache 的空闲物理块池与替换策略。"""

import heapq
from collections import OrderedDict, deque
from collections.abc import Iterable
from typing import TYPE_CHECKING, Protocol

from myvllm.engine.hybrid.cache_policy import adapt_target_t1, prefers_t1_victim

if TYPE_CHECKING:
    from myvllm.engine.kv.block_manager import Block


class FreeBlockQueue(Protocol):
    """空闲 KV block 的替换策略接口。

    物理所有权事件（``append`` / ``remove`` / ``claim`` / ``pop_victim``）与内容访问事件
    （``remove`` 与 ``touch`` 的命中、``on_register`` 的身份补齐）分开：``claim`` 只取回
    所有权，不计访问。
    """

    def append(self, block_id: int) -> None: ...
    def remove(self, block_id: int) -> None: ...
    def claim(self, block_id: int) -> None: ...

    def touch(self, block_id: int) -> None:
        """在用 block 被其他请求命中。"""
        ...

    def on_register(self, block_id: int, content_hash: int) -> None:
        """在用 block 发布内容身份。"""
        ...

    def pop_victim(self, content_hash: int = -1) -> int:
        """返回可覆盖 block；空池时抛 IndexError。"""
        ...

    def reset(self, block_ids: Iterable[int]) -> None: ...
    def stats(self) -> dict: ...
    def __len__(self) -> int: ...
    def __contains__(self, block_id: int) -> bool: ...


class LegacyFreeBlockQueue:
    """FIFO baseline。"""

    def __init__(self, blocks: "list[Block]"):
        self._block_ids: deque[int] = deque(block.block_id for block in blocks)

    def append(self, block_id: int) -> None:
        self._block_ids.append(block_id)

    def remove(self, block_id: int) -> None:
        self._block_ids.remove(block_id)

    def claim(self, block_id: int) -> None:
        self._block_ids.remove(block_id)

    def touch(self, block_id: int) -> None:
        pass

    def on_register(self, block_id: int, content_hash: int) -> None:
        pass

    def pop_victim(self, content_hash: int = -1) -> int:
        return self._block_ids.popleft()

    def reset(self, block_ids: Iterable[int]) -> None:
        self._block_ids = deque(block_ids)

    def stats(self) -> dict:
        return {
            "policy": "legacy",
            "free_blocks": len(self._block_ids),
        }

    def __len__(self) -> int:
        return len(self._block_ids)

    def __contains__(self, block_id: int) -> bool:
        return block_id in self._block_ids


class _IndexedFreeBlockQueue:
    """带索引和 lazy deletion 的空闲块池骨架。"""

    _POLICY_NAME = "indexed"

    def __init__(self, blocks: "list[Block]"):
        self._blocks = blocks
        self._free_gen: dict[int, int] = {}
        self._next_gen = 0
        self._uncached: deque[tuple[int, int]] = deque()
        self._cached_live = 0

        self.empty_block_allocations = 0
        self.prefix_evictions = 0
        self.revivals = 0
        self.used_blocks_at_eviction_sum = 0
        self.used_blocks_at_eviction_max = 0

        self.reset(block.block_id for block in blocks)

    def _push_cached(self, block: "Block", gen: int) -> None:
        raise NotImplementedError

    def _pop_cached_victim(self, content_hash: int = -1) -> int:
        raise NotImplementedError

    def _remove_cached(self, block_id: int) -> None:
        """缓存命中时摘除 cached block。"""
        raise NotImplementedError

    def _claim_cached(self, block_id: int) -> None:
        """取回 cached block 的所有权，不算 cache hit。"""
        self._remove_cached(block_id)

    def _clear_cached(self) -> None:
        raise NotImplementedError

    def _prepare_admission(self, content_hash: int) -> None:
        """取 block 前的策略调整；须先于任何 replacement。"""

    def _admit(self, block_id: int, content_hash: int) -> None:
        """记录新取出 block 待写内容的归属。"""

    def _on_uncached_append(self, block_id: int) -> None:
        pass

    def _is_live(self, block_id: int, gen: int) -> bool:
        return self._free_gen.get(block_id) == gen

    def append(self, block_id: int) -> None:
        assert block_id not in self._free_gen, f"block {block_id} 重复回收进空闲队列"

        gen = self._next_gen
        self._next_gen += 1
        self._free_gen[block_id] = gen

        block = self._blocks[block_id]
        if block.hash == -1:
            self._on_uncached_append(block_id)
            self._uncached.append((block_id, gen))
        else:
            self._cached_live += 1
            self._push_cached(block, gen)

    def remove(self, block_id: int) -> None:
        if self._free_gen.pop(block_id, None) is None:
            raise ValueError(f"block {block_id} 不在空闲队列中")

        if self._blocks[block_id].hash != -1:
            self._cached_live -= 1
            self._remove_cached(block_id)

        self.revivals += 1

    def claim(self, block_id: int) -> None:
        """取回空闲 block 的所有权，不增加 revival 统计。"""
        if self._free_gen.pop(block_id, None) is None:
            raise ValueError(f"block {block_id} 不在空闲队列中")

        if self._blocks[block_id].hash != -1:
            self._cached_live -= 1
            self._claim_cached(block_id)

    def touch(self, block_id: int) -> None:
        pass

    def on_register(self, block_id: int, content_hash: int) -> None:
        pass

    def _take_uncached(self) -> int:
        while self._uncached:
            block_id, gen = self._uncached.popleft()
            if self._is_live(block_id, gen):
                del self._free_gen[block_id]
                return block_id
        return -1

    def pop_victim(self, content_hash: int = -1) -> int:
        if not self._free_gen:
            raise IndexError("空闲块池已空，无法选出 victim")

        # 有纯空块只说明不必淘汰；新内容的 admission 仍然要做。
        self._prepare_admission(content_hash)
        block_id = self._take_uncached()
        if block_id != -1:
            self.empty_block_allocations += 1
        else:
            used = len(self._blocks) - len(self._free_gen)
            block_id = self._pop_cached_victim(content_hash)
            del self._free_gen[block_id]
            self._cached_live -= 1

            self.prefix_evictions += 1
            self.used_blocks_at_eviction_sum += used
            self.used_blocks_at_eviction_max = max(
                self.used_blocks_at_eviction_max,
                used,
            )
        self._admit(block_id, content_hash)
        return block_id

    def reset(self, block_ids: Iterable[int]) -> None:
        self._free_gen.clear()
        self._uncached.clear()
        self._cached_live = 0
        self._clear_cached()

        for block_id in block_ids:
            self.append(block_id)

    def stats(self) -> dict:
        evictions = self.prefix_evictions
        return {
            "policy": self._POLICY_NAME,
            "free_blocks": len(self._free_gen),
            "uncached_free": len(self._free_gen) - self._cached_live,
            "cached_free": self._cached_live,
            "empty_block_allocations": self.empty_block_allocations,
            "prefix_evictions": evictions,
            "revivals": self.revivals,
            "used_blocks_at_eviction_mean": (self.used_blocks_at_eviction_sum / evictions if evictions else 0.0),
            "used_blocks_at_eviction_max": self.used_blocks_at_eviction_max,
        }

    def __len__(self) -> int:
        return len(self._free_gen)

    def __contains__(self, block_id: int) -> bool:
        return block_id in self._free_gen


class LruFreeBlockQueue(_IndexedFreeBlockQueue):
    """按 last_accessed 淘汰的 LRU baseline。"""

    _POLICY_NAME = "lru"
    _COMPACT_FLOOR = 64

    def __init__(self, blocks: "list[Block]"):
        self._heap: list[tuple[float, int, int, int]] = []
        super().__init__(blocks)

    def _push_cached(self, block: "Block", gen: int) -> None:
        heapq.heappush(
            self._heap,
            (
                block.last_accessed,
                -block.num_hashed_tokens,
                block.block_id,
                gen,
            ),
        )

    def _pop_cached_victim(self, content_hash: int = -1) -> int:
        while self._heap:
            _, _, block_id, gen = heapq.heappop(self._heap)
            if self._is_live(block_id, gen):
                return block_id
        raise IndexError("空闲块池已空，无法选出 victim")

    def _remove_cached(self, block_id: int) -> None:
        # lazy deletion：摘除只让 heap entry 失效，陈旧过半时整体压缩。
        if len(self._heap) > self._COMPACT_FLOOR and len(self._heap) > 2 * self._cached_live:
            self._heap = [entry for entry in self._heap if self._is_live(entry[2], entry[3])]
            heapq.heapify(self._heap)

    def _clear_cached(self) -> None:
        self._heap.clear()


class ArcFreeBlockQueue(_IndexedFreeBlockQueue):
    """空闲 Prefix Cache 的 ARC replacement policy。

    T1/B1 表示 recent，T2/B2 表示 frequent。
    active 集记录在用 block 的待兑现分区；以未知 hash 分配的 block 暂记 T1 active，
    发布身份时再补做 ghost 判断。
    """

    _POLICY_NAME = "arc"
    _CLEANUP_THRESHOLD = 50

    def __init__(
        self,
        blocks: "list[Block]",
        capacity: int | None = None,
    ):
        self._capacity = len(blocks) if capacity is None else capacity

        self._t1: dict[int, tuple[float, int, int]] = {}
        self._t2: dict[int, tuple[float, int, int]] = {}
        self._t1_heap: list[tuple[float, int, int, int]] = []
        self._t2_heap: list[tuple[float, int, int, int]] = []

        self._b1: OrderedDict[int, None] = OrderedDict()
        self._b2: OrderedDict[int, None] = OrderedDict()
        self._t1_active: set[int] = set()
        self._t2_active: set[int] = set()
        self._unidentified: set[int] = set()

        self.target_t1 = 0
        self.b1_ghost_hits = 0
        self.b2_ghost_hits = 0
        super().__init__(blocks)

    def _add_to(
        self,
        table: dict,
        heap: list,
        block_id: int,
        entry: tuple[float, int, int],
    ) -> None:
        last_accessed, num_hashed_tokens, block_hash = entry
        table[block_id] = entry
        heapq.heappush(
            heap,
            (
                last_accessed,
                -num_hashed_tokens,
                block_id,
                block_hash,
            ),
        )

        if len(heap) > self._CLEANUP_THRESHOLD * max(1, len(table)):
            self._rebuild(table, heap)

    @staticmethod
    def _rebuild(table: dict, heap: list) -> None:
        """重建 heap，清除 stale entries。"""
        heap[:] = [
            (
                last_accessed,
                -num_hashed_tokens,
                block_id,
                block_hash,
            )
            for block_id, (
                last_accessed,
                num_hashed_tokens,
                block_hash,
            ) in table.items()
        ]
        heapq.heapify(heap)

    @staticmethod
    def _pop_from(
        table: dict,
        heap: list,
    ) -> tuple[int, int]:
        """弹出分区内最旧 block。"""
        while heap:
            (
                last_accessed,
                neg_tokens,
                block_id,
                block_hash,
            ) = heapq.heappop(heap)

            entry = table.get(block_id)
            if entry == (
                last_accessed,
                -neg_tokens,
                block_hash,
            ):
                del table[block_id]
                return block_id, block_hash

        raise IndexError("分区已空，无法选出 victim")

    def _adapt(self, *, grow: bool) -> None:
        """根据 ghost hit 调整 T1 目标大小。"""
        hit, other = (self._b1, self._b2) if grow else (self._b2, self._b1)
        self.target_t1 = adapt_target_t1(
            self.target_t1,
            self._capacity,
            hit_size=len(hit),
            other_size=len(other),
            grow=grow,
        )

    def _push_cached(self, block: "Block", gen: int) -> None:
        """block 回池时兑现 active 分区归属。"""
        block_id = block.block_id
        entry = (
            block.last_accessed,
            block.num_hashed_tokens,
            block.hash,
        )

        if block_id in self._t1_active:
            self._t1_active.discard(block_id)
            self._add_to(
                self._t1,
                self._t1_heap,
                block_id,
                entry,
            )
        elif block_id in self._t2_active:
            self._t2_active.discard(block_id)
            self._add_to(
                self._t2,
                self._t2_heap,
                block_id,
                entry,
            )
        else:
            self._add_to(
                self._t1,
                self._t1_heap,
                block_id,
                entry,
            )
            self._prune_ghosts()

    def _ghost_of(self, content_hash: int) -> OrderedDict[int, None] | None:
        if content_hash == -1:
            return None
        if content_hash in self._b1:
            return self._b1
        if content_hash in self._b2:
            return self._b2
        return None

    def _prepare_admission(self, content_hash: int) -> None:
        """ghost hit 先调整 target，再由后续 replacement 使用新目标。"""
        ghost = self._ghost_of(content_hash)
        if ghost is not None:
            self._adapt(grow=ghost is self._b1)

    def _pop_cached_victim(
        self,
        content_hash: int = -1,
    ) -> int:
        """按 ARC replacement 选择 victim；admission 由 ``_admit`` 负责。"""
        if self._ghost_of(content_hash) is not None:
            return self._replace(content_hash)

        l1 = len(self._t1) + len(self._t1_active) + len(self._b1)

        if l1 >= self._capacity:
            if len(self._t1) + len(self._t1_active) < self._capacity:
                self._b1.popitem(last=False)
                return self._replace(content_hash)
            block_id, _ = self._pop_from(
                self._t1,
                self._t1_heap,
            )
            return block_id

        total = (
            len(self._t1)
            + len(self._t2)
            + len(self._t1_active)
            + len(self._t2_active)
            + len(self._b1)
            + len(self._b2)
        )
        if total == 2 * self._capacity and self._b2:
            self._b2.popitem(last=False)

        return self._replace(content_hash)

    def _admit(self, block_id: int, content_hash: int) -> None:
        """记录待写内容的 active 分区；target 已在 ``_prepare_admission`` 调整。"""
        ghost = self._ghost_of(content_hash)
        if ghost is self._b1:
            del self._b1[content_hash]
            self.b1_ghost_hits += 1
            self._t2_active.add(block_id)
        elif ghost is self._b2:
            del self._b2[content_hash]
            self.b2_ghost_hits += 1
            self._t2_active.add(block_id)
        else:
            self._t1_active.add(block_id)
            if content_hash == -1:
                self._unidentified.add(block_id)
        self._prune_ghosts()

    def on_register(self, block_id: int, content_hash: int) -> None:
        """未知 hash 分配的 block 发布身份时补做 admission。"""
        if block_id not in self._unidentified:
            return
        self._unidentified.remove(block_id)
        self._t1_active.remove(block_id)
        self._prepare_admission(content_hash)
        self._admit(block_id, content_hash)

    def claim(self, block_id: int) -> None:
        super().claim(block_id)
        if self._blocks[block_id].hash == -1:
            # 回池时已丢失 active 归属，重新计入逻辑容量并等待发布身份。
            self._t1_active.add(block_id)
            self._unidentified.add(block_id)

    def touch(self, block_id: int) -> None:
        """在用 block 被再次命中，与空闲命中一样晋升 T2。"""
        if block_id in self._t1_active:
            self._t1_active.remove(block_id)
            self._t2_active.add(block_id)

    def _replace(self, content_hash: int) -> int:
        """按 ARC target 选择 T1/T2 victim。"""
        n1 = len(self._t1) + len(self._t1_active)

        if self._t1 and prefers_t1_victim(n1, self.target_t1, content_hash in self._b2):
            block_id, block_hash = self._pop_from(
                self._t1,
                self._t1_heap,
            )
            self._b2.pop(block_hash, None)
            self._b1[block_hash] = None
            return block_id

        if self._t2:
            block_id, block_hash = self._pop_from(
                self._t2,
                self._t2_heap,
            )
            self._b1.pop(block_hash, None)
            self._b2[block_hash] = None
            return block_id

        if self._t1:
            block_id, block_hash = self._pop_from(
                self._t1,
                self._t1_heap,
            )
            self._b2.pop(block_hash, None)
            self._b1[block_hash] = None
            return block_id

        raise IndexError("空闲块池已空，无法选出 victim")

    def _prune_ghosts(self) -> None:
        """限制 T1+B1 / T2+B2 不超过 capacity。"""
        while self._b1 and len(self._t1) + len(self._t1_active) + len(self._b1) > self._capacity:
            self._b1.popitem(last=False)

        while self._b2 and len(self._t2) + len(self._t2_active) + len(self._b2) > self._capacity:
            self._b2.popitem(last=False)

    def _remove_cached(self, block_id: int) -> None:
        """Prefix hit 后进入 T2 active。"""
        if self._t1.pop(block_id, None) is not None or self._t2.pop(block_id, None) is not None:
            self._t2_active.add(block_id)

    def _claim_cached(self, block_id: int) -> None:
        """duplicate merge / swap rollback 保留原分区，不计访问。"""
        if self._t1.pop(block_id, None) is not None:
            self._t1_active.add(block_id)
            return

        if self._t2.pop(block_id, None) is not None:
            self._t2_active.add(block_id)
            return

        raise ValueError(f"block {block_id} 不在 ARC 空闲分区中")

    def _on_uncached_append(self, block_id: int) -> None:
        self._t1_active.discard(block_id)
        self._t2_active.discard(block_id)
        self._unidentified.discard(block_id)

    def _clear_cached(self) -> None:
        self._t1.clear()
        self._t2.clear()
        self._t1_heap.clear()
        self._t2_heap.clear()
        self._b1.clear()
        self._b2.clear()
        self._t1_active.clear()
        self._t2_active.clear()
        self._unidentified.clear()
        self.target_t1 = 0

    def stats(self) -> dict:
        return {
            **super().stats(),
            "target_t1": self.target_t1,
            "capacity": self._capacity,
            "t1_size": len(self._t1),
            "t2_size": len(self._t2),
            "t1_active": len(self._t1_active),
            "t2_active": len(self._t2_active),
            "unidentified_active": len(self._unidentified),
            "b1_size": len(self._b1),
            "b2_size": len(self._b2),
            "b1_ghost_hits": self.b1_ghost_hits,
            "b2_ghost_hits": self.b2_ghost_hits,
            "ghost_overlap": len(self._b1.keys() & self._b2.keys()),
        }


def make_free_block_queue(
    policy: str,
    blocks: "list[Block]",
) -> FreeBlockQueue:
    """按策略名创建 Prefix Cache replacement policy。"""
    if policy == "legacy":
        return LegacyFreeBlockQueue(blocks)
    if policy == "lru":
        return LruFreeBlockQueue(blocks)
    if policy == "arc":
        return ArcFreeBlockQueue(blocks)
    raise ValueError(f"未知的 prefix_cache_eviction_policy: {policy!r}")
