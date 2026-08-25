"""Prefix Cache 的空闲物理块池与替换策略。"""

import heapq
from collections import OrderedDict, deque
from collections.abc import Iterable
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from myvllm.engine.kv.block_manager import Block


class FreeBlockQueue(Protocol):
    """管理空闲物理块及其 Prefix Cache 替换策略。

    ``pop_victim`` 把 victim 选择和本次 miss 的 ``content_hash`` 绑定；未知内容传
    ``-1``。``remove`` 复活空闲块并让策略记录这次缓存命中。
    """

    def append(self, block_id: int) -> None: ...

    def remove(self, block_id: int) -> None: ...

    def claim_for_merge(self, block_id: int) -> None: ...

    def pop_victim(self, content_hash: int = -1) -> int:
        """取出可覆盖的物理块；空池时抛出 ``IndexError``。"""
        ...

    def reset(self, block_ids: Iterable[int]) -> None: ...

    def stats(self) -> dict: ...

    def __len__(self) -> int: ...

    def __contains__(self, block_id: int) -> bool: ...


class LegacyFreeBlockQueue:
    """抽象化前的 FIFO 基线。
    """

    def __init__(self, blocks: "list[Block]"):
        self._block_ids: deque[int] = deque(block.block_id for block in blocks)

    def append(self, block_id: int) -> None:
        self._block_ids.append(block_id)

    def remove(self, block_id: int) -> None:
        self._block_ids.remove(block_id)

    def claim_for_merge(self, block_id: int) -> None:
        self._block_ids.remove(block_id)

    def pop_victim(self, content_hash: int = -1) -> int:
        return self._block_ids.popleft()

    def reset(self, block_ids: Iterable[int]) -> None:
        self._block_ids = deque(block_ids)

    def stats(self) -> dict:
        return {"policy": "legacy", "free_blocks": len(self._block_ids)}

    def __len__(self) -> int:
        return len(self._block_ids)

    def __contains__(self, block_id: int) -> bool:
        return block_id in self._block_ids


class _IndexedFreeBlockQueue:
    """带索引和惰性删除的空闲块池骨架。

    纯空块始终优先于已缓存块，避免无代价分配触发 prefix eviction。``remove`` 仅
    删除索引；堆条目在弹出时按 generation 过滤，并在死条目过多时重建。
    """

    # 死条目占比超过一半、且绝对数量超过这个下限时才重建，避免小队列频繁 O(N) 重建。
    _COMPACT_FLOOR = 64
    _POLICY_NAME = "indexed"

    def __init__(self, blocks: "list[Block]"):
        self._blocks = blocks
        # 键集即当前可分配块，故 ``len`` 可直接作为容量判据。
        self._free_gen: dict[int, int] = {}
        self._next_gen = 0
        self._uncached: deque[tuple[int, int]] = deque()
        self._cached_live = 0
        # 仅记录机制计数器；热路径不调用 ``perf_counter``。
        self.empty_block_allocations = 0
        self.prefix_evictions = 0
        self.revivals = 0
        # 用于检验 ARC 容量假设是否被 active KV 深度破坏。
        self.used_blocks_at_eviction_sum = 0
        self.used_blocks_at_eviction_max = 0
        self.reset(block.block_id for block in blocks)

    def _push_cached(self, block: "Block", gen: int) -> None:
        raise NotImplementedError

    def _pop_cached_victim(self, content_hash: int = -1) -> int:
        """返回有效缓存块；ARC 用 ``content_hash`` 做 ghost 学习。"""
        raise NotImplementedError

    def _remove_cached(self, block_id: int) -> None:
        """缓存命中摘除块的钩子；默认惰性删除。"""

    def _claim_cached_for_merge(self, block_id: int) -> None:
        """发布期合并副本时摘除 canonical block，不把它误记为 prefix hit。"""
        self._remove_cached(block_id)

    def _clear_cached(self) -> None:
        raise NotImplementedError

    def _cached_entries(self) -> int:
        """排序容器里的条目总数（含尚未丢弃的死条目）。"""
        raise NotImplementedError

    def _compact_cached(self) -> None:
        """重建排序容器，丢掉全部死条目。"""
        raise NotImplementedError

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

    def _on_uncached_append(self, block_id: int) -> None:
        """作废未发布内容的分区登记，避免物理块复用后落入错误分区。"""

    def _on_revive(self, block_id: int) -> None:
        """块因前缀命中离开队列时的统计钩子。"""

    def _on_empty_block_taken(self, block_id: int) -> None:
        """取走一个纯空块（无 cache miss 代价）时的统计钩子。"""

    def _on_cached_block_evicted(self, block_id: int) -> None:
        """真实 prefix 淘汰（覆盖了一份还能命中的内容）时的统计钩子。"""

    def remove(self, block_id: int) -> None:
        if self._free_gen.pop(block_id, None) is None:
            # 与 deque.remove 的失败类型保持一致，调用方（前缀命中复活）不必分情况处理
            raise ValueError(f"block {block_id} 不在空闲队列中")
        if self._blocks[block_id].hash != -1:
            self._cached_live -= 1
            self._remove_cached(block_id)
            self._compact_if_needed()
        self.revivals += 1
        self._on_revive(block_id)

    def claim_for_merge(self, block_id: int) -> None:
        """取回空闲 canonical block，保留原分区归属且不增加 revival 计数。"""
        if self._free_gen.pop(block_id, None) is None:
            raise ValueError(f"block {block_id} 不在空闲队列中")
        if self._blocks[block_id].hash != -1:
            self._cached_live -= 1
            self._claim_cached_for_merge(block_id)
            self._compact_if_needed()

    def pop_victim(self, content_hash: int = -1) -> int:
        while self._uncached:
            block_id, gen = self._uncached.popleft()
            if self._is_live(block_id, gen):
                del self._free_gen[block_id]
                self.empty_block_allocations += 1
                self._on_empty_block_taken(block_id)
                return block_id
        # 在用块数 = 总块数 - 当前空闲块数，此刻 free_gen 尚未摘除本次 victim
        used = len(self._blocks) - len(self._free_gen)
        block_id = self._pop_cached_victim(content_hash)
        del self._free_gen[block_id]
        self._cached_live -= 1
        self.prefix_evictions += 1
        self.used_blocks_at_eviction_sum += used
        self.used_blocks_at_eviction_max = max(self.used_blocks_at_eviction_max, used)
        self._on_cached_block_evicted(block_id)
        return block_id

    def _compact_if_needed(self) -> None:
        entries = self._cached_entries()
        if entries > self._COMPACT_FLOOR and entries > 2 * self._cached_live:
            self._compact_cached()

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
    """按最后访问时间淘汰的 LRU baseline。

    同一时间戳时优先淘汰更深的 prefix block，再按 ``block_id`` 保证确定性。
    """

    _POLICY_NAME = "lru"

    def __init__(self, blocks: "list[Block]"):
        self._heap: list[tuple[float, int, int, int]] = []
        super().__init__(blocks)

    def _push_cached(self, block: "Block", gen: int) -> None:
        heapq.heappush(
            self._heap,
            (block.last_accessed, -block.num_hashed_tokens, block.block_id, gen),
        )

    def _pop_cached_victim(self, content_hash: int = -1) -> int:
        while self._heap:
            _, _, block_id, gen = heapq.heappop(self._heap)
            if self._is_live(block_id, gen):
                return block_id
        raise IndexError("空闲块池已空，无法选出 victim")

    def _clear_cached(self) -> None:
        self._heap.clear()

    def _cached_entries(self) -> int:
        return len(self._heap)

    def _compact_cached(self) -> None:
        self._heap = [entry for entry in self._heap if self._is_live(entry[2], entry[3])]
        heapq.heapify(self._heap)


class ArcFreeBlockQueue(_IndexedFreeBlockQueue):
    """空闲前缀块的 ARC 实现。

    ArcFreeBlockQueue 通过 block_id 读取 Block 的 host 元数据来决定淘汰顺序；不拥有也不直接管理 KV tensor。

    L1 = T1(lru) + B1   recent / low-frequency
    L2 = T2(lfu) + B2   frequent / high-frequency

    ``_t1`` / ``_t2`` 管理空闲缓存块，``_t1_active`` / ``_t2_active`` 记录在用块
    的待兑现归属，``_b1`` / ``_b2`` 按内容哈希保存 ghost。分配时登记 active 分区，
    回池时才兑现；前缀命中复活的块进入 T2。
    """

    _POLICY_NAME = "arc"
    # 避免持续命中留下的陈旧堆条目无限累积。
    _CLEANUP_THRESHOLD = 50

    def __init__(self, blocks: "list[Block]", capacity: int | None = None):

        self._capacity = len(blocks) if capacity is None else capacity
        self._t1: dict[int, tuple[float, int, int]] = {}
        self._t2: dict[int, tuple[float, int, int]] = {}
        self._t1_heap: list[tuple[float, int, int, int]] = []
        self._t2_heap: list[tuple[float, int, int, int]] = []
        self._b1: OrderedDict[int, None] = OrderedDict()
        self._b2: OrderedDict[int, None] = OrderedDict()
        self._t1_active: set[int] = set()
        self._t2_active: set[int] = set()
        self.target_t1 = 0
        self.b1_ghost_hits = 0
        self.b2_ghost_hits = 0
        super().__init__(blocks)

    def _add_to(self, table: dict, heap: list, block_id: int, entry: tuple[float, int, int]) -> None:
        last_accessed, num_hashed_tokens, block_hash = entry
        table[block_id] = entry
        heapq.heappush(heap, (last_accessed, -num_hashed_tokens, block_id, block_hash))
        if len(heap) > self._CLEANUP_THRESHOLD * max(1, len(table)):
            self._rebuild(table, heap)

    @staticmethod
    def _rebuild(table: dict, heap: list) -> None:
        """丢掉全部陈旧堆条目。"""
        heap[:] = [
            (last_accessed, -num_hashed_tokens, block_id, block_hash)
            for block_id, (last_accessed, num_hashed_tokens, block_hash) in table.items()
        ]
        heapq.heapify(heap)

    @staticmethod
    def _pop_from(table: dict, heap: list) -> tuple[int, int]:
        """弹出分区里 last-access 最旧的块，返回 ``(block_id, hash)``。"""
        while heap:
            last_accessed, neg_tokens, block_id, block_hash = heapq.heappop(heap)
            entry = table.get(block_id)
            # 同批时间戳相同；还须比对内容哈希，防止旧条目删除覆盖后的新内容。
            if entry == (last_accessed, -neg_tokens, block_hash):
                del table[block_id]
                return block_id, block_hash
        raise IndexError("分区已空，无法选出 victim")

    def _adapt(self, *, grow: bool) -> None:
        """按作者的整数学习率调整 ``target_t1``；必须在把 key 移出 ghost 之前调用。"""
        hit, other = (self._b1, self._b2) if grow else (self._b2, self._b1)
        delta = max(1, len(other) // max(1, len(hit)))
        if grow:
            self.target_t1 = min(self.target_t1 + delta, self._capacity)
        else:
            self.target_t1 = max(self.target_t1 - delta, 0)

    def _push_cached(self, block: "Block", gen: int) -> None:
        """块回到空闲池：按分配时登记的 active 归属兑现成 T1 / T2 成员。"""
        block_id = block.block_id
        entry = (block.last_accessed, block.num_hashed_tokens, block.hash)
        if block_id in self._t1_active:
            self._t1_active.discard(block_id)
            self._add_to(self._t1, self._t1_heap, block_id, entry)
        elif block_id in self._t2_active:
            self._t2_active.discard(block_id)
            self._add_to(self._t2, self._t2_heap, block_id, entry)
        else:
            # 仅全新内容回池时按上游时机裁剪 ghost。
            self._add_to(self._t1, self._t1_heap, block_id, entry)
            self._prune_ghosts()

    def _pop_cached_victim(self, content_hash: int = -1) -> int:
        """选择 victim，并登记待写内容的 active 分区。"""
        if content_hash != -1 and content_hash in self._b1:
            self._adapt(grow=True)
            self.b1_ghost_hits += 1
            block_id = self._replace(content_hash)
            del self._b1[content_hash]
            self._t2_active.add(block_id)
            return block_id
        if content_hash != -1 and content_hash in self._b2:
            self._adapt(grow=False)
            self.b2_ghost_hits += 1
            block_id = self._replace(content_hash)
            del self._b2[content_hash]
            self._t2_active.add(block_id)
            return block_id

        l1 = len(self._t1) + len(self._t1_active) + len(self._b1)
        if l1 >= self._capacity:
            if len(self._t1) + len(self._t1_active) < self._capacity:
                self._b1.popitem(last=False)
                block_id = self._replace(content_hash)
            else:
                # 直接淘汰，不能建 ghost，否则会凭空增加 B1 记录。
                block_id, _ = self._pop_from(self._t1, self._t1_heap)
        else:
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
            block_id = self._replace(content_hash)
        self._t1_active.add(block_id)
        return block_id

    def _replace(self, content_hash: int) -> int:
        """选择替换分区；``n1`` 计入在用块，等号分支只对 B2 命中成立。"""
        n1 = len(self._t1) + len(self._t1_active)
        if self._t1 and (n1 > self.target_t1 or (content_hash in self._b2 and n1 == self.target_t1)):
            block_id, block_hash = self._pop_from(self._t1, self._t1_heap)
            # 防御性维持 B1/B2 互斥，避免一次 miss 双向学习。
            self._b2.pop(block_hash, None)
            self._b1[block_hash] = None
            return block_id
        if self._t2:
            block_id, block_hash = self._pop_from(self._t2, self._t2_heap)
            self._b1.pop(block_hash, None)
            self._b2[block_hash] = None
            return block_id
        if self._t1:
            # 边界：target_t1 顶到 c 且 T2 里只剩在用块
            block_id, block_hash = self._pop_from(self._t1, self._t1_heap)
            self._b2.pop(block_hash, None)
            self._b1[block_hash] = None
            return block_id
        raise IndexError("空闲块池已空，无法选出 victim")

    def _prune_ghosts(self) -> None:
        """分区大小计入 active。触发时机见类 docstring 差异 3。"""
        while self._b1 and len(self._t1) + len(self._t1_active) + len(self._b1) > self._capacity:
            self._b1.popitem(last=False)
        while self._b2 and len(self._t2) + len(self._t2_active) + len(self._b2) > self._capacity:
            self._b2.popitem(last=False)

    def _remove_cached(self, block_id: int) -> None:
        """前缀命中把块捞出空闲池。"""
        if self._t1.pop(block_id, None) is not None or self._t2.pop(block_id, None) is not None:
            self._t2_active.add(block_id)

    def _claim_cached_for_merge(self, block_id: int) -> None:
        """同批副本合并不是 cache hit，canonical 回池时仍落回原分区。"""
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

    def _clear_cached(self) -> None:
        self._t1.clear()
        self._t2.clear()
        self._t1_heap.clear()
        self._t2_heap.clear()
        self._b1.clear()
        self._b2.clear()
        self._t1_active.clear()
        self._t2_active.clear()
        self.target_t1 = 0

    def _cached_entries(self) -> int:
        return len(self._t1) + len(self._t2)

    def _compact_cached(self) -> None:
        """精确成员表下基类 compaction 无事可做，堆重建走 ``_rebuild``。"""

    def stats(self) -> dict:
        return {
            **super().stats(),
            "target_t1": self.target_t1,
            "capacity": self._capacity,
            "t1_size": len(self._t1),
            "t2_size": len(self._t2),
            "t1_active": len(self._t1_active),
            "t2_active": len(self._t2_active),
            "b1_size": len(self._b1),
            "b2_size": len(self._b2),
            "b1_ghost_hits": self.b1_ghost_hits,
            "b2_ghost_hits": self.b2_ghost_hits,
            "ghost_overlap": len(self._b1.keys() & self._b2.keys()),
        }


def make_free_block_queue(policy: str, blocks: "list[Block]") -> FreeBlockQueue:
    """按策略名构造空闲块池。策略名非法一律报错，不做静默回退（I5）。

    Args:
        policy: ``legacy`` | ``lru`` | ``arc``；取值与
            ``Config.prefix_cache_eviction_policy`` 一致。
        blocks: ``BlockManager`` 的物理块列表，策略直接读其元数据打分。

    Raises:
        ValueError: 策略名未知。
    """
    if policy == "legacy":
        return LegacyFreeBlockQueue(blocks)
    if policy == "lru":
        return LruFreeBlockQueue(blocks)
    if policy == "arc":
        return ArcFreeBlockQueue(blocks)
    raise ValueError(f"未知的 prefix_cache_eviction_policy: {policy!r}")
