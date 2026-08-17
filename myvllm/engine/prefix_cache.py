"""Prefix Cache 的空闲物理块池与替换策略。

与 ``eviction.py`` 在文件层面分开是刻意的：两者都会挑「牺牲哪一页 KV」，但语义
互斥且分数不可复用。

- ``eviction.py`` 的 ``PagedEvictionRunner`` 处理 **active KV**（``ref_count > 0``）：
  有损、按 V/K importance、每序列预算；
- 本模块处理 **free prefix KV**（``ref_count == 0``）：无损（丢的只是重算机会）、
  按未来复用概率、全局共享池。

两者共享分页与 block 生命周期，但 victim 分数互不复用；混用会让「命中率下降」既
可能来自前缀淘汰、也可能来自 active KV 被删，无法归因。

本模块的策略一律 **label-free**：只看 block 元数据与访问历史，不读任何上游标注的
workload 标签。曾经实现过的 workload-aware 打分依赖「每请求带 workload tag + 离线
profile」，该前提在本 serving 链路不成立，已下线。
"""

import heapq
from collections import OrderedDict, deque
from collections.abc import Iterable
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from myvllm.engine.block_manager import Block


class FreeBlockQueue(Protocol):
    """空闲物理块池 + Prefix Cache 替换策略。

    接口层只约定语义，不约定复杂度（各实现的实际复杂度差一个数量级，见各自
    docstring）：

    - ``append(block_id)``     ``ref_count`` 归零时回收；
    - ``remove(block_id)``     前缀命中复活，块必须原子离开队列；
    - ``touch(block_id)``      前缀命中一个**仍在用**的共享块，队列外的复用信号；
    - ``pop_victim() -> int``  分配时选一个块覆盖，可能牺牲其 prefix cache 内容；
    - ``reset(block_ids)``     重建整个池（``BlockManager.reset_prefix_cache``）；
    - ``stats() -> dict``      benchmark 侧读取的机制计数器，不参与决策；
    - ``__len__`` / ``__contains__``  与 ``can_allocate`` 的容量判据和测试断言绑定。

    ``len(queue)`` 必须始终等于「可被 ``_allocate_block`` 取走的物理块数」——
    ``BlockManager.can_allocate`` 的容量判据直接依赖这个语义。

    方法名刻意用 ``pop_victim`` 而不是 ``popleft``：FIFO 只是 ``legacy`` 的实现
    细节，接口层不应暗示顺序语义。

    ``touch`` 与 ``remove`` 分开是必要的：命中一个 ``ref_count > 0`` 的块不经过
    队列，但「另一个请求又复用了它」同样是 frequency 信号。只靠 ``deallocate``
    推断冷热会漏掉全部共享命中。
    """

    def append(self, block_id: int) -> None: ...

    def remove(self, block_id: int) -> None: ...

    def touch(self, block_id: int) -> None: ...

    def pop_victim(self) -> int: ...

    def reset(self, block_ids: Iterable[int]) -> None: ...

    def stats(self) -> dict: ...

    def __len__(self) -> int: ...

    def __contains__(self, block_id: int) -> bool: ...


class LegacyFreeBlockQueue:
    """逐字复刻抽象化之前的「空闲块 FIFO 复用」，作为回归基线。

    victim 就是 ``deque.popleft()``，与 last-access 时刻无关；队列顺序来自
    「``ref_count`` 何时归零」加上 ``deallocate`` 的反序归还，不是 last-access 序。

    ``remove`` 的 O(N) 是**要求**而不是缺陷：本策略存在的意义是证明「后续策略赢
    在算法，而不是赢在重构顺手改了生命周期」，因此必须逐字复刻现状，不做优化。
    """

    def __init__(self, blocks: "list[Block]"):
        self._block_ids: deque[int] = deque(block.block_id for block in blocks)

    def append(self, block_id: int) -> None:
        self._block_ids.append(block_id)

    def remove(self, block_id: int) -> None:
        self._block_ids.remove(block_id)

    def touch(self, block_id: int) -> None:
        """legacy 不记录任何复用历史，共享命中对它不可见。"""

    def pop_victim(self) -> int:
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
    """带 O(1) 摘除索引与惰性删除的空闲块池骨架。

    子类只需实现「已缓存块」的排序容器（``_push_cached`` / ``_pop_cached_victim``
    / ``_clear_cached``）；纯空块的优先级、索引表与惰性删除在这里统一处理。

    **优先级铁律**：``hash == -1`` 的空闲块（从没进过 prefix cache，或已被 reset）
    永远优先被 ``pop_victim`` 取走——覆盖它没有任何 cache miss 代价。只有纯空块
    耗尽后才开始真正的 prefix 淘汰。这条规则在 ``legacy`` 下不成立（FIFO 不区分
    空块与缓存块），是非 legacy 策略相对 legacy 的第一个行为差异。

    惰性删除：``remove`` 只从索引表摘除，排序容器里的旧条目留到 ``pop_victim``
    时按 generation 校验丢弃。空闲块的 ``hash`` 与 ``last_accessed`` 在它待在
    队列期间不会变（``hash_blocks`` 只写在用块；命中路径刷新时间戳的同一次调用
    里就会把块 ``remove`` 走），因此入队时抓拍的排序键始终有效。

    陈旧条目只在浮到堆顶时才被丢弃，而「入队 → 前缀命中复活」这个循环每转一圈就
    留下一个沉在堆里的死条目，长跑会线性累积。因此 ``_cached_live`` 记录仍然有效
    的已缓存条目数，死条目占比过半时整体重建（``_compact_cached``）。

    需要**精确**排序容器规模的策略（例如 ARC 的 ``|T1| >= p`` 判据）覆盖
    ``_remove_cached`` 做真删除，并让 ``_cached_entries`` 返回真实条目数，
    compaction 于是永不触发。
    """

    # 死条目占比超过一半、且绝对数量超过这个下限时才重建，避免小队列频繁 O(N) 重建。
    _COMPACT_FLOOR = 64
    _POLICY_NAME = "indexed"

    def __init__(self, blocks: "list[Block]"):
        self._blocks = blocks
        # block_id -> 当前有效 generation。键集即「可被 pop_victim 取走的块」，
        # 因此 len(self) 直接等于 can_allocate 的容量判据所需语义（I1）。
        self._free_gen: dict[int, int] = {}
        self._next_gen = 0
        self._uncached: deque[tuple[int, int]] = deque()
        self._cached_live = 0
        # 廉价计数器，全部在决策路径之外累加；不在热路径调 perf_counter。
        self.empty_block_allocations = 0
        self.prefix_evictions = 0
        self.revivals = 0
        # 淘汰时刻的在用块数。ARC 的 capacity 取物理块总数，其前提是淘汰发生时
        # 「几乎所有块都在缓存里」；active KV 一深，p 的量纲就与实际可分配份额
        # 脱节。这两个计数器让该前提可被 benchmark 证伪，而不是默认成立。
        self.used_blocks_at_eviction_sum = 0
        self.used_blocks_at_eviction_max = 0
        self.reset(block.block_id for block in blocks)

    def _push_cached(self, block: "Block", gen: int) -> None:
        raise NotImplementedError

    def _pop_cached_victim(self) -> int:
        """返回一个仍然有效的已缓存块；没有则抛 IndexError。"""
        raise NotImplementedError

    def _remove_cached(self, block_id: int) -> None:
        """已缓存块被摘除时的真删除钩子；默认惰性删除，什么都不做。"""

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
            self._uncached.append((block_id, gen))
        else:
            self._cached_live += 1
            self._push_cached(block, gen)

    def touch(self, block_id: int) -> None:
        """共享命中一个仍在用的块；只有记录复用历史的策略才需要覆盖。"""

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

    def pop_victim(self) -> int:
        while self._uncached:
            block_id, gen = self._uncached.popleft()
            if self._is_live(block_id, gen):
                del self._free_gen[block_id]
                self.empty_block_allocations += 1
                self._on_empty_block_taken(block_id)
                return block_id
        # 在用块数 = 总块数 - 当前空闲块数，此刻 free_gen 尚未摘除本次 victim
        used = len(self._blocks) - len(self._free_gen)
        block_id = self._pop_cached_victim()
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
    """严格 last-access LRU，论文 baseline 与默认策略。

    与 ``legacy`` 的差别不只是排序键：``legacy`` 的队列顺序来自「``ref_count``
    何时归零」加 ``deallocate`` 的反序归还，在「请求生成很久才结束」时会给出与
    last-access 序不同的 victim，两者不能宣称等价。

    同一时间戳时按 ``-num_hashed_tokens`` tie-break：更靠后的 prefix block 先删，
    与前缀依赖关系一致（删了前面的，后面的也白留）；再以 ``block_id`` 保证确定性。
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

    def _pop_cached_victim(self) -> int:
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
    """Adaptive Replacement Cache（Megiddo & Modha, FAST '03）在空闲前缀块池上的适配。

    只管理 ``ref_count == 0 且 hash != -1`` 的**空闲缓存块**；纯空块的绝对优先级
    由基类保证（I3），ARC 只在纯空块耗尽后才被问到。

    - ``T1``：进过池子但尚未证明重复复用的块，按进入顺序（LRU 端在前）；
    - ``T2``：已经发生过前缀复用的块；
    - ``B1`` / ``B2``：从 T1 / T2 淘汰掉的内容的 **hash**（ghost），不占 KV；
    - ``target_t1``（论文的 p）：ARC 希望分给 T1 的容量。

    ``B1`` 命中说明「刚看过就被淘汰」的内容还会回来，recency 分区太小，``target_t1``
    上调；``B2`` 命中说明重复热点保护不够，下调。两者都把块路由进 T2。

    ## 三处与经典 ARC 不同的适配，以及各自的代价

    **1. ghost hit 在 insert 时检测，不在 lookup 时。** 引擎没有「查前缀未命中」的
    回调点，块是在 ``ref_count`` 归零回到池子时才带着 hash 出现在策略面前。因此
    反馈滞后一整个「miss → 重算 → 请求结束」周期。这与 vLLM PR #40270
    （``sjmshsh/vllm`` head ``6fc9ccc``，open/未合并，本仓库 2026-09-04 核对）的
    GPU 适配一致；``p`` 的更新公式也取该 PR 与 vLLM 已合入的 CPU offload 实现
    （``vllm/v1/kv_offload/cpu/policies/arc.py``）的 ``max(1, |B_other|/|B_hit|)``。
    **不宣称逐字复现**，且该 PR 未合入上游，不构成版本化 API。ghost 的裁剪界刻意
    **不**跟随那两处实现，理由见 ``_trim_ghosts``。

    **2. capacity 取物理块总数。** 经典 ARC 假设缓存常满（``|T1| + |T2| = c``）。这里
    淘汰只在纯空块耗尽时发生，此刻 ``|T1| + |T2| = c - |在用块|``。**active KV 很深
    时 ``target_t1`` 的量纲会与实际可分配份额脱节**，``|T1| >= p`` 长期为假而退化成
    「总是淘汰 T2」。基类的 ``used_blocks_at_eviction_*`` 就是为了让这个前提可被
    benchmark 证伪，不允许默认成立。

    **3. 不用惰性删除。** 替换判据 ``|T1| >= p`` 要求 ``|T1|`` 精确，堆里的死条目会直接
    污染决策，因此用 ``OrderedDict`` 做 O(1) 精确摘除（``_remove_cached``），
    compaction 永不触发。LRU 那档仍是 heap + lazy deletion。

    ## 复用信号的两个来源

    块离开池子的方式只有两种，只有一种算复用：``remove()`` 是前缀命中复活（算），
    ``pop_victim()`` 是被覆盖（不算，且必须清除历史，见 I4）。此外命中一个
    ``ref_count > 0`` 的共享块根本不经过池子，靠 ``touch()`` 显式补上——漏掉它等于
    把全部共享命中当成没发生过。
    """

    _POLICY_NAME = "arc"

    def __init__(self, blocks: "list[Block]", capacity: int | None = None):
        # 论文的 c。target_t1 以它为上界，ghost 的界见 _trim_ghosts。
        self._capacity = len(blocks) if capacity is None else capacity
        self._t1: OrderedDict[int, None] = OrderedDict()
        self._t2: OrderedDict[int, None] = OrderedDict()
        # ghost 以内容 hash 为键：淘汰后物理块会被覆盖，block_id 不再代表那份内容
        self._b1: OrderedDict[int, None] = OrderedDict()
        self._b2: OrderedDict[int, None] = OrderedDict()
        # 已证明复用过的块；清除点只有 pop_victim（I4）与 reset（I7）
        self._reused: set[int] = set()
        self.target_t1 = 0.0
        self.b1_ghost_hits = 0
        self.b2_ghost_hits = 0
        super().__init__(blocks)

    def _adapt(self, *, grow: bool) -> None:
        """按经典 ARC 的 delta 调整 target_t1；必须在把 key 移出 ghost 之前调用。"""
        hit, other = (self._b1, self._b2) if grow else (self._b2, self._b1)
        delta = max(1.0, len(other) / max(1, len(hit)))
        if grow:
            self.target_t1 = min(self.target_t1 + delta, float(self._capacity))
        else:
            self.target_t1 = max(self.target_t1 - delta, 0.0)

    def _push_cached(self, block: "Block", gen: int) -> None:
        block_id, h = block.block_id, block.hash
        if h in self._b1:
            self._adapt(grow=True)
            self.b1_ghost_hits += 1
            destination = self._t2
        elif h in self._b2:
            self._adapt(grow=False)
            self.b2_ghost_hits += 1
            destination = self._t2
        else:
            destination = self._t2 if block_id in self._reused else self._t1
        # 同一份内容可能被两个并发请求各写进一个物理块，于是同一 hash 会先后进
        # B1 和 B2；两边都摘干净，避免残留条目日后再触发一次 ghost hit
        self._b1.pop(h, None)
        self._b2.pop(h, None)
        destination[block_id] = None
        self._trim_ghosts()

    def _trim_ghosts(self) -> None:
        """按 FAST'03 的两条界裁剪 ghost：``|T1| + |B1| <= c`` 且 ``|L1| + |L2| <= 2c``。

        **不是**「B1、B2 各自裁到 c」。后者是 vLLM 那两处实现的写法，但它让 B1 在
        ``|T1|`` 很小时仍能留住 c 条陈旧 hash；这些过期 ghost 会持续触发 B1 命中，
        把 ``target_t1`` 单向推高并把不该长留的内容塞进 T2。实测（Qwen3 无关的纯
        CPU 重放，`tests/benchmarks/prefix_sim.py`）：改用本界后 session 4x 的重复
        prefill 从 30,832 降到 21,424 token，且 B2 命中数从恒为 0 变为非零——
        自适应这才是双向的。
        """
        capacity = self._capacity
        while self._b1 and len(self._t1) + len(self._b1) > capacity:
            self._b1.popitem(last=False)
        while self._b2 and len(self._t1) + len(self._b1) + len(self._t2) + len(self._b2) > 2 * capacity:
            self._b2.popitem(last=False)

    def _pop_cached_victim(self) -> int:
        if self._t1 and len(self._t1) >= int(self.target_t1):
            block_id, ghost = self._t1.popitem(last=False)[0], self._b1
        elif self._t2:
            block_id, ghost = self._t2.popitem(last=False)[0], self._b2
        elif self._t1:
            # T2 已空但 target_t1 > |T1|：仍要给出 victim，否则分配路径会假死
            block_id, ghost = self._t1.popitem(last=False)[0], self._b1
        else:
            raise IndexError("空闲块池已空，无法选出 victim")
        # 物理块即将被新内容覆盖，旧的复用历史一律不继承（I4）
        self._reused.discard(block_id)
        h = self._blocks[block_id].hash
        if h != -1:
            ghost[h] = None
            ghost.move_to_end(h)
            self._trim_ghosts()
        return block_id

    def _remove_cached(self, block_id: int) -> None:
        if self._t1.pop(block_id, None) is None:
            self._t2.pop(block_id, None)

    def touch(self, block_id: int) -> None:
        self._reused.add(block_id)

    def _on_revive(self, block_id: int) -> None:
        # 从空闲池被前缀命中捞走 = 这份内容被重复使用了
        self._reused.add(block_id)

    def _clear_cached(self) -> None:
        self._t1.clear()
        self._t2.clear()
        self._b1.clear()
        self._b2.clear()
        self._reused.clear()
        self.target_t1 = 0.0

    def _cached_entries(self) -> int:
        # 精确值：没有死条目，因此基类的 compaction 判据恒不成立
        return len(self._t1) + len(self._t2)

    def _compact_cached(self) -> None:
        """精确摘除下不存在死条目，compaction 无事可做。"""

    def stats(self) -> dict:
        return {
            **super().stats(),
            "target_t1": self.target_t1,
            "capacity": self._capacity,
            "t1_size": len(self._t1),
            "t2_size": len(self._t2),
            "b1_size": len(self._b1),
            "b2_size": len(self._b2),
            "b1_ghost_hits": self.b1_ghost_hits,
            "b2_ghost_hits": self.b2_ghost_hits,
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
