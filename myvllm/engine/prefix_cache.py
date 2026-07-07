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
    - ``claim_for_merge(id)``  同批重复内容发布时取回 canonical block，不计 cache hit；
    - ``pop_victim(hash)``     分配时选一个块覆盖，可能牺牲其 prefix cache 内容；
    - ``reset(block_ids)``     重建整个池（``BlockManager.reset_prefix_cache``）；
    - ``stats() -> dict``      benchmark 侧读取的机制计数器，不参与决策；
    - ``__len__`` / ``__contains__``  与 ``can_allocate`` 的容量判据和测试断言绑定。

    ``len(queue)`` 必须始终等于「可被 ``_allocate_block`` 取走的物理块数」——
    ``BlockManager.can_allocate`` 的容量判据直接依赖这个语义。

    方法名刻意用 ``pop_victim`` 而不是 ``popleft``：FIFO 只是 ``legacy`` 的实现
    细节，接口层不应暗示顺序语义。

    ``pop_victim`` 的 ``content_hash`` 是**即将写进这个物理块的那份内容**的身份，
    未知时传 ``-1``（未封闭尾块、decode 期间新增的块、驱逐后哈希链已断的序列）。
    它同时是策略唯一的学习点：淘汰谁与「这次 miss 的是什么」绑定在同一次调用里，
    因此每个块各学一次，而不是整条请求只上报第一个 miss。这是按论文作者的
    allocator 接线复刻的（``prefix_caching_block.py:311-357`` →
    ``evictor.evict(content_hash=…)``）；容量预检查不再有副作用。纯 recency 策略
    忽略该参数。

    ``touch`` 与 ``remove`` 分开是必要的：命中一个 ``ref_count > 0`` 的块不经过
    队列。作者的 allocator 在这条路径上**不通知策略**（``_incr_refcount_cached_block``
    只在 ``refcount == 1`` 时调 ``evictor.remove``），复用信号靠 ``last_accessed``
    被刷新来体现；``touch`` 因此保留为钩子，但按作者语义默认不改变分区归属。
    """

    def append(self, block_id: int) -> None: ...

    def remove(self, block_id: int) -> None: ...

    def touch(self, block_id: int) -> None: ...

    def claim_for_merge(self, block_id: int) -> None: ...

    def pop_victim(self, content_hash: int = -1) -> int: ...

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

    需要**精确**分区规模的策略（例如 ARC 的 ``|T1| + |T1_active| > p`` 判据）覆盖
    ``_remove_cached`` 做真删除，并让 ``_cached_entries`` 返回真实条目数，
    compaction 于是永不触发（ARC 自己按作者的阈值重建堆）。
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

    def _pop_cached_victim(self, content_hash: int = -1) -> int:
        """返回一个仍然有效的已缓存块；没有则抛 IndexError。

        ``content_hash`` 是即将覆盖进来的那份内容的身份（未知为 ``-1``）。纯
        recency 策略忽略它；ARC 用它做 ghost 判定与 ``target_t1`` 学习。
        """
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

    def touch(self, block_id: int) -> None:
        """共享命中一个仍在用的块；只有记录复用历史的策略才需要覆盖。"""

    def _on_uncached_append(self, block_id: int) -> None:
        """块带着 ``hash == -1`` 回池：策略在分配时做的登记必须在这里作废。

        分配时策略可能已经为这个块记下了「将来回来该进哪个分区」（ARC 的 active
        归属）。但这块的内容最终没有被发布——序列在 ``hash_blocks`` 之前就结束、
        被中止，或它始终是未封闭尾块。此时登记再也不会被兑现，不清掉就会永久
        泄漏，并在这个物理块被下一份内容复用时给出错误的分区归属（I4）。
        """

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
    """Adaptive Replacement Cache 在空闲前缀块池上的适配，按论文作者的实现移植。

    参照对象是 Yang Shen 等人 *Recency/Frequency Adaptive KV Caching for LLM
    Serving*（arXiv 2606.21238v1）的公开 fork ``Y-aang/vllm-ARC``，分支 ``arc``、
    revision ``8e1267b`` 的 ``CustomizedARCEvictor`` 及其在
    ``PrefixCachingBlockAllocator`` 里的接线。原样参照与逐事件对拍见
    ``tests/helpers/prefix_arc_reference.py`` 与
    ``tests/engine/kv_cache/test_prefix_arc_reference.py``。
    **这不是 FAST'03 的直接实现**：作者的 GPU 适配在下面「与 FAST'03 的差异」三条上
    刻意偏离经典 ARC，本类跟随作者，不跟随论文伪码。

    只管理 ``ref_count == 0 且 hash != -1`` 的**空闲缓存块**；纯空块的绝对优先级由
    基类保证（I3），ARC 只在纯空块耗尽后才被问到。作者的 allocator 同样是先取
    hashless block 再问 evictor，这条一致。

    ## 状态

    - ``_t1`` / ``_t2``：空闲缓存块，按 ``(last_accessed, -num_hashed_tokens,
      block_id, hash)`` 排序。表存精确成员、堆定序，堆里的陈旧条目在弹出时按
      ``last_accessed`` 校验丢弃，条目数超过表的 ``_CLEANUP_THRESHOLD`` 倍时整体重建。
    - ``_t1_active`` / ``_t2_active``：**在用块**（``ref_count > 0``）的分区归属。
      它们不是 victim 候选，但**计入分区大小判断与 ghost 裁剪**——这是作者与
      FAST'03 的第一处差异，也是本类相对旧实现最实质的改动。
    - ``_b1`` / ``_b2``：被淘汰内容的 **hash**（ghost），不占 KV。以内容哈希为键，
      因为物理块号在被覆盖后就不再代表那份内容（I4）。
    - ``target_t1``（论文的 p）：ARC 希望分给 T1 的容量，**整数**。

    ## 生命周期：两段式的 active 归属

    ```text
    pop_victim(hash) ─→ 选出 victim，并按本次 miss 的类型登记新内容的归属
                        B1/B2 命中 → _t2_active     cold miss → _t1_active
    ...forward 写 KV、请求结束、ref_count 归零...
    append(block_id) ─→ 按登记的归属兑现成 _t1 / _t2 的正式成员
    ```

    「先登记后兑现」不能拆开：登记发生在分配时（那时才知道这次 miss 是什么类型），
    兑现发生在回池时（那时块才重新成为 victim 候选）。经由 ``remove()`` 离开队列的
    块（前缀命中复活）登记为 ``_t2_active``，这正是「命中过 → 回来进 T2」。

    ## 与 FAST'03 的三处差异（跟随作者，不跟随论文伪码）

    **1. 分区大小计入在用块。** ``_replace`` 的判据是 ``|T1| + |T1_active| > p``，
    ghost 裁剪也计 active。经典 ARC 里缓存常满、没有「在用」这个状态。

    **2. 学习率取整。** ``p`` 的增量是 ``max(1, |B_other| // max(1, |B_hit|))``，
    整数除法。FAST'03 用实数比值：``|B1| = 3``、``|B2| = 5`` 时论文给 1.667，作者给 1。

    **3. ghost 裁剪的实际界是总量 ≤ 2c，不是每条 ≤ c。** ``_prune_ghosts`` 自称守住
    ``|T1| + |T1_active| + |B1| <= c`` 与 L2 的对称式，但它只在「全新块」分支被调用；
    池子捂热后回池的块必定已被登记进某个 active 集合，那条分支再也走不到，此后
    ghost 只剩 ``pop_victim`` 里两个窄条件在裁。实测 L2 稳定在 2c
    （``test_author_ghost_bound_is_the_total_not_the_per_list_one``）。本类**原样跟随
    作者的触发时机**，不改成更紧的界——口径 B 要的是与作者逐事件等价，不是与论文等价。

    ## 尚未对齐的一处：recency 时钟

    作者的 ``last_accessed`` 由 scheduler 每步对每条运行序列刷新
    （``scheduler.py:1529`` → ``mark_blocks_as_accessed``），本项目取
    ``Sequence.cache_access_time``（请求到达时刻）。改成 per-step 刷新要动 scheduler，
    属于本轮的停止条件，因此保留差异并记录：**分区内序的口径已对齐（都按
    last-access 而非回池序），但时钟本身仍是请求粒度**。

    ## 共享命中不通知策略

    命中一个 ``ref_count > 0`` 的块在作者路径上不触及 evictor
    （``_incr_refcount_cached_block`` 只在 ``refcount == 1`` 时调 ``remove``），
    复用信号靠 ``BlockManager.allocate`` 刷新 ``block.last_accessed`` 体现——在
    last-access 定序下这个刷新是真的会改变 victim 的。因此 ``touch`` 不再改变分区
    归属；旧实现在这里额外把块记成「已复用」，与作者不等价。
    """

    _POLICY_NAME = "arc"
    # 堆条目数超过表大小这个倍数时整体重建，与作者的 CLEANUP_THRESHOLD 一致
    _CLEANUP_THRESHOLD = 50

    def __init__(self, blocks: "list[Block]", capacity: int | None = None):
        # 论文的 c。作者用 make_evictor(..., num_blocks=num_blocks)，即物理块总数。
        self._capacity = len(blocks) if capacity is None else capacity
        # block_id -> (last_accessed, num_hashed_tokens, hash)；入队时抓拍，
        # 在队期间不变，因此堆条目可用 last_accessed 相等来校验是否陈旧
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

    # ---- 分区容器 ----

    def _add_to(self, table: dict, heap: list, block_id: int,
                entry: tuple[float, int, int]) -> None:
        last_accessed, num_hashed_tokens, block_hash = entry
        table[block_id] = entry
        heapq.heappush(heap, (last_accessed, -num_hashed_tokens, block_id, block_hash))
        if len(heap) > self._CLEANUP_THRESHOLD * max(1, len(table)):
            self._rebuild(table, heap)

    @staticmethod
    def _rebuild(table: dict, heap: list) -> None:
        """丢掉全部陈旧堆条目。表是精确的，重建后堆与表一一对应。"""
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
            # 只比时间戳不够：同批请求可能共享同一个 access time，物理块覆盖后会让
            # 旧堆条目误删新内容。完整抓拍相等才是当前 live entry。
            if entry == (last_accessed, -neg_tokens, block_hash):
                del table[block_id]
                return block_id, block_hash
        raise IndexError("分区已空，无法选出 victim")

    # ---- 自适应 ----

    def _adapt(self, *, grow: bool) -> None:
        """按作者的整数学习率调整 ``target_t1``；必须在把 key 移出 ghost 之前调用。"""
        hit, other = (self._b1, self._b2) if grow else (self._b2, self._b1)
        delta = max(1, len(other) // max(1, len(hit)))
        if grow:
            self.target_t1 = min(self.target_t1 + delta, self._capacity)
        else:
            self.target_t1 = max(self.target_t1 - delta, 0)

    # ---- 基类钩子 ----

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
            # 从纯空块池直接拿到的块，第一次带内容回来：作者的「全新块」分支。
            # 它是 _prune_ghosts 唯一的触发点，见类 docstring 差异 3。
            self._add_to(self._t1, self._t1_heap, block_id, entry)
            self._prune_ghosts()

    def _pop_cached_victim(self, content_hash: int = -1) -> int:
        """作者 ``CustomizedARCEvictor.evict(content_hash)`` 的移植。

        三件事在同一次调用里完成，缺一不可：ghost 判定并更新 ``target_t1``、按更新后的
        ``target_t1`` 选 victim、把**新内容**登记进对应的 active 分区。
        """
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
                # L1 全被真实块占满：直接淘汰 T1 最旧的，且**不建 ghost**。
                # 用「统一 pop 后 trim」替代这个分支会凭空多出一条 B1 记录。
                block_id, _ = self._pop_from(self._t1, self._t1_heap)
        else:
            total = (len(self._t1) + len(self._t2) + len(self._t1_active)
                     + len(self._t2_active) + len(self._b1) + len(self._b2))
            if total == 2 * self._capacity and self._b2:
                self._b2.popitem(last=False)
            block_id = self._replace(content_hash)
        self._t1_active.add(block_id)
        return block_id

    def _replace(self, content_hash: int) -> int:
        """作者的 ``_replace``：``n1`` 计入在用块，等号分支只对 B2 命中成立。"""
        n1 = len(self._t1) + len(self._t1_active)
        if self._t1 and (n1 > self.target_t1
                         or (content_hash in self._b2 and n1 == self.target_t1)):
            block_id, block_hash = self._pop_from(self._t1, self._t1_heap)
            # 正常 allocator 下同一内容只有一个 canonical block，B1/B2 天然互斥。
            # 这里仍防御性清理另一侧，避免旧状态或集成缺陷制造一次 miss 的双向学习。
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
        """作者的 ``_prune_ghosts``：分区大小计入 active。触发时机见类 docstring 差异 3。"""
        while self._b1 and len(self._t1) + len(self._t1_active) + len(self._b1) > self._capacity:
            self._b1.popitem(last=False)
        while self._b2 and len(self._t2) + len(self._t2_active) + len(self._b2) > self._capacity:
            self._b2.popitem(last=False)

    def _remove_cached(self, block_id: int) -> None:
        """前缀命中把块捞出空闲池：作者的 ``remove()``，两个分区都登记成 T2_active。"""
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
        # 表是精确的，基类的 compaction 判据因此恒不成立；堆的重建由 _add_to 自理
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
