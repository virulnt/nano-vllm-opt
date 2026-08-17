"""论文作者 ARC / LRU / DBL 替换策略的原样参照实现，用于逐事件对拍。

血缘与许可
----------
策略类逐字取自 Yang Shen 等人 *Recency/Frequency Adaptive KV Caching for Large
Language Model Serving*（arXiv 2606.21238v1）的公开引擎 fork：

    https://github.com/Y-aang/vllm-ARC  分支 ``arc``
    revision 8e1267bcd93bea63e29ed8cbc7159e49fa372044
    ``vllm/core/evictor.py``（``LRUEvictor``、``BlockMetaData``）
    ``vllm/core/customized_evictor.py``（``CustomizedDBLEvictor``、``CustomizedARCEvictor``）

该仓库声明 Apache License 2.0，副本随代码保留：
    Copyright 2024-2026 the vllm-ARC authors. Licensed under the Apache License,
    Version 2.0; https://www.apache.org/licenses/LICENSE-2.0

**相对上游只做了三处非行为改动**：``BlockMetaData`` 改为本模块内定义（原来从
``vllm.core.evictor`` 导入）、删掉注释掉的调试 ``print``、类名加 ``Reference`` 前缀。
victim 选择、``p`` 的学习率、ghost 裁剪条件、各分支的判据一律未改——包括作者留下的
``update()`` 里的 ``assert False``（见 §12.3 F6：它靠 ``mark_blocks_as_accessed`` 只对
active 块生效才没被触发）。**修 bug 属于移植侧的事，不在这里做**，否则对拍就失去参照。

不是本模块职责
--------------
这不是 FAST'03 的手算参照。经典 ARC 与作者的 GPU 适配在 ``T1_active`` / ``T2_active``
计入分区大小、整数 ``//`` 学习率、``_replace`` 的相等分支三处都不同；两种参照不得混用，
手算 FAST'03 的小状态另在测试里单列。

``ReferenceAllocator`` 复刻的是 ``vllm/core/block/prefix_caching_block.py`` 的
``PrefixCachingBlockAllocator`` 中与 evictor 相关的接线，不是整个 allocator。
"""

from __future__ import annotations

import heapq
from collections import OrderedDict, deque
from typing import Dict, List, Optional, Tuple

__all__ = [
    "BlockMetaData",
    "ReferenceArcEvictor",
    "ReferenceDblEvictor",
    "ReferenceLruEvictor",
    "ReferenceAllocator",
    "make_reference_evictor",
    "REFERENCE_REVISION",
]

#: 参照快照的 revision，写进 manifest 用；对应 ``~/refs/REFERENCE_MANIFEST.json``。
REFERENCE_REVISION = "8e1267bcd93bea63e29ed8cbc7159e49fa372044"


class BlockMetaData:
    """描述一个被缓存块的关键数据，供 evictor 决策。

    键用物理块号而不是内容哈希：同一份内容可能存在多个物理副本，物理块号才唯一。
    """

    def __init__(self, content_hash: int, num_hashed_tokens: int,
                 last_accessed: float, prev_block_id: Optional[int] = None):
        self.content_hash = content_hash
        self.num_hashed_tokens = num_hashed_tokens
        self.last_accessed = last_accessed
        self.prev_block_id = prev_block_id


class ReferenceLruEvictor:
    """论文的 LRU 基线（原 ``vllm/core/evictor.py`` 的 ``LRUEvictor``）。

    §12.2 F1：论文实验脚本 ``wikiqa_dist_test.sh:14`` 取的是 ``LRU``，即本类；
    env 默认值 ``LRU_L``（链感知的 ``CustomizedLRUEvictor``）不在论文实验集内。

    按 ``last_accessed`` 淘汰；同刻则 ``num_hashed_tokens`` 大的先走；仍相同则任取。
    """

    CLEANUP_THRESHOLD = 50

    def __init__(self):
        self.free_table: Dict[int, BlockMetaData] = {}
        self.priority_queue: List[Tuple[float, int, int, int]] = []

    def __contains__(self, block_id: int) -> bool:
        return block_id in self.free_table

    def evict(self, content_hash: int = None) -> Tuple[int, int]:
        if len(self.free_table) == 0:
            raise ValueError("No usable cache memory left")

        # 更新时间戳时不摘除堆里的旧条目，淘汰时在这里过滤：陈旧条目要么已不在
        # free_table，要么 last_accessed 对不上。
        while self.priority_queue:
            last_accessed, _, block_id, content_hash = heapq.heappop(
                self.priority_queue)
            if (block_id in self.free_table and
                    self.free_table[block_id].last_accessed == last_accessed):
                self.free_table.pop(block_id)
                return block_id, content_hash
        raise ValueError("No usable cache memory left")

    def add(self, block_id: int, content_hash: int, num_hashed_tokens: int,
            last_accessed: float, prev_block_id: Optional[int] = None):
        self.free_table[block_id] = BlockMetaData(content_hash,
                                                  num_hashed_tokens,
                                                  last_accessed)
        heapq.heappush(
            self.priority_queue,
            (last_accessed, -num_hashed_tokens, block_id, content_hash))
        self._cleanup_if_necessary()

    def update(self, block_id: int, last_accessed: float):
        assert False
        self.free_table[block_id].last_accessed = last_accessed

    def _cleanup_if_necessary(self):
        if len(self.priority_queue) > self.CLEANUP_THRESHOLD * len(
                self.free_table):
            self._cleanup()

    def _cleanup(self):
        new_priority_queue: List[Tuple[float, int, int, int]] = []
        for block_id, block in self.free_table.items():
            new_priority_queue.append(
                (block.last_accessed, -block.num_hashed_tokens, block_id,
                 block.content_hash))
        heapq.heapify(new_priority_queue)
        self.priority_queue = new_priority_queue

    def remove(self, block_id: int):
        if block_id not in self.free_table:
            raise ValueError(
                "Attempting to remove block that's not in the evictor")
        self.free_table.pop(block_id)

    @property
    def num_blocks(self) -> int:
        return len(self.free_table)


class ReferenceDblEvictor:
    """论文用来隔离「分区」与「自适应」的固定 1:1 对照（原 ``CustomizedDBLEvictor``）。

    仅作论文参照，本仓库不新增同名生产策略（§11.8）。注意两处作者侧特有行为，
    对拍解释结果时会用到：ghost 以**物理块号**为键（ARC 用内容哈希），且 ghost 只在
    ``remove()``（缓存命中把块捞走）时追加——``_evict_from_*`` 里的追加被注释掉了，
    所以 A1out / Amout 记的是「命中离开」的块，不是「被淘汰」的块。
    """

    CLEANUP_THRESHOLD = 50

    def __init__(self, max_size: int = 134, k: int = 67):
        self.max_size = max_size
        self.k = k

        self.A1in_free_table: Dict[int, BlockMetaData] = {}
        self.Am_free_table: Dict[int, BlockMetaData] = {}

        self.A1in_priority_queue: List[Tuple[float, int, int, int]] = []
        self.Am_priority_queue: List[Tuple[float, int, int, int]] = []

        self.A1out_ghost: deque[int] = deque(maxlen=self.max_size * 100)
        self.Amout_ghost: deque[int] = deque(maxlen=self.max_size * 100)

    def __contains__(self, block_id: int) -> bool:
        return block_id in self.A1in_free_table or block_id in self.Am_free_table

    def evict(self, content_hash: int = None) -> Tuple[int, int]:
        if len(self.A1in_free_table) > self.k:
            return self._evict_from_A1in()
        elif len(self.Am_free_table) > self.max_size - self.k:
            return self._evict_from_Am()
        elif self.A1in_free_table:
            return self._evict_from_A1in()
        if self.Am_free_table:
            return self._evict_from_Am()
        raise ValueError("No usable cache memory left")

    def add(self, block_id: int, content_hash: int, num_hashed_tokens: int,
            last_accessed: float, prev_block_id: Optional[int] = None):
        assert block_id not in self.A1in_free_table and block_id not in self.Am_free_table, \
            f"Block {block_id} unexpectedly already tracked"

        meta = BlockMetaData(content_hash, num_hashed_tokens, last_accessed)

        if block_id in self.A1out_ghost:
            self.A1out_ghost.remove(block_id)
            self.Am_free_table[block_id] = meta
            heapq.heappush(
                self.Am_priority_queue,
                (last_accessed, -num_hashed_tokens, block_id, content_hash))
            self._cleanup_if_necessary(self.Am_priority_queue, self.Am_free_table)
            return

        if block_id in self.Amout_ghost:
            self.Amout_ghost.remove(block_id)
            self.Am_free_table[block_id] = meta
            heapq.heappush(
                self.Am_priority_queue,
                (last_accessed, -num_hashed_tokens, block_id, content_hash))
            self._cleanup_if_necessary(self.Am_priority_queue, self.Am_free_table)
            return

        self.A1in_free_table[block_id] = meta
        heapq.heappush(
            self.A1in_priority_queue,
            (last_accessed, -num_hashed_tokens, block_id, content_hash))
        self._cleanup_if_necessary(self.A1in_priority_queue, self.A1in_free_table)

    def update(self, block_id: int, last_accessed: float):
        if block_id in self.A1in_free_table:
            self.A1in_free_table[block_id].last_accessed = last_accessed
        elif block_id in self.Am_free_table:
            self.Am_free_table[block_id].last_accessed = last_accessed
        else:
            raise ValueError(f"Attempting to update non-tracked block {block_id}")

    def remove(self, block_id: int):
        if block_id in self.A1in_free_table:
            self.A1in_free_table.pop(block_id)
            self.A1out_ghost.append(block_id)
        elif block_id in self.Am_free_table:
            self.Am_free_table.pop(block_id)
            self.Amout_ghost.append(block_id)
        else:
            raise ValueError(f"Attempting to remove non-tracked block {block_id}")

    @property
    def num_blocks(self) -> int:
        return len(self.A1in_free_table) + len(self.Am_free_table)

    def _evict_from_A1in(self) -> Tuple[int, int]:
        while self.A1in_priority_queue:
            last_accessed, neg_tokens, block_id, content_hash = heapq.heappop(
                self.A1in_priority_queue)
            if (block_id in self.A1in_free_table and
                    self.A1in_free_table[block_id].last_accessed == last_accessed):
                self.A1in_free_table.pop(block_id)
                return block_id, content_hash
        raise ValueError("No usable block left in A1in to evict")

    def _evict_from_Am(self) -> Tuple[int, int]:
        while self.Am_priority_queue:
            last_accessed, neg_tokens, block_id, content_hash = heapq.heappop(
                self.Am_priority_queue)
            if (block_id in self.Am_free_table and
                    self.Am_free_table[block_id].last_accessed == last_accessed):
                self.Am_free_table.pop(block_id)
                return block_id, content_hash
        raise ValueError("No usable block left in Am to evict")

    def _cleanup_if_necessary(self, queue, table):
        if len(queue) > self.CLEANUP_THRESHOLD * len(table):
            self._cleanup(queue, table)

    def _cleanup(self, queue, table):
        new_queue = []
        for block_id, meta in table.items():
            new_queue.append((meta.last_accessed, -meta.num_hashed_tokens,
                              block_id, meta.content_hash))
        heapq.heapify(new_queue)
        if table is self.A1in_free_table:
            self.A1in_priority_queue = new_queue
        else:
            self.Am_priority_queue = new_queue


class ReferenceArcEvictor:
    """论文的 ARC（原 ``CustomizedARCEvictor``）。

    P2 已把下面五条全部移植进 ``myvllm.engine.prefix_cache.ArcFreeBlockQueue``，
    逐事件等价由 ``test_project_arc_matches_the_author_step_by_step`` 钉住：

    1. ``T1_active`` / ``T2_active`` 记住在用块的分区归属，且**计入分区大小判断**；
    2. ``T1`` / ``T2`` 内序是 ``(last_accessed, -num_hashed_tokens, block_id,
       content_hash)`` 的堆，不是回池插入序；
    3. ``p`` 的学习率用整数 ``//``，不是实数比值；
    4. ``_replace`` 选 T1 的条件是 ``n1 > p`` 或（本次 miss 在 B2 且 ``n1 == p``），
       其中 ``n1 = |T1| + |T1_active|``；
    5. 学习发生在 ``evict(content_hash)``，即真实分配那一刻、按块进行，容量预检查
       没有副作用。

    仍未对齐的只有 recency 时钟本身：作者的 ``last_accessed`` 由 scheduler 每步刷新，
    本项目取请求到达时刻（F5）。见
    ``test_the_recency_clock_is_the_one_remaining_documented_divergence``。

    ``evict()`` 除了返回 victim，还**顺带登记新内容的 active 归属**（B1/B2 命中进
    ``T2_active``，cold miss 进 ``T1_active``），由随后的 ``add()`` 兑现。这个「先登记
    后兑现」的两段式是接线的一部分，不能拆开移植。
    """

    CLEANUP_THRESHOLD = 50

    def __init__(self, max_size: int = 134):
        self.max_size = max_size
        self.p = 0  # ARC 的自适应系数

        self.T1_table: Dict[int, BlockMetaData] = {}
        self.T2_table: Dict[int, BlockMetaData] = {}

        # (last_accessed, -tokens, block_id, content_hash)
        self.T1_queue: List[Tuple[float, int, int, int]] = []
        self.T2_queue: List[Tuple[float, int, int, int]] = []

        self.B1: "OrderedDict[int, None]" = OrderedDict()  # 记内容哈希
        self.B2: "OrderedDict[int, None]" = OrderedDict()

        self.T1_active: set[int] = set()  # 记物理块号
        self.T2_active: set[int] = set()

    def __contains__(self, block_id: int) -> bool:
        return (block_id in self.T1_table) or (block_id in self.T2_table)

    def evict(self, content_hash: int = None) -> Tuple[int, int]:
        assert content_hash not in self.T1_table and content_hash not in self.T2_table
        evicted_block_id: int = -1
        evicted_content_hash: int = -1
        if content_hash in self.B1:
            delta = max(1, len(self.B2) // max(1, len(self.B1)))
            self.p = min(self.p + delta, self.max_size)
            evicted_block_id, evicted_content_hash = self._replace(content_hash)
            del self.B1[content_hash]
            self.T2_active.add(evicted_block_id)
            return evicted_block_id, evicted_content_hash
        elif content_hash in self.B2:
            delta = max(1, len(self.B1) // max(1, len(self.B2)))
            self.p = max(self.p - delta, 0)
            evicted_block_id, evicted_content_hash = self._replace(content_hash)
            del self.B2[content_hash]
            self.T2_active.add(evicted_block_id)
            return evicted_block_id, evicted_content_hash
        else:
            L1_size = len(self.T1_table) + len(self.T1_active) + len(self.B1)
            if L1_size == self.max_size:
                if len(self.T1_table) + len(self.T1_active) < self.max_size:
                    self.B1.popitem(last=False)
                    evicted_block_id, evicted_content_hash = self._replace(content_hash)
                else:
                    assert self.T1_table
                    evicted_block_id, evicted_content_hash = self._evict_from_T1()
            elif L1_size < self.max_size:
                total_size = (len(self.T1_table) + len(self.T2_table)
                              + len(self.T1_active) + len(self.T2_active)
                              + len(self.B1) + len(self.B2))
                if total_size >= self.max_size:
                    if total_size == 2 * self.max_size and self.B2:
                        self.B2.popitem(last=False)
                # 与经典 ARC 不同：这里必须无条件走 _replace，不做条件分支
                evicted_block_id, evicted_content_hash = self._replace(content_hash)
            else:
                # 只有缓存未满时才可能走到，作者原样保留为不可达断言
                assert False

            self.T1_active.add(evicted_block_id)
            return evicted_block_id, evicted_content_hash

    def add(self, block_id: int, content_hash: int, num_hashed_tokens: int,
            last_accessed: float, prev_block_id: Optional[int] = None):
        meta = BlockMetaData(content_hash, num_hashed_tokens, last_accessed)

        if block_id in self.T1_active:
            self.T1_active.remove(block_id)
            self._add_to_T1(block_id, meta)
        elif block_id in self.T2_active:
            self.T2_active.remove(block_id)
            self._add_to_T2(block_id, meta)
        else:
            assert (len(self.T1_table) + len(self.T1_active)
                    + len(self.T2_table) + len(self.T2_active)) < self.max_size
            assert block_id not in self.B1 and block_id not in self.B2
            self._add_to_T1(block_id, meta)
            self._prune_ghosts()

    def update(self, block_id: int, last_accessed: float):
        assert False
        if block_id in self.T1_table:
            self.T1_table[block_id].last_accessed = last_accessed
        elif block_id in self.T2_table:
            self.T2_table[block_id].last_accessed = last_accessed
        else:
            raise ValueError(f"Attempting to update non-tracked block {block_id}")

    def remove(self, block_id: int):
        if block_id in self.T1_table:
            self.T1_table.pop(block_id)
            self.T2_active.add(block_id)
        elif block_id in self.T2_table:
            self.T2_table.pop(block_id)
            self.T2_active.add(block_id)
        else:
            raise ValueError(f"Attempting to remove non-tracked block {block_id}")

    @property
    def num_blocks(self) -> int:
        return len(self.T1_table) + len(self.T2_table)

    def _replace(self, content_hash_replace_for: int):
        Len_cached_T1 = len(self.T1_table) + len(self.T1_active)
        if self.T1_table and (
            (Len_cached_T1 > self.p) or
            (content_hash_replace_for in self.B2 and Len_cached_T1 == self.p)
        ):
            block_id, content_hash = self._evict_from_T1()
            self.B1[content_hash] = None
            return block_id, content_hash
        elif self.T2_table:
            block_id, content_hash = self._evict_from_T2()
            self.B2[content_hash] = None
            return block_id, content_hash
        elif self.T1_table:
            # 边界：p 顶到 c 且 T2 里只剩 active 条目
            block_id, content_hash = self._evict_from_T1()
            self.B1[content_hash] = None
            return block_id, content_hash
        raise ValueError("No usable block to replace from T1 or T2")

    def _evict_from_T1(self) -> Tuple[int, int]:
        while self.T1_queue:
            last_accessed, neg_tokens, block_id, content_hash = heapq.heappop(self.T1_queue)
            if (block_id in self.T1_table and
                    self.T1_table[block_id].last_accessed == last_accessed):
                self.T1_table.pop(block_id)
                return block_id, content_hash
        raise ValueError("No usable block left in T1 to evict")

    def _evict_from_T2(self) -> Tuple[int, int]:
        while self.T2_queue:
            last_accessed, neg_tokens, block_id, content_hash = heapq.heappop(self.T2_queue)
            if (block_id in self.T2_table and
                    self.T2_table[block_id].last_accessed == last_accessed):
                self.T2_table.pop(block_id)
                return block_id, content_hash
        raise ValueError("No usable block left in T2 to evict")

    def _add_to_T1(self, block_id: int, meta: BlockMetaData):
        self.T1_table[block_id] = meta
        heapq.heappush(self.T1_queue, (meta.last_accessed, -meta.num_hashed_tokens,
                                       block_id, meta.content_hash))
        self._cleanup_if_necessary(self.T1_queue, self.T1_table)

    def _add_to_T2(self, block_id: int, meta: BlockMetaData):
        self.T2_table[block_id] = meta
        heapq.heappush(self.T2_queue, (meta.last_accessed, -meta.num_hashed_tokens,
                                       block_id, meta.content_hash))
        self._cleanup_if_necessary(self.T2_queue, self.T2_table)

    def _prune_ghosts(self):
        # 保证 L1(T1 + B1) 与 L2 都不超过 max_size；**分区大小计入 active**
        while len(self.T1_table) + len(self.T1_active) + len(self.B1) > self.max_size:
            self.B1.popitem(last=False)
        while len(self.T2_table) + len(self.T2_active) + len(self.B2) > self.max_size:
            self.B2.popitem(last=False)

    def _cleanup_if_necessary(self, queue, table):
        if len(queue) > self.CLEANUP_THRESHOLD * len(table):
            self._cleanup(queue, table)

    def _cleanup(self, queue, table):
        new_queue = []
        for block_id, meta in table.items():
            new_queue.append((meta.last_accessed, -meta.num_hashed_tokens,
                              block_id, meta.content_hash))
        heapq.heapify(new_queue)
        if queue is self.T1_queue:
            self.T1_queue = new_queue
        elif queue is self.T2_queue:
            self.T2_queue = new_queue
        else:
            assert False


def make_reference_evictor(name: str, num_blocks: int):
    """按论文实验脚本的 ``VLLM_CUSTOMIZED_EVICTOR_TYPE`` 取值构造参照策略。

    Args:
        name: ``lru`` | ``dbl`` | ``arc``，大小写不敏感。对应
            ``wikiqa_dist_test.sh:14`` 的 ``evictor_types=(LRU ARC DBL)``。
        num_blocks: 物理块总数，作者用它做 ``max_size``（DBL 另取 ``k = max_size // 2``，
            与 ``evictor.py:177`` 的 ``int(num_blocks * 0.5)`` 一致）。

    Raises:
        ValueError: 策略名未知；不做静默回退（I5）。
    """
    key = name.lower()
    if key == "lru":
        return ReferenceLruEvictor()
    if key == "dbl":
        return ReferenceDblEvictor(max_size=num_blocks, k=int(num_blocks * 0.5))
    if key == "arc":
        return ReferenceArcEvictor(max_size=num_blocks)
    raise ValueError(f"未知的参照策略: {name!r}")


class ReferenceAllocator:
    """复刻作者 ``PrefixCachingBlockAllocator`` 中与 evictor 相关的接线。

    只保留对拍需要的那条链（``prefix_caching_block.py:158-243, 246-300, 311-357,
    501-543``）：

    ``allocate_immutable_block``
        算出待写块的内容哈希 → 命中 ``_cached_blocks`` 就走共享分支；未命中则把这个
        哈希一路传到 ``_allocate_block_id``，纯空块优先，否则 ``evictor.evict(hash)``。
        **学习事件因此绑定在真实分配处、按块发生**，不在任何容量预检查里。

    ``promote_to_immutable_block``
        块写满后注册映射；若该哈希已被别的块占了（同批次两个请求写同一份内容），
        新块被退回纯空块池、请求改指向已缓存的块——作者不允许同哈希多副本。

    未复刻的部分：CoW、fork、跨设备换出、``computed`` 标记与 batch 内可见性、
    ``reset_prefix_cache``（作者那条路径本身就坏，见 §12.3 A1）。

    ``ReferenceAllocator`` 只喂事件、不跑模型：所有"块"都是逻辑身份，KV payload 不存在。
    """

    def __init__(self, num_blocks: int, evictor):
        self.num_blocks = num_blocks
        self.evictor = evictor
        # 内容哈希 -> 物理块号；作者的 _cached_blocks
        self.cached_blocks: Dict[int, int] = {}
        self.refcount: Dict[int, int] = {block_id: 0 for block_id in range(num_blocks)}
        # 纯空块池（hashless allocator）。I3 的来源：作者也是先取它再问 evictor。
        self.hashless: deque[int] = deque(range(num_blocks))
        # 物理块当前承载的内容哈希；块被覆盖后旧身份即失效
        self.block_content: Dict[int, int] = {}
        # 作者的 _block_tracker[...].last_accessed：块在用期间由 scheduler 每步刷新，
        # 回池（add）时才被 evictor 读走（§12.2 F5）
        self.last_accessed: Dict[int, float] = {}
        self.num_hashed_tokens: Dict[int, int] = {}
        self.queries = 0
        self.hits = 0

    # ---- 查询 ----

    def lookup(self, content_hash: int) -> Optional[int]:
        return self.cached_blocks.get(content_hash)

    # ---- 分配 ----

    def allocate_immutable_block(self, content_hash: int, num_hashed_tokens: int,
                                 now: float, prev_block_id: Optional[int] = None) -> int:
        """分配一个内容已知的完整块，命中则复用。返回物理块号。"""
        self.queries += 1
        cached_block_id = self.cached_blocks.get(content_hash)
        if cached_block_id is not None:
            self.hits += 1
            self._incr_refcount_cached_block(cached_block_id, now)
            return cached_block_id

        block_id = self._allocate_block_id(content_hash)
        self.num_hashed_tokens[block_id] = num_hashed_tokens
        self.last_accessed[block_id] = now
        return self._promote_to_immutable_block(block_id, content_hash, now)

    def _allocate_block_id(self, content_hash: Optional[int]) -> int:
        if self.hashless:
            block_id = self.hashless.popleft()
            self.refcount[block_id] = 1
            self.block_content.pop(block_id, None)
            return block_id
        if self.evictor.num_blocks == 0:
            raise RuntimeError("No free blocks")
        block_id, evicted_hash = self.evictor.evict(content_hash=content_hash)
        assert self.cached_blocks[evicted_hash] == block_id
        assert self.refcount[block_id] == 0
        del self.cached_blocks[evicted_hash]
        self.block_content.pop(block_id, None)
        self.refcount[block_id] = 1
        return block_id

    def _promote_to_immutable_block(self, block_id: int, content_hash: int,
                                    now: float) -> int:
        if content_hash not in self.cached_blocks:
            self.cached_blocks[content_hash] = block_id
            self.block_content[block_id] = content_hash
            return block_id
        # 同一份内容已有物理块：退回刚拿到的块，改指向已缓存的那个
        self._free_hashless(block_id)
        target = self.cached_blocks[content_hash]
        self._incr_refcount_cached_block(target, now)
        return target

    def _free_hashless(self, block_id: int) -> None:
        self.refcount[block_id] -= 1
        assert self.refcount[block_id] == 0
        self.block_content.pop(block_id, None)
        self.hashless.append(block_id)

    def _incr_refcount_cached_block(self, block_id: int, now: float) -> None:
        self.refcount[block_id] += 1
        if self.refcount[block_id] == 1:
            # 曾被放进 evictor 的缓存块被命中捞回；ARC 在这里做 T2 promotion
            if block_id in self.evictor:
                self.evictor.remove(block_id)
        self.last_accessed[block_id] = now

    # ---- 释放 ----

    def free_block(self, block_id: int, now: Optional[float] = None) -> None:
        """引用减一；归零则按 ``_decr_refcount_cached_block`` 回到 evictor。"""
        assert self.refcount[block_id] > 0, f"block {block_id} 引用已为 0"
        self.refcount[block_id] -= 1
        if self.refcount[block_id] > 0:
            return
        content_hash = self.block_content.get(block_id)
        if content_hash is None:
            self.hashless.append(block_id)
            return
        assert content_hash in self.cached_blocks
        self.evictor.add(block_id, content_hash,
                         self.num_hashed_tokens.get(block_id, 0),
                         now if now is not None else self.last_accessed[block_id])

    def mark_accessed(self, block_id: int, now: float) -> None:
        """对应 ``mark_blocks_as_accessed``：只刷新在用块的时间戳。

        作者的 ``Evictor.update()`` 在 LRU 与 ARC 里都是 ``assert False``（§12.2 F6），
        因此这里也**只**允许刷新 active 块；非 active 块传进来就是接线错了。
        """
        assert self.refcount[block_id] > 0, (
            f"block {block_id} 不在用，作者路径会撞进 Evictor.update 的 assert False"
        )
        self.last_accessed[block_id] = now

    # ---- 状态快照 ----

    def free_count(self) -> int:
        return len(self.hashless) + self.evictor.num_blocks

    def snapshot(self) -> dict:
        """供逐事件对拍的可比较状态；不含堆的内存排布。"""
        ev = self.evictor
        state = {
            "free_count": self.free_count(),
            "hashless": list(self.hashless),
            "cached": dict(sorted(self.cached_blocks.items())),
            "refcount": {b: c for b, c in sorted(self.refcount.items()) if c},
        }
        if isinstance(ev, ReferenceArcEvictor):
            state |= {
                "p": ev.p,
                "T1": self._logical_order(ev.T1_table),
                "T2": self._logical_order(ev.T2_table),
                "T1_active": sorted(ev.T1_active),
                "T2_active": sorted(ev.T2_active),
                "B1": list(ev.B1),
                "B2": list(ev.B2),
            }
        elif isinstance(ev, ReferenceLruEvictor):
            state["free_table"] = self._logical_order(ev.free_table)
        return state

    @staticmethod
    def _logical_order(table: Dict[int, BlockMetaData]) -> List[int]:
        """按 evictor 实际的淘汰序列出块号；堆里的死条目不参与。"""
        return [
            block_id for _, _, block_id in sorted(
                (meta.last_accessed, -meta.num_hashed_tokens, block_id)
                for block_id, meta in table.items()
            )
        ]
