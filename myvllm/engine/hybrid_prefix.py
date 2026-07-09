"""GDN 前缀检查点的主机侧目录：内容哈希 → 设备槽位。

本模块只做「哪份 GDN state 对应哪个 token 前缀、还能不能被复用」这一主机侧决策，
不持有任何 CUDA 张量；设备侧存储见 ``hybrid_state.HybridStateCheckpointPool``。
两者的分工与 ``BlockManager`` / ``kv_cache`` 一致。

**为什么检查点间隔不是 KV block size。** recurrent state 的身份是「到第 N 个 token
为止的全部历史」这一个前缀点，与它覆盖多少 token 无关，因此一份快照的字节数恒定：
Qwen3.5-4B 上是 49.5 MiB，而同样覆盖 256 个 token 的 KV 只有 8 MiB。按 KV block
逐块存快照要付 6.2 倍于 KV 本身的显存，容量上不可行。间隔因此是 recurrent
geometry 自己的属性（``Config.hybrid_state_cache_interval``），必须是 block size 的
整数倍——这样每个检查点边界都恰好落在一个封闭块的末尾，可以直接复用
``BlockManager`` 的链式块哈希作为身份，无需第二套内容寻址。

上游 vLLM 的 Mamba prefix caching（PR #28176 "Lighter Mamba Prefix Cache"、
#30877 "align mode"，2026-01-23 合入 5206e5e）出于同样的容量原因采用 chunk 粒度
而非 block 粒度缓存，并用块对齐调度保证状态落在可寻址的边界上。本实现沿用该结构，
但检查点池是独立于 KV block 池的固定容量池，不复用 block table 的 null-block 占位。
"""

from collections import OrderedDict, deque
from dataclasses import dataclass


def is_hybrid_model(hf_config) -> bool:
    """模型是否含 linear-attention 层，即是否存在需要跨步保留的 GDN state。"""
    return "linear_attention" in (getattr(hf_config, "layer_types", None) or [])


@dataclass
class HybridStateIndexStats:
    """GDN 前缀检查点目录的命中与周转统计。"""

    lookups: int = 0
    hits: int = 0
    # 分配时 KV 侧至少能命中一个块的请求数。``hits / lookups`` 的分母混进了「本来就
    # 没有共享前缀」的请求，看不出检查点有没有兑现；有可复用内容时的命中率要用
    # ``hits / lookups_with_kv_prefix``。
    lookups_with_kv_prefix: int = 0
    # 真正被检查点兑现、跳过前向的块数总和。与检查点池字节数相除即
    # 「每复用一个 token 摊多少 checkpoint 显存」。
    reused_blocks: int = 0
    published: int = 0
    # 在检测到的 KV 前缀边界（而非固定间隔）上额外落的检查点数。
    kv_frontier_reserved: int = 0
    # 「KV 有更长命中、但边界上没有检查点」被迫丢弃的 block 数。区分「本来就没有
    # 共享前缀」与「有共享前缀却因稀疏保留用不上」——两者在 hits 上无法分辨。
    clamped_blocks: int = 0
    duplicates_dropped: int = 0
    evictions: int = 0
    reserve_failures: int = 0
    aborted: int = 0


class HybridStateIndex:
    """固定容量的 GDN 检查点目录，按链式块哈希寻址，LRU 淘汰。

    槽位有三种状态，任一时刻互斥：

    - **free**：在 ``_free`` 里，内容无意义；
    - **pending**：已被 ``reserve`` 取走、等待本步前向写入，尚未发布身份，
      因此对 ``lookup`` 不可见；
    - **published**：``_slot_hash[slot] != -1`` 且 ``_hash_to_slot`` 指向它。

    正交于上述状态的是 pin 计数：``> 0`` 表示本步有请求正要从它载入（或它是
    本步的 pending 目标），淘汰必须跳过。pin 由 ``release`` / ``publish`` /
    ``abort`` 在 scheduler 的 postprocess 里成对归还——发布必须晚于前向，
    与 ``BlockManager.hash_blocks`` 只在 postprocess 注册 KV 块哈希同理：
    前向没跑完，槽位里就还不是它声称的那个前缀的状态。
    """

    def __init__(self, capacity: int, interval: int, block_size: int) -> None:
        if capacity < 1:
            raise ValueError("HybridStateIndex capacity 必须 >= 1")
        if interval < block_size or interval % block_size != 0:
            raise ValueError(f"检查点间隔 {interval} 必须是 block size {block_size} 的正整数倍")
        self.capacity = capacity
        # interval 只是**放置**策略（每隔多少 token 无条件落一份），不是查找约束：
        # 内容驱动放置会在任意封闭块边界上落检查点，查找因此必须逐块回扫。
        self.interval = interval
        self.block_size = block_size
        self.stats = HybridStateIndexStats()
        self._hash_to_slot: dict[int, int] = {}
        self._slot_hash: list[int] = [-1] * capacity
        self._free: deque[int] = deque(range(capacity))
        # 仅收录 published 槽位，最左端最旧；pinned 槽位仍留在表里，淘汰时跳过。
        self._lru: OrderedDict[int, None] = OrderedDict()
        self._pins: dict[int, int] = {}

    def __len__(self) -> int:
        return len(self._hash_to_slot)

    def lookup(self, content_hash: int) -> int:
        """查询已发布检查点的槽位；未命中返回 -1。**无副作用**，可安全重试。

        ``can_allocate`` 在容量不足时会被调用方重试，任何在这里做的 LRU 学习都会
        被重复计账；真正的复用信号统一在 ``acquire`` 里上报（缺陷 D1 同源）。
        """
        return self._hash_to_slot.get(content_hash, -1)

    def longest_checkpointed_prefix(self, block_hashes: list[int]) -> int:
        """在已命中的 KV 前缀里，返回最长且有 GDN 检查点的块数。

        ``block_hashes[i]`` 是第 i 个块的链式哈希，列表长度即 KV 侧命中的块数。
        GDN state 无法从中途起算，因此可复用前缀被夹在两个条件之间：KV 必须全部
        命中，且末尾必须正好是一个存有 state 的检查点。取二者的下确界——这就是
        hybrid 路径命中率天然低于纯 attention 路径的原因，差额记进 clamped_blocks。

        **从右往左逐块回扫**，不假设检查点落在 interval 的整数倍上：内容驱动放置
        会在检测到的 KV 前缀边界处额外落检查点，那个位置由 workload 决定。回扫在
        第一个命中处停止，因此常见情形（末尾就有检查点）只做一次字典查找。

        **无副作用**：统计由 ``record_allocation`` 在真正分配时记一次。放在这里会随
        ``can_allocate`` 的容量重试被重复计账（缺陷 D1）。
        """
        for num_blocks in range(len(block_hashes), 0, -1):
            if self.lookup(block_hashes[num_blocks - 1]) != -1:
                return num_blocks
        return 0

    def record_allocation(self, kv_hit_blocks: int, cached_blocks: int) -> None:
        """在真正完成一次分配时记一笔命中账；每个请求恰好一次。

        ``kv_hit_blocks`` 是 KV 侧能命中的块数，``cached_blocks`` 是被检查点夹紧后
        真正跳过的块数，两者之差就是「有共享前缀却因稀疏保留用不上」的量。
        """
        self.stats.lookups += 1
        if kv_hit_blocks > 0:
            self.stats.lookups_with_kv_prefix += 1
        if cached_blocks > 0:
            self.stats.hits += 1
        self.stats.reused_blocks += cached_blocks
        self.stats.clamped_blocks += kv_hit_blocks - cached_blocks

    def orphan_slots(self, live_block_hashes) -> int:
        """已发布但其 KV 块已不在前缀缓存里的槽位数。**是下界，不是精确值。**

        检查点目录与 KV block 池的淘汰完全独立：KV 块被 ARC/LRU 回收时
        （``BlockManager._allocate_block`` 删掉它的哈希项）没有任何人通知这里，于是
        一份 49.5 MiB 的 state 可能继续占着 8 个槽位之一，却永远凑不齐
        ``longest_checkpointed_prefix`` 要求的「KV 全命中」，命中率贡献恒为 0。

        正确性不受影响——查找以 KV 匹配为先，不会拿它错误恢复——所以这只是观测量，
        用来回答「要不要做 KV-aware 的联合淘汰」。这类槽位有自清理倾向：它们不会被
        ``acquire`` 触碰，因此会沉到 LRU 最左端，成为 ``_evict_one`` 的第一顺位。

        Args:
            live_block_hashes: 仍可被前缀命中的链式块哈希集合，即
                ``BlockManager.hash_to_block_id``。两侧用的是同一套哈希。

        Returns:
            不可兑现的已发布槽位数下界。哈希自己不在表里可证明不可命中；哈希在、但
            链上某个祖先块已被淘汰的情形同样不可命中，这里查不出来——要查得回扫整条
            链，而目录不持有 token。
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
        """为本步末尾的状态写回预留一个 pending 槽位；无可淘汰槽位时返回 -1。

        返回 -1 只是「这次没缓存成」，不是错误路径：调用方跳过本次检查点即可。
        """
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
        """把写回完成的 pending 槽位登记为可命中内容，并归还其 pin。

        同一哈希已有槽位时保留旧的、回收新的：两条并发 prefill 会各自算出同一份
        state，重复登记会让一个前缀点在 LRU 里占两份容量（与
        ``BlockManager._merge_duplicate_block`` 同源的问题）。
        """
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
