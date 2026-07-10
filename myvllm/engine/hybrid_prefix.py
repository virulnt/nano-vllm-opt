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
from typing import TYPE_CHECKING, Callable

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


@dataclass(frozen=True)
class HybridPrefixMatch:
    """两层 GDN 检查点查找的结果：能复用到哪个块边界，以及它在哪一层。

    三个字段必须同时有意义：``num_blocks == 0``、``tier == "none"``、
    ``content_hash == -1`` 三者要么全部成立要么全部不成立。不允许「有边界但没有
    层」这种中间态——调用方据 ``tier`` 决定走 D2D 还是排一次 H2D，边界与层分开
    表达就会出现两个字段各自可信、组合起来无法执行的情况。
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
    """在 GPU 与 host 两层里取最深的可兑现检查点边界；同边界优先 GPU。

    ``block_hashes`` 是 ``BlockManager.can_allocate`` 已确认 **KV 全部命中** 的那一段
    链式块哈希，因此结果天然不会越过 KV 连续命中边界：越过意味着 attention 层拿不到
    那一段的 KV，而 GDN state 却已经吃过这些 token，两条路径的历史长度不一致。

    **从右往左逐块回扫，每个位置先查 GPU 再查 host。** 这一个顺序同时满足「取最深」
    和「同边界优先 GPU」，不需要两层各扫一遍再比较：先命中的一定更深，同一位置上
    GPU 先被问到。同样深度不选 host，是因为它要多付一趟 49.5 MiB 的 H2D 却换不到
    更多可复用 token。

    **无副作用**：不 pin、不刷新 LRU、不记账、不发起任何传输。``can_allocate`` 在物理
    块不足时会被调用方重试，这里任何一次记账都会被重复计数（与 ``lookup`` 同源的
    缺陷 D1）。真正的复用信号在 admission 那一次上报。

    ``host_index is None``（默认关闭）时行为与 ``longest_checkpointed_prefix`` 完全
    一致，只是把结果包进 ``HybridPrefixMatch``。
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
    """一次 host 命中的完整身份，用来拒绝 stale completion。

    GPU 载入在同一步内同步完成，槽位号就够用；host 恢复跨若干步异步完成，期间槽位
    可能被淘汰后复用、目录可能被 ``reset``。只有 ``(slot, generation, epoch)`` 三元组
    能区分「我等的那份 state」和「同一个槽位上现在这份别的 state」。
    """

    slot: int
    generation: int
    epoch: int
    content_hash: int


@dataclass
class GDNPrefixState:
    """一条请求的 GDN 前缀检查点状态。

    这些字段不是彼此独立的：``handle`` 与 ``pending_tokens`` 必须同生同死——前者是
    被 pin 住的 CPU 检查点身份，后者是它兑现之后才能成为 ``num_cached_tokens`` 的
    边界，只清掉一个就会留下「有边界没身份」或「pin 归还不掉」的半份状态。散成
    平铺字段挂在 ``Sequence`` 上时这条约束只能靠每个调用点自觉，所以 host 侧的
    写入统一收进 ``bind_host`` / ``release_host`` 一对方法。

    load/save 槽位与 ``kv_frontier_tokens`` 没有这种成对关系，仍按字段直接读写。
    """

    # GDN 检查点槽位，-1 表示无。load 由前缀命中时写入、ModelRunner 在本次前向前
    # 消费；save 由 Scheduler 在本步末尾正好落在检查点边界时预留、ModelRunner 在
    # 前向后写回。两者都由 Scheduler 在 postprocess 里清零并归还 pin。
    load_slot: int = -1
    save_slot: int = -1
    # 两层查找的结论：命中落在哪一层。由 ``can_allocate`` 幂等写入（容量不足会重试，
    # 重复写同一个值无副作用）。
    tier: str = "none"
    # 已 pin 住的 CPU 检查点身份，None 表示本请求不走 host 恢复。
    handle: HostCheckpointHandle | None = None
    # H2D 落地后才会成为 ``num_cached_tokens`` 的那个边界。**在此之前它不是**——
    # ``num_cached_tokens`` 的含义是「这一段可以直接跳过前向」，而 state 还没到位。
    pending_tokens: int = 0
    # 内容驱动放置：本请求的 KV 前缀命中到此为止（token 数，块对齐），-1 表示一块
    # 都没命中。**这不是「内容分叉点」**——``can_allocate`` 的链式哈希匹配停在这里
    # 可能有三种原因：真的分叉、该块已被前缀缓存淘汰、或该内容从未被播种过。但作为
    # 检查点位置它对三种原因都成立：这一段接下来由本请求自己 prefill 并注册 KV 块，
    # 前向结束后该位置必定存在完整 KV 前缀，检查点因此可兑现。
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
        """交还 host 恢复状态并返回它承诺的边界；是否兑现由调用方决定。

        目录侧的 ``release(handle)`` 必须由调用方在此之前完成——这里只清主机侧字段，
        不碰目录，避免一个数据类同时成为两处状态的写入者。
        """
        pending = self.pending_tokens
        self.handle = None
        self.pending_tokens = 0
        return pending


@dataclass
class HostCheckpointIndexStats:
    """host 层的探测、准入与兑现计数。

    ``probes / hits / admitted / completed`` **必须分开**：查得到不等于拿得到资源，
    拿到资源不等于 H2D 成功提交，中间每一步都可能因为容量、rollback 或错误退出。
    合并成一个 hit 就无法分辨「更深命中没兑现」和「真的省下了前向」——与 GPU 侧
    ``hits`` 和 ``clamped_blocks`` 必须分开是同一个理由。
    """

    probes: int = 0
    hits: int = 0
    admitted: int = 0
    completed: int = 0
    # 只在 completed 之后累加，不在 admission 时预记。
    restored_blocks: int = 0
    published: int = 0
    duplicates_dropped: int = 0
    evictions: int = 0
    reserve_failures: int = 0
    aborted: int = 0
    # 设备/传输错误导致放弃的份数。**必须与 aborted 分开**：后者是「本次没缓存成」
    # 这条正常策略分支，合并计数会让故障被命中率吃掉，正是不允许的 silent fallback。
    transfer_failures: int = 0
    # 因为没有空闲 staging 而在**动目录之前**就放弃的次数。与 aborted 分开是因为
    # 它连槽位都没预留过，既没有淘汰任何内容也没有付出传输。
    skipped_no_staging: int = 0


_HOST_FREE = 0
_HOST_CAPTURING = 1
_HOST_READY = 2


class HostCheckpointIndex:
    """固定容量的 CPU 侧 GDN 检查点目录；只做主机侧决策，不持有任何张量。

    身份与 ``HybridStateIndex`` 完全共用一套链式块哈希，不引入第二套内容寻址。
    槽位相位 ``FREE → CAPTURING → READY`` 三者互斥，read pin 与 READY 正交。

    与 GPU 目录有两处**故意不同**：

    1. ``reserve_capture`` 带 key 并提前去重。GPU 侧 ``reserve()`` 预留时还不知道自己
       将来发布成什么，重复只能在 ``publish`` 时发现并回收槽位；host 侧一次 capture
       要先付一趟 49.5 MiB 的 D2H，事后再丢等于白搬，所以同 key 已经 READY 或正在
       CAPTURING 时直接拒绝预留，调用方跳过本次缓存写入即可。
    2. ``acquire`` 返回带 generation/epoch 的 handle 而不是裸槽位号，见
       ``HostCheckpointHandle``。

    CAPTURING 槽位不进 ``_lru``，因此天然不可被淘汰，不需要额外 pin：正在飞的 D2H
    的落点被挪走会写坏别人的内容。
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
        # 槽位复用代次：内容身份每被销毁一次就 +1，旧 handle 据此被识别为 stale。
        self._slot_generation: list[int] = [0] * capacity
        self._capturing: dict[int, int] = {}
        self._free: deque[int] = deque(range(capacity))
        # 仅收录 READY 槽位，最左端最旧；pinned 槽位仍留在表里，淘汰时跳过。
        self._lru: OrderedDict[int, None] = OrderedDict()
        self._pins: dict[int, int] = {}

    def __len__(self) -> int:
        return len(self._hash_to_slot)

    @property
    def epoch(self) -> int:
        """目录代次；``reset`` 后 +1，用来拒绝 reset 之前发起的 capture 回来发布。"""
        return self._epoch

    def lookup(self, content_hash: int) -> int:
        """查询已发布检查点的槽位；未命中返回 -1。**无副作用**，可安全重试。"""
        return self._hash_to_slot.get(content_hash, -1)

    def reserve_capture(self, content_hash: int) -> int:
        """为一份将要搬到 host 的检查点预留槽位；重复或无处可放时返回 -1。

        返回 -1 不是错误路径，是「本次缓存写入跳过」这一条正常策略分支：周期性
        write-through 是有界 best-effort 缓存，不阻塞任何在跑的请求。
        """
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
        """把 D2H 已完成的 CAPTURING 槽位登记为可命中内容。

        ``content_hash`` 必须与预留时给的一致：身份在 ``reserve_capture`` 就已确定，
        搬完之后换一个 key 发布意味着搬的和登记的不是同一份前缀。
        """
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
        """因设备/传输错误放弃一个 CAPTURING 槽位。

        与 ``abort`` 的唯一区别是记在哪个计数器上，而这个区别不能省：``abort`` 是
        「容量不足、本次不缓存」这条正常分支，把故障混进去等于让错误伪装成 cache miss。
        """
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
        """按身份归还一次 pin。

        身份不符必须显式报错而不是静默忽略：静默忽略会让真正持有该槽位的 pin 永远
        归还不掉，槽位再也淘汰不出去，容量被一份没人要的 state 永久占住。
        """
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
        """清空目录并推进 epoch；有 pin 或有在飞 capture 时拒绝。

        在飞的 capture 同样要拒绝：它的落点是某个具体槽位，清空之后那趟 D2H 仍会写
        进 host 内存，只是没人再认得它是什么。
        """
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
    """GDN 前缀检查点的主机侧管理者：两层目录 + 边界策略。

    对 ``BlockManager`` 它是一个 ``PrefixConstraint``（见 ``block_manager``）：KV 前缀
    命中要被 GDN 可恢复边界二次夹紧，而 BlockManager 不需要知道夹紧的理由，也不需要
    认识 linear attention。对 Scheduler 它额外提供「本步该在哪里停、停下之后发布
    什么」这一套边界策略——这套策略只读写目录与 ``seq.gdn``，与队列无关，所以它属于
    这里而不是调度循环。

    **不做搬运。** D2H/H2D 的排队、staging 与 CUDA event 归 Scheduler 与
    ``hybrid_prefix_offload``；这里只决定「哪份 state 对应哪个前缀、还能不能用」。
    两层目录仍然直接暴露为 ``gpu`` / ``host``，因为传输生命周期里的 pin 归还与发布
    必须由持有那趟传输的一方调用，包一层只会多一个转发。
    """

    def __init__(
        self,
        gpu: HybridStateIndex,
        host: HostCheckpointIndex | None,
        block_size: int,
        host_lookup: bool = True,
    ) -> None:
        self.gpu = gpu
        # None 表示 CPU 层关闭，此时两层查找退化成与单层逐字一致的 GPU 查找。
        self.host = host
        self.block_size = block_size
        # 查找是否看得见 CPU 层。False 是测量对照（照常 capture、不回填），**只影响
        # 可见性，不影响所有权**——目录仍然由这里 reset。
        self.host_lookup = host_lookup

    # ---- PrefixConstraint：KV 前缀命中的夹紧与兑现 ----

    def clamp(self, seq: "Sequence", block_hashes: list[int]) -> int:
        """在 KV 已全部命中的 ``block_hashes`` 里返回真正可复用的块数。

        GDN recurrent state 不能从序列中途起算：跳过的 token 必须有一份覆盖到该位置的
        state 快照，否则 linear-attention 层拿不到历史。因此可复用前缀是「KV 全命中」
        与「末尾正好是检查点边界」的下确界，通常严格短于纯 attention 模型的命中长度。
        两层里取最深的那个合法边界，同深度优先 GPU（见 ``match_checkpoint_prefix``）。

        **无副作用**（对 ``seq`` 的幂等写入除外）：``can_allocate`` 在物理块不足时会被
        调用方重试，任何记账都会被重复计数（缺陷 D1）。记账在 ``bind`` 那一次。
        """
        # 记录 KV 前缀命中边界。链式哈希停止匹配可能因为真分叉、该块已被淘汰或从未
        # 播种，三者在这里分辨不出来，所以它是 **KV 命中边界** 而不是内容分叉点。
        # 作为检查点位置三种原因都成立：这一段接下来由本请求自己 prefill 并注册，
        # 前向后该位置必有完整 KV 前缀。
        seq.gdn.kv_frontier_tokens = len(block_hashes) * self.block_size if block_hashes else -1
        match = match_checkpoint_prefix(block_hashes, self.gpu, self.host if self.host_lookup else None)
        seq.gdn.tier = match.tier
        return match.num_blocks

    def bind(self, seq: "Sequence", content_hash: int, num_blocks: int) -> bool:
        """兑现一次命中：钉住资源并记一笔账。返回这段前缀现在是否就能跳过前向。

        ``content_hash`` 是第 ``num_blocks - 1`` 块的链式哈希，而 ``clamp`` 已保证该块
        正好落在检查点边界上，所以 acquire 必定命中。两次调用之间没有任何淘汰时机
        （``reserve`` 只在本轮全部分配之后进行），命中不了说明目录被并发改动。

        host 命中返回 ``False``：H2D 还没落地，那一段还不能跳过前向。
        """
        frontier = seq.gdn.kv_frontier_tokens
        kv_hit_blocks = frontier // self.block_size if frontier > 0 else 0
        self.gpu.record_allocation(kv_hit_blocks, num_blocks)
        if self.host is not None and self.host_lookup:
            # probes/hits 记在真正分配的这一次，不记在查找里：``clamp`` 会随容量重试被
            # 反复调用，放在查找侧会重复计账（与缺陷 D1 同源）。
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

    # ---- 边界策略：本步在哪里停、停下之后发布什么 ----

    def chunk_limit(self, seq: "Sequence", num_tokens: int) -> int:
        """把 prefill chunk 截断到下一个检查点停靠点，使状态落在可寻址边界上。

        GDN state 只在一次前向结束时才是「到某个 token 为止」的完整快照，中途取不到。
        不做这个截断，chunk 末尾几乎不会正好落在想要的位置上，检查点目录就永远填不满，
        前缀缓存对 linear-attention 层等于没开。这与上游 vLLM 的 block-aligned
        scheduling 是同一个手段，代价是长 prompt 多几次前向；attention 侧多出的那几次
        读的是已写入的分页 KV，走既有 chunked prefill 路径。

        停靠点有两类，缺一不可：

        - **固定 interval**：无条件覆盖，第一条请求就能播种，没有检测延迟；
        - **KV 前缀边界**：本请求可复用的已缓存内容到此为止的位置。固定 interval 的
          位置由几何决定，共享前缀短于 interval 时前缀里一个检查点都没有，复用直接
          归零（vLLM issue #45238 的失败模式）。这个边界由 workload 决定，正好补上
          这一段。

        这个边界**不是内容分叉点**，理由见 ``clamp``；但作为停靠点三种原因都成立。
        真正的 content divergence boundary 需要请求级标签，此处拿不到。
        """
        if num_tokens <= 0:
            return num_tokens
        boundary = (seq.num_cached_tokens // self.gpu.interval + 1) * self.gpu.interval
        frontier = seq.gdn.kv_frontier_tokens
        if frontier > seq.num_cached_tokens:
            # 内容驱动放置：前缀边界通常不在 interval 的整数倍上，必须单独当作一个
            # 停靠点。取二者中更近的那个，保证每个想要的位置都被精确落到。
            boundary = min(boundary, frontier)
        return min(num_tokens, boundary - seq.num_cached_tokens)

    def boundary(self, seq: "Sequence") -> int:
        """本步末尾若正好落在检查点停靠点上则返回该 token 边界，否则返回 0。

        两类停靠点见 ``chunk_limit``。这个判定由 ``reserve`` 与 ``settle`` 共用——各写
        一遍的话，GPU 层与 CPU 层迟早在「什么算一个边界」上悄悄分岔，而两层用的必须
        是同一套身份。

        ``draft_tokens`` 非空时前向覆盖的是全部 draft，真正提交的只有被接受的前缀，
        槽位里的 state 不对应任何已提交前缀。投机与 hybrid 目前互斥（见 Config），
        这里显式拒绝而不是赌接受长度，避免将来放开时静默发布错内容。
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
            # 只统计「不在间隔网格上、纯粹因 KV 前缀边界才存在」的检查点，否则两类
            # 停靠点重合时会把间隔覆盖的功劳记到内容驱动放置头上。
            self.gpu.stats.kv_frontier_reserved += 1

    def settle(self, seq: "Sequence", block_hash_at: "Callable[[Sequence, int], int]") -> int:
        """前向已完成：归还命中 pin，并按本步真实边界发布或放弃写回槽位。

        必须在 KV 块哈希注册之后、``num_cached_tokens`` 推进之前调用——发布用的身份
        是本步刚注册的那个块的链式哈希，由 ``block_hash_at`` 提供。

        Args:
            seq: 本步已完成前向的请求。
            block_hash_at: ``(seq, prefix_tokens) -> 链式块哈希``，不可用时返回 -1。
                目录不持有 token，身份只能由 KV 侧给。

        Returns:
            本步形成的可寻址检查点内容哈希；没有则为 -1。调用方据此决定要不要再往
            CPU 层写一份。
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
        # 块表已归还，旧的前缀边界不再对应任何缓存内容；重新入场时由 clamp 重测。
        seq.gdn.kv_frontier_tokens = -1
