from dataclasses import dataclass
from typing import Protocol

import numpy as np
import xxhash

from myvllm.engine.prefix_cache import FreeBlockQueue, make_free_block_queue
from myvllm.engine.sequence import Sequence


class PrefixConstraint(Protocol):
    """对 KV 前缀命中的二次夹紧。

    ``BlockManager`` 只知道「这一段 token 的 KV 还在不在」。模型里可能还存在第二种
    跨步状态——当前是 Qwen3.5 的 GDN recurrent state——它有自己的可恢复边界，命中必须
    取二者的下确界。BlockManager 不需要知道那是什么状态、存在哪一层、要不要搬运，只
    需要知道「命中要被夹到多短」和「夹完之后现在能不能用」。纯 attention 模型传
    ``None``，KV 路径逐字不变。

    ``clamp`` 会随物理块容量不足被调用方反复重试，因此**必须无副作用**（对 ``seq`` 的
    幂等写入除外）；复用信号与记账只能落在 ``bind`` 那一次。这条约束原先只靠注释维持
    （缺陷 D1），拆成两个方法之后 ``clamp`` 在接口上就拿不到记账时机。

    实现见 ``hybrid_prefix.GDNCheckpointManager``。
    """

    def clamp(self, seq: Sequence, block_hashes: list[int]) -> int:
        """在 KV 已全部命中的 ``block_hashes`` 里返回真正可复用的块数。"""
        ...

    def bind(self, seq: Sequence, content_hash: int, num_blocks: int) -> bool:
        """兑现一次命中：钉住资源并记账。返回这段前缀现在是否就能跳过前向。"""
        ...

    def reset(self) -> None:
        """随 ``reset_prefix_cache`` 清空自己的目录。"""
        ...

    def orphan_slots(self, live_block_hashes) -> int:
        """已发布但其 KV 块已不在前缀缓存里的槽位数下界。"""
        ...


@dataclass
class BlockManagerStats:
    """Level 1 Prefix Cache replacement 的分配结果统计。"""

    prefix_cached_blocks_reused: int = 0
    prefix_cached_blocks_overwritten: int = 0
    pure_free_blocks_allocated: int = 0
    # hybrid swap 换回时直接复用仍驻留的同内容块，未从 host 回传。
    swap_restore_reused_blocks: int = 0


class Block:
    """一个可复用物理 KV block 的主机侧元数据。

    ``ref_count`` 为 0 仅表示 block 可重新分配；哈希和 token 元数据会保留，
    使空闲但内容尚未被覆盖的完整 block 仍可命中前缀缓存。

    ``last_accessed`` / ``num_hashed_tokens`` 供 Prefix Cache 替换策略打分，
    都是主机侧元数据：不进 GPU 张量，也不进 ``Sequence.__getstate__`` 的
    worker 传输元组。
    """

    def __init__(self, block_id):
        self.block_id = block_id
        self.ref_count = 0
        self.hash = -1
        self.token_ids = []
        # 本份缓存内容最后一次被外部请求使用的时刻（monotonic 秒）。对同一份内容
        # 单调不减：前缀命中只允许往前推，不允许回拨（见 allocate 的命中分支）。
        self.last_accessed: float = 0.0
        # 本块覆盖到 prefix 的第几个 token，即 (块表下标 + 1) * block_size；
        # 只由 hash_blocks 写，用作同分数时的 tie-break。
        self.num_hashed_tokens: int = 0

    def update(self, hash: int, token_ids: list[int]):
        self.hash = hash
        self.token_ids = token_ids

    def reset(self):
        # 内容生命周期的起点：这里无条件重置时间戳不违反单调性约束，后者约束的是
        # 「同一份内容的最后访问时刻」，不是物理块编号的历史。
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []
        self.last_accessed = 0.0
        self.num_hashed_tokens = 0


class BlockManager:
    """管理物理 KV blocks、前缀共享及序列到 block 的引用关系。

    ``free_block_ids`` 与 ``used_block_ids`` 必须互斥。序列共享命中时只增加
    ``ref_count``；只有最后一个引用释放后 block 才回到空闲队列。重新分配
    block 时才移除其旧哈希注册，避免前缀缓存指向已被覆盖的内容。
    """

    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        policy: str = "arc",
        enable_prefix_cache: bool = True,
        constraint: PrefixConstraint | None = None,
    ):
        self.block_size = block_size
        self.enable_prefix_cache = enable_prefix_cache
        # 非 None 表示 KV 前缀命中还要被第二种跨步状态的可恢复边界夹紧（见
        # PrefixConstraint）。**持有它就要负责在 reset_prefix_cache 里清空它。**
        self.constraint = constraint
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        self.hash_to_block_id: dict[int, int] = {}
        # 空闲块池即 Prefix Cache 替换策略对象；对外仍以 free_block_ids 暴露，
        # len() / in / remove() 三种既有用法不变（见 myvllm/engine/prefix_cache.py）。
        self.free_block_ids: FreeBlockQueue = make_free_block_queue(policy, self.blocks)
        self.used_block_ids: set[int] = set()
        self.stats = BlockManagerStats()

    @property
    def num_blocks(self) -> int:
        return len(self.blocks)

    @property
    def num_free_blocks(self) -> int:
        return len(self.free_block_ids)

    @property
    def kv_utilization(self) -> float:
        total = self.num_blocks
        return 0.0 if total == 0 else len(self.used_block_ids) / total

    @property
    def orphan_checkpoint_slots(self) -> int:
        """约束侧已发布但已无对应 KV 前缀的槽位数下界；无约束时为 0。

        两侧的淘汰独立，只有同时持有 ``hash_to_block_id`` 与目录的这里能算。语义与
        下界的成因见 ``PrefixConstraint.orphan_slots`` 的实现。
        """
        if self.constraint is None:
            return 0
        return self.constraint.orphan_slots(self.hash_to_block_id)

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        """计算链式块哈希，使相同 token block 在不同前缀下不会混淆。"""
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()

    def _predicted_hash(self, seq: Sequence, index: int, prefix: int) -> int:
        """预测第 ``index`` 个块**将要**注册的链式哈希；无法预测时返回 -1。

        这里只算内容身份、不写 ``hash_to_block_id``——KV 还没算出来，提前发布会让
        别的序列命中一份不存在的缓存。身份提前一步是为了把「这次要写的是什么」交给
        替换策略：作者的 allocator 正是先算内容哈希再要块
        （``prefix_caching_block.py:158-243``），策略据此判定 ghost 命中。

        两种情况没有身份：未封闭尾块（内容还没定），以及 ``eviction_dirty`` 的序列
        （``hash_blocks`` 会整体跳过注册，预测出来的身份不会兑现）。
        """
        is_open_tail = index == seq.num_blocks - 1 and seq.last_block_num_tokens < self.block_size
        if seq.eviction_dirty or is_open_tail:
            return -1
        return self.compute_hash(seq.block(index), prefix)

    def _allocate_block(self, seq: Sequence, content_hash: int = -1) -> int:
        block_id = self.free_block_ids.pop_victim(content_hash)
        block = self.blocks[block_id]
        assert block.ref_count == 0
        if block.hash == -1:
            self.stats.pure_free_blocks_allocated += 1
        else:
            self.stats.prefix_cached_blocks_overwritten += 1
        if block.hash != -1 and self.hash_to_block_id.get(block.hash) == block_id:
            del self.hash_to_block_id[block.hash]
        block.reset()
        block.last_accessed = seq.cache_access_time
        self.used_block_ids.add(block_id)
        return block_id

    def _deallocate_block(self, block_id: int):
        assert self.blocks[block_id].ref_count == 0
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)

    def reset_prefix_cache(self) -> None:
        """清空前缀缓存内容与替换策略状态；只允许在无在跑序列时调用。

        必须连队列一起重建，而不是只清 ``block.hash``：替换策略内部可能持有堆和
        索引表，只清 block 字段会留下按旧元数据排序的 stale entry。

        不触碰 GPU 上的 KV payload——被清掉的只是「这份内容还能不能被前缀命中」
        这一主机侧事实，下次分配到该块时照常覆盖。
        """
        assert not self.used_block_ids, (
            f"reset_prefix_cache 只能在所有序列结束后调用，当前仍有 {len(self.used_block_ids)} 个在用块"
        )
        if self.constraint is not None:
            self.constraint.reset()
        self.hash_to_block_id.clear()
        for block in self.blocks:
            block.hash = -1
            block.token_ids = []
            block.num_hashed_tokens = 0
            block.last_accessed = 0.0
        self.free_block_ids.reset(block.block_id for block in self.blocks)

    def can_allocate(self, seq: Sequence) -> int:
        """返回可复用的完整前缀块数；物理空间不足时返回 -1。

        尾块可能继续追加 token，因此即使已填满也不参与跨序列前缀共享。

        **本方法对替换策略没有副作用**，可以安全重试。策略的学习点只有 ``allocate`` /
        ``may_append`` 里真实取块的那一次（``pop_victim`` 带上待写内容的身份），与作者
        的 allocator 接线一致。历史上这里会就地上报 ``on_lookup_miss``，但容量不足时
        调用方会重试，同一次 miss 因此被重复计账；同哈希多副本还会让重试做出方向相反
        的两次学习（缺陷 D1）。
        """
        if not self.enable_prefix_cache:
            return 0 if len(self.free_block_ids) >= seq.num_blocks else -1
        h = -1
        block_hashes: list[int] = []
        for i in range(seq.num_blocks - 1):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id.get(h, -1)
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
                break
            block_hashes.append(h)
        num_cached_blocks = len(block_hashes)
        if self.constraint is not None:
            # 第二种跨步状态的可恢复边界通常严格短于 KV 命中长度，取下确界。夹紧的
            # 理由、两层查找与统计全在约束那边，这里只接受一个更短的块数。
            num_cached_blocks = self.constraint.clamp(seq, block_hashes)
        num_new_blocks = seq.num_blocks
        for i in range(num_cached_blocks):
            if self.hash_to_block_id[block_hashes[i]] in self.used_block_ids:
                num_new_blocks -= 1
        if len(self.free_block_ids) < num_new_blocks:
            return -1
        return num_cached_blocks

    def allocate(self, seq: Sequence, num_cached_blocks: int):
        """为新序列绑定已命中的前缀块，并补齐其余物理块。"""
        assert not seq.block_table
        h = -1
        for i in range(num_cached_blocks):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id[h]
            block = self.blocks[block_id]
            # 单调不减：只往前推时间戳。少了这个判断，一个早到但晚恢复的请求
            # （抢占重跑、慢启动流）会把已被新请求刷新过的块的时间戳往回拨，直接
            # 破坏 LRU 的排序前提。
            block.last_accessed = max(block.last_accessed, seq.cache_access_time)
            if block_id in self.used_block_ids:
                # 作者路径的共享命中不通知空闲块策略；刷新时间戳已保留这次访问，
                # 块最终回池时会以新 recency 参与分区内排序。
                block.ref_count += 1
            else:
                block.ref_count = 1
                self.free_block_ids.remove(block_id)
                self.used_block_ids.add(block_id)
            self.stats.prefix_cached_blocks_reused += 1
            seq.block_table.append(block_id)
        # h 此刻正是第 num_cached_blocks-1 块的哈希，兑现要用它做身份；必须赶在下面
        # 的新块循环继续推进这条链之前调用。
        prefix_usable = self.constraint.bind(seq, h, num_cached_blocks) if self.constraint is not None else True
        # 链继续往下算即可
        for i in range(num_cached_blocks, seq.num_blocks):
            content_hash = self._predicted_hash(seq, i, h)
            if content_hash != -1:
                h = content_hash
            seq.block_table.append(self._allocate_block(seq, content_hash))
        if prefix_usable:
            # 约束报「还不能用」时这里绝不能写 num_cached_tokens。它的含义是「这一段
            # 可以直接跳过前向」，而那份状态可能还在异步恢复的路上，提前写进去等于让
            # 调度器拿一份不存在的状态往下算。兑现由持有那趟传输的一方完成。
            seq.num_cached_tokens = num_cached_blocks * self.block_size

    def deallocate(self, seq: Sequence):
        """释放序列持有的全部引用，但保留可供前缀命中的块内容元数据。"""
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id)
        seq.block_table.clear()
        seq.num_cached_tokens = 0
        # 抢占后整段重新 prefill，保留长度回到全长；eviction_dirty 保守不复位
        seq.num_evicted_tokens = 0

    def release_for_swap(self, seq: Sequence) -> list[tuple[int, bool]]:
        """归还本请求对 KV 页的引用但保留逻辑 cached boundary，供 lossless swap restore 使用。

        换出 D2H 只读 payload，共享前缀块可以照拷，因此这里不要求独占：与 ``deallocate``
        一样只减本请求的一份引用，归零的块进入空闲队列并保留 hash（prefix cache 的 lazy
        invalidation），restore 时若尚未被覆盖可以直接复用而不回传。

        Returns:
            按释放顺序（块表逆序）的 ``(block_id, freed)``；``freed`` 表示引用归零已回池，
            供 ``restore_swap_source_ownership`` 精确回滚。
        """
        released: list[tuple[int, bool]] = []
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            if block.ref_count < 1:
                raise RuntimeError(f"hybrid swap source block {block_id} ref_count={block.ref_count}，所有权已丢失")
            block.ref_count -= 1
            freed = block.ref_count == 0
            if freed:
                self._deallocate_block(block_id)
            released.append((block_id, freed))
        seq.block_table.clear()
        return released

    def restore_swap_source_ownership(self, seq: Sequence, released: list[tuple[int, bool]]) -> None:
        """在 GDN source release 失败时回滚 ``release_for_swap``。

        两者在同一个 scheduler 边界内连续调用，中间没有分配发生，所以块的状态必须与释放
        时刻完全一致：归零的块仍空闲，共享的块仍在用；任何偏离都说明所有权已被改写，
        不能静默接管。
        """
        if seq.block_table:
            raise RuntimeError("hybrid swap source rollback 要求 sequence block table 为空")
        for block_id, freed in released:
            block = self.blocks[block_id]
            if freed:
                if block.ref_count != 0 or block_id in self.used_block_ids:
                    raise RuntimeError(f"hybrid swap source block {block_id} 已被复用，不能回滚")
            elif block.ref_count < 1 or block_id not in self.used_block_ids:
                raise RuntimeError(f"hybrid swap 共享 source block {block_id} 已不在用，不能回滚")
        for block_id, freed in released:
            block = self.blocks[block_id]
            if freed:
                self.free_block_ids.remove(block_id)
                block.ref_count = 1
                self.used_block_ids.add(block_id)
            else:
                block.ref_count += 1
        seq.block_table.extend(block_id for block_id, _ in reversed(released))

    def _swap_chain_hashes(self, seq: Sequence) -> list[int]:
        """checkpoint 里每个块的链式内容哈希；开放尾块与不可注册的序列为 -1。

        与 ``hash_blocks`` 用同一条链从头重算，不另存一份冻结哈希：块内容由 token 序列
        唯一确定，两处的事实源因此不会漂移。
        """
        hashes = [-1] * seq.swap_num_blocks
        if not self.enable_prefix_cache or seq.eviction_dirty:
            return hashes
        h = -1
        for i in range(min(seq.num_cached_tokens // self.block_size, seq.swap_num_blocks)):
            h = self.compute_hash(seq.block(i), h)
            hashes[i] = h
        return hashes

    def plan_swap_restore(self, seq: Sequence) -> list[int]:
        """为 swap restore 找出仍驻留 GPU 的同内容块；``-1`` 表示必须从 host 回传。

        命中条件与 ``can_allocate`` 相同：哈希已注册且块内 token 序列一致——同一个哈希在
        换出后可能已改绑到别的物理块或被新内容覆盖，只查哈希表会拿到错误 KV。命中不要求
        前缀连续：每个块的 payload 独立，链式哈希只用来确定身份。**无副作用**，可重试。
        """
        plan = [-1] * seq.swap_num_blocks
        for i, h in enumerate(self._swap_chain_hashes(seq)):
            if h == -1:
                continue
            block_id = self.hash_to_block_id.get(h, -1)
            if block_id != -1 and self.blocks[block_id].token_ids == seq.block(i):
                plan[i] = block_id
        return plan

    def swap_restore_free_demand(self, plan: list[int]) -> int:
        """执行 ``plan`` 要从空闲队列取走的块数：miss 租新页，空闲中的命中块也要被取出。

        命中但仍在用的共享块只加引用，不占空闲页。调度器据此判断 restore 是否会挤占其它
        请求的 append headroom，不能只数 miss。
        """
        return sum(1 for block_id in plan if block_id == -1 or block_id not in self.used_block_ids)

    def allocate_for_swap_restore(self, seq: Sequence, plan: list[int]) -> list[bool]:
        """按 ``plan_swap_restore`` 的结果绑定命中块、为 miss 租新页；不重置 cached boundary。

        Returns:
            与块表同长的掩码，``True`` 表示该块要从 host checkpoint 回传。
        """
        if seq.block_table:
            raise RuntimeError("restore 前 sequence block table 必须为空")
        if len(plan) != seq.swap_num_blocks:
            raise ValueError(f"restore plan 长度应为 checkpoint 的 {seq.swap_num_blocks}，实际 {len(plan)}")
        if len(self.free_block_ids) < self.swap_restore_free_demand(plan):
            raise RuntimeError("KV blocks 不足，不能开始 hybrid restore")
        h2d = [block_id == -1 for block_id in plan]
        # 先把全部命中块从空闲队列取出并计引用，再为 miss 租页：替换策略挑 victim 时
        # 只看空闲队列，miss 在前、命中在后的 plan 会让它把尚未绑定的命中块当 victim 覆盖。
        for block_id in plan:
            if block_id == -1:
                continue
            block = self.blocks[block_id]
            block.last_accessed = max(block.last_accessed, seq.cache_access_time)
            if block_id in self.used_block_ids:
                block.ref_count += 1
            else:
                block.ref_count = 1
                self.free_block_ids.remove(block_id)
                self.used_block_ids.add(block_id)
            self.stats.swap_restore_reused_blocks += 1
        chain = self._swap_chain_hashes(seq)
        for i, block_id in enumerate(plan):
            if block_id == -1:
                # 租新页时带上待写内容的身份，与 allocate 的新块路径一致，让替换策略学到
                # 同一份信号；hash 本身要等 H2D 落地后由 publish_swap_restore 注册。
                block_id = self._allocate_block(seq, chain[i])
            seq.block_table.append(block_id)
        return h2d

    def publish_swap_restore(self, seq: Sequence) -> None:
        """H2D 落地后把回传的封闭块注册进 prefix cache。

        必须在 restore 完成、请求重新进入 waiting/running 之前调用：``hash_blocks`` 以前一
        块的哈希为链头，未注册的封闭块会让后续块拿到错误身份。传输期间若别的请求已发布
        同内容块，则并入 canonical，与 ``hash_blocks`` 的并发副本处理一致。
        """
        for i, h in enumerate(self._swap_chain_hashes(seq)):
            if h == -1 or self.blocks[seq.block_table[i]].hash != -1:
                continue
            self._register_block(seq, i, h)

    def _register_block(self, seq: Sequence, index: int, content_hash: int) -> None:
        """把块表第 ``index`` 块以 ``content_hash`` 发布；已有同内容 canonical 则合并。"""
        block = self.blocks[seq.block_table[index]]
        token_ids = seq.block(index)
        canonical_id = self.hash_to_block_id.get(content_hash)
        if canonical_id is not None and canonical_id != block.block_id:
            canonical = self.blocks[canonical_id]
            if canonical.token_ids != token_ids:
                raise RuntimeError(
                    f"prefix hash collision: hash={content_hash}, existing_block={canonical_id}, "
                    f"new_block={block.block_id}"
                )
            self._merge_duplicate_block(seq, index, canonical_id)
            return
        block.update(content_hash, token_ids)
        block.num_hashed_tokens = (index + 1) * self.block_size
        self.hash_to_block_id[content_hash] = block.block_id

    def evict(self, seq: Sequence, table_indices: list[int]) -> int:
        """按块表下标整页驱逐，返回真实回收（引用归零）的块数。

        统一驱逐语义（stage4 设计 3.3）：驱逐 = 从本序列块表移除 + 引用计数
        减一；减到 0 才进空闲队列回收显存。共享块（ref_count>1）只解引用，
        缩小本序列注意力读取范围，显存仍由其余引用者持有——回收数与驱逐数
        必须分列统计，调用方据此区分「显存回收」与「带宽削减」两种收益。
        驱逐后哈希链前缀断裂，置 eviction_dirty 让 hash_blocks 整体跳过。
        """
        num_freed = 0
        for i in sorted(table_indices, reverse=True):
            block_id = seq.block_table.pop(i)
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id)
                num_freed += 1
        if table_indices:
            seq.eviction_dirty = True
            # 候选恒为整块（保护规则排除未封闭尾块），驱逐即蒸发整块 token
            seq.num_evicted_tokens += self.block_size * len(table_indices)
        return num_freed

    def _blocks_for(self, num_tokens: int) -> int:
        return (num_tokens + self.block_size - 1) // self.block_size

    def can_append(self, seq: Sequence) -> bool:
        # 以保留长度推导块需求：驱逐后块表紧凑化，真实长度会高估需求
        need = self._blocks_for(seq.retained_tokens) - len(seq.block_table)
        return len(self.free_block_ids) >= max(0, need)

    def may_append(self, seq: Sequence):
        # decode 期新增的都是未封闭尾块，内容还没定，走 hashless 路径（content_hash = -1）。
        # 与作者的 allocate_mutable_block(content_hash=None) 一致：不能为了让策略"有信号"
        # 而伪造身份，那会把一份尚未存在的内容记进 ghost。
        target = self._blocks_for(seq.retained_tokens)
        while len(seq.block_table) < target:
            seq.block_table.append(self._allocate_block(seq))

    def _merge_duplicate_block(self, seq: Sequence, index: int, canonical_id: int) -> None:
        """把本轮重复计算的 block 合并到已发布的同内容物理块。

        同一 scheduler batch 内的相同前缀会在任何一方完成 forward 前都判为 miss，
        因而必须各用一块临时 KV 完成本轮计算。发布时内容已经可用，可以安全改绑到
        先发布的 canonical block，并把临时块作为纯空块归还。若不合并，单个 hash
        会在 T1/T2 中占多份容量，随后还能同时进入 B1/B2，向 ARC 注入方向相反的
        学习信号。
        """
        duplicate_id = seq.block_table[index]
        if duplicate_id == canonical_id:
            return
        duplicate = self.blocks[duplicate_id]
        canonical = self.blocks[canonical_id]
        assert duplicate.ref_count == 1, (
            f"尚未发布的 duplicate block {duplicate_id} 应只有当前序列一个引用，"
            f"实际 ref_count={duplicate.ref_count}"
        )

        duplicate.ref_count = 0
        duplicate.hash = -1
        duplicate.token_ids = []
        duplicate.num_hashed_tokens = 0
        duplicate.last_accessed = 0.0
        self._deallocate_block(duplicate_id)

        if canonical_id in self.used_block_ids:
            canonical.ref_count += 1
        else:
            self.free_block_ids.claim_for_merge(canonical_id)
            canonical.ref_count = 1
            self.used_block_ids.add(canonical_id)
        canonical.last_accessed = max(canonical.last_accessed, seq.cache_access_time)
        seq.block_table[index] = canonical_id

    def block_hash_at(self, seq: Sequence, prefix_tokens: int) -> int:
        """返回覆盖前 ``prefix_tokens`` 个 token 的最后一个块的链式哈希，不可用返回 -1。

        这是一个前缀边界的**内容身份**：只有当该边界正好是一个**已注册**的封闭块末尾
        时，别的请求才能以同一套链式哈希寻址到它。约束侧的检查点复用这套身份，不引入
        第二套内容寻址。必须在 ``hash_blocks`` 之后调用，否则本步刚写满的块还没拿到
        哈希。
        """
        if seq.eviction_dirty or prefix_tokens <= 0 or prefix_tokens % self.block_size:
            return -1
        index = prefix_tokens // self.block_size - 1
        if index >= len(seq.block_table):
            return -1
        return self.blocks[seq.block_table[index]].hash

    def hash_blocks(self, seq: Sequence):
        """注册本轮刚写满的 blocks；同内容并发副本在发布时合并。"""
        if not self.enable_prefix_cache:
            return
        # 驱逐删中间块后哈希链前缀断裂，任何后续注册都会污染前缀缓存。
        if seq.eviction_dirty:
            return
        start = seq.num_cached_tokens // self.block_size
        end = (seq.num_cached_tokens + seq.num_scheduled_tokens) // self.block_size
        if start == end:
            return
        h = self.blocks[seq.block_table[start - 1]].hash if start > 0 else -1
        for i in range(start, end):
            h = self.compute_hash(seq.block(i), h)
            self._register_block(seq, i, h)
