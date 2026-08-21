from dataclasses import dataclass

import numpy as np
import xxhash

from myvllm.engine.hybrid_prefix import HostCheckpointIndex, HybridStateIndex, match_checkpoint_prefix
from myvllm.engine.prefix_cache import FreeBlockQueue, make_free_block_queue
from myvllm.engine.sequence import Sequence


@dataclass
class BlockManagerStats:
    """Level 1 Prefix Cache replacement 的分配结果统计。"""

    prefix_cached_blocks_reused: int = 0
    prefix_cached_blocks_overwritten: int = 0
    pure_free_blocks_allocated: int = 0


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
        hybrid_state_index: HybridStateIndex | None = None,
        hybrid_host_index: HostCheckpointIndex | None = None,
        hybrid_host_lookup: bool = True,
    ):
        self.block_size = block_size
        self.enable_prefix_cache = enable_prefix_cache
        # 非 None 表示模型含 linear_attention 层：KV 前缀命中还要被 GDN 检查点边界
        # 二次夹紧（见 can_allocate）。纯 attention 模型恒为 None，路径不变。
        self.hybrid_state_index = hybrid_state_index
        # CPU 检查点层；None 表示关闭，此时两层查找退化成与原来逐字一致的 GPU 查找。
        # **持有它就要负责在 reset_prefix_cache 里清空它**，与 hybrid_state_index 同理。
        self.hybrid_host_index = hybrid_host_index
        # 查找是否看得见 CPU 层。False 是测量对照（照常 capture、不回填），**只影响
        # 可见性，不影响所有权**——目录仍然由这里 reset。
        self.hybrid_host_lookup = hybrid_host_lookup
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
        """GDN 检查点里已无对应 KV 前缀的槽位数下界；未启用 hybrid 目录时为 0。

        两侧的淘汰独立，只有同时持有 ``hash_to_block_id`` 与目录的这里能算。语义与
        下界的成因见 ``HybridStateIndex.orphan_slots``。
        """
        if self.hybrid_state_index is None:
            return 0
        return self.hybrid_state_index.orphan_slots(self.hash_to_block_id)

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
        if self.hybrid_state_index is not None:
            self.hybrid_state_index.reset()
        if self.hybrid_host_index is not None:
            self.hybrid_host_index.reset()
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
        if self.hybrid_state_index is not None:
            # 记录 KV 前缀命中边界。链式哈希在上面的循环里停止匹配可能因为真分叉、
            # 该块已被淘汰或从未播种，三者在这里分辨不出来，所以它是 **KV 命中边界**
            # 而不是内容分叉点（命名同此）。作为检查点位置三种原因都成立：这一段
            # 接下来由本请求自己 prefill 并注册，前向后该位置必有完整 KV 前缀。
            # 这是对 seq 的**幂等**写入，不是替换策略的学习信号：容量不足时调用方会
            # 重试 can_allocate，重复写同一个值无副作用，因此不会重蹈 on_lookup_miss
            # 被重复计账的缺陷 D1。
            seq.hybrid_state_kv_frontier_tokens = num_cached_blocks * self.block_size if num_cached_blocks else -1
            # GDN recurrent state 不能从序列中途起算：跳过的 token 必须有一份覆盖到
            # 该位置的 state 快照，否则 linear-attention 层拿不到历史。因此可复用
            # 前缀是「KV 全命中」与「末尾正好是检查点边界」的下确界，通常严格短于
            # 纯 attention 模型的命中长度。两层里取最深的那个合法边界，同深度优先 GPU。
            host_index = self.hybrid_host_index if self.hybrid_host_lookup else None
            match = match_checkpoint_prefix(block_hashes, self.hybrid_state_index, host_index)
            # 对 seq 的**幂等**写入，与上面的 frontier 同理：容量不足时调用方会重试。
            seq.hybrid_prefix_tier = match.tier
            num_cached_blocks = match.num_blocks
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
                # 命中一个仍在用的共享块：不经过空闲队列，但「又有请求复用了它」
                # 同样是复用信号，必须显式告知策略，否则全部共享命中都不可见。
                self.free_block_ids.touch(block_id)
                block.ref_count += 1
            else:
                block.ref_count = 1
                self.free_block_ids.remove(block_id)
                self.used_block_ids.add(block_id)
            self.stats.prefix_cached_blocks_reused += 1
            seq.block_table.append(block_id)
        if self.hybrid_state_index is not None:
            # 前缀边界位置即 KV 侧命中长度；与 num_cached_blocks 之差是被稀疏保留夹掉的部分。
            frontier = seq.hybrid_state_kv_frontier_tokens
            kv_hit_blocks = frontier // self.block_size if frontier > 0 else 0
            self.hybrid_state_index.record_allocation(kv_hit_blocks, num_cached_blocks)
        if self.hybrid_host_index is not None and self.hybrid_host_lookup:
            # probes/hits 记在真正分配的这一次，不记在 match 里：can_allocate 会随容量
            # 重试被反复调用，放在查找侧会重复计账（与 on_lookup_miss 的缺陷 D1 同源）。
            self.hybrid_host_index.stats.probes += 1
            if seq.hybrid_prefix_tier == "host":
                self.hybrid_host_index.stats.hits += 1
        if self.hybrid_state_index is not None and num_cached_blocks > 0:
            # h 是第 num_cached_blocks-1 块的哈希，而 can_allocate 已保证该块正好落在
            # 检查点边界上，所以这次 acquire 必定命中。两次调用之间没有任何淘汰时机
            # （reserve 只在本轮全部 allocate 之后进行），命中不了说明目录被并发改动。
            if seq.hybrid_prefix_tier == "host":
                handle = self.hybrid_host_index.acquire(h)
                if handle is None:
                    raise RuntimeError(f"seq {seq.seq_id} 的 CPU 检查点在 allocate 前消失，前缀命中不可兑现")
                seq.hybrid_prefix_handle = handle
            else:
                slot = self.hybrid_state_index.acquire(h)
                if slot == -1:
                    raise RuntimeError(f"seq {seq.seq_id} 的 GDN 检查点在 allocate 前消失，前缀命中不可兑现")
                seq.hybrid_state_load_slot = slot
        # h 此刻正是第 num_cached_blocks-1 块的哈希，链继续往下算即可
        for i in range(num_cached_blocks, seq.num_blocks):
            content_hash = self._predicted_hash(seq, i, h)
            if content_hash != -1:
                h = content_hash
            seq.block_table.append(self._allocate_block(seq, content_hash))
        if seq.hybrid_prefix_handle is not None:
            # H2D 还没落地，这一段还不能跳过前向。num_cached_tokens 的含义是「可以直接
            # 跳过」，提前写进去等于让调度器拿一份不存在的 state 往下算。
            seq.hybrid_prefix_pending_tokens = num_cached_blocks * self.block_size
        else:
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

    def release_for_swap(self, seq: Sequence) -> list[int]:
        """归还独占物理页但保留逻辑 cached boundary，供 lossless swap restore 使用。"""
        block_ids = list(seq.block_table)
        invalid = [block_id for block_id in block_ids if self.blocks[block_id].ref_count != 1]
        if invalid:
            block_id = invalid[0]
            raise RuntimeError(
                f"hybrid swap 要求独占 KV block，block {block_id} ref_count={self.blocks[block_id].ref_count}"
            )
        for block_id in reversed(block_ids):
            self.blocks[block_id].ref_count = 0
            self._deallocate_block(block_id)
        seq.block_table.clear()
        return block_ids

    def restore_swap_source_ownership(self, seq: Sequence, block_ids: list[int]) -> None:
        """在 GDN source release 失败时回滚尚未被重新分配的 KV ownership。"""
        if seq.block_table:
            raise RuntimeError("hybrid swap source rollback 要求 sequence block table 为空")
        for block_id in block_ids:
            block = self.blocks[block_id]
            if block.ref_count != 0 or block_id in self.used_block_ids:
                raise RuntimeError(f"hybrid swap source block {block_id} 已被复用，不能回滚")
        for block_id in block_ids:
            self.free_block_ids.remove(block_id)
            self.blocks[block_id].ref_count = 1
            self.used_block_ids.add(block_id)
        seq.block_table.extend(block_ids)

    def allocate_for_swap_restore(self, seq: Sequence, num_blocks: int) -> list[int]:
        """为完整 checkpoint 租新页且不重置其 cached-token boundary。"""
        if self.enable_prefix_cache:
            raise RuntimeError("hybrid swap restore 要求 prefix cache 关闭")
        if seq.block_table:
            raise RuntimeError("restore 前 sequence block table 必须为空")
        if num_blocks != seq.swap_num_blocks:
            raise ValueError(f"restore block 数应为 checkpoint 的 {seq.swap_num_blocks}，实际 {num_blocks}")
        if len(self.free_block_ids) < num_blocks:
            raise RuntimeError("KV blocks 不足，不能开始 hybrid restore")
        for _ in range(num_blocks):
            seq.block_table.append(self._allocate_block(seq))
        return list(seq.block_table)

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

    def hybrid_checkpoint_hash(self, seq: Sequence, prefix_tokens: int) -> int:
        """返回覆盖前 ``prefix_tokens`` 个 token 的最后一个块的链式哈希，不可用返回 -1。

        这是 GDN 检查点的身份：只有当该边界正好是一个**已注册**的封闭块末尾时，
        检查点才能被别的请求以同一套链式哈希寻址到。必须在 ``hash_blocks`` 之后调用，
        否则本步刚写满的块还没拿到哈希。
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
            block = self.blocks[seq.block_table[i]]
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            canonical_id = self.hash_to_block_id.get(h)
            if canonical_id is not None and canonical_id != block.block_id:
                canonical = self.blocks[canonical_id]
                if canonical.token_ids != token_ids:
                    raise RuntimeError(
                        f"prefix hash collision: hash={h}, existing_block={canonical_id}, "
                        f"new_block={block.block_id}"
                    )
                self._merge_duplicate_block(seq, i, canonical_id)
                continue
            block.update(h, token_ids)
            block.num_hashed_tokens = (i + 1) * self.block_size
            self.hash_to_block_id[h] = block.block_id
