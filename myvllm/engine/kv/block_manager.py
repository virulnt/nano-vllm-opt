from dataclasses import dataclass
from typing import Protocol

import numpy as np
import xxhash

from myvllm.engine.kv.prefix_cache import FreeBlockQueue, make_free_block_queue
from myvllm.engine.sequence import Sequence


class PrefixConstraint(Protocol):
    """将 KV 命中限制到其他跨步状态可恢复的共同边界。"""

    def clamp(self, seq: Sequence, block_hashes: list[int]) -> int:
        """返回真正可复用的前缀块数。"""
        ...

    def bind(self, seq: Sequence, content_hash: int, num_blocks: int) -> bool:
        """兑现命中；返回是否可立即跳过前向。"""
        ...

    def reset(self) -> None: ...

    def orphan_slots(self, live_block_hashes) -> int: ...


@dataclass
class BlockManagerStats:
    """Prefix Cache 分配统计。"""

    prefix_cached_blocks_reused: int = 0
    prefix_cached_blocks_overwritten: int = 0
    pure_free_blocks_allocated: int = 0
    swap_restore_reused_blocks: int = 0


class Block:
    """物理 KV block 的主机侧元数据。"""

    def __init__(self, block_id):
        self.block_id = block_id
        self.ref_count = 0
        self.hash = -1
        self.token_ids = []
        self.last_accessed: float = 0.0
        self.num_hashed_tokens: int = 0

    def update(self, hash: int, token_ids: list[int]):
        self.hash = hash
        self.token_ids = token_ids

    def reset(self):
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []
        self.last_accessed = 0.0
        self.num_hashed_tokens = 0


class BlockManager:
    """管理物理 KV blocks、前缀共享和序列引用。"""

    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        policy: str = "lru",
        enable_prefix_cache: bool = True,
        constraint: PrefixConstraint | None = None,
    ):
        self.block_size = block_size
        self.enable_prefix_cache = enable_prefix_cache
        self.constraint = constraint
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        self.hash_to_block_id: dict[int, int] = {}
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
        """返回 constraint 中已失去对应 KV 前缀的槽位数。"""
        if self.constraint is None:
            return 0
        return self.constraint.orphan_slots(self.hash_to_block_id)

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        """计算链式块哈希。"""
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()

    def _predicted_hash(self, seq: Sequence, index: int, prefix: int) -> int:
        """预测待写块的内容哈希；不可注册时返回 -1。"""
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
        """清空 Prefix Cache 与 replacement policy 状态。"""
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

        # policy 可能持有独立索引，必须整体 reset。
        self.free_block_ids.reset(block.block_id for block in self.blocks)

    def can_allocate(self, seq: Sequence, reserve: int = 0) -> int:
        """返回可复用前缀块数；分配后剩余空闲块少于 ``reserve`` 时返回 -1。

        ``reserve`` 是调用方为其它请求增长预留的块数（策略在 Scheduler），本方法只做容量判断。
        """
        num_cached_blocks, num_new_blocks = self.allocation_plan(seq)
        if len(self.free_block_ids) < num_new_blocks + reserve:
            return -1
        return num_cached_blocks

    def allocation_plan(self, seq: Sequence) -> tuple[int, int]:
        """返回 ``(可复用前缀块数, 需从空闲池取的块数)``，不判断容量。

        前缀哈希要逐块重算整条 prompt；调用方需要按多个余量判断同一请求时，应只调用一次
        再自行比较，而不是反复调 ``can_allocate``。
        """
        if not self.enable_prefix_cache:
            return 0, seq.num_blocks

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
            num_cached_blocks = self.constraint.clamp(seq, block_hashes)

        num_new_blocks = seq.num_blocks
        for i in range(num_cached_blocks):
            if self.hash_to_block_id[block_hashes[i]] in self.used_block_ids:
                num_new_blocks -= 1
        return num_cached_blocks, num_new_blocks

    def allocate(self, seq: Sequence, num_cached_blocks: int):
        """绑定命中前缀并分配剩余 KV blocks。"""
        assert not seq.block_table
        h = -1

        for i in range(num_cached_blocks):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id[h]
            block = self.blocks[block_id]

            # 同一内容的访问时间只能向前推进。
            block.last_accessed = max(block.last_accessed, seq.cache_access_time)
            if block_id in self.used_block_ids:
                block.ref_count += 1
                self.free_block_ids.touch(block_id)
            else:
                block.ref_count = 1
                self.free_block_ids.remove(block_id)
                self.used_block_ids.add(block_id)

            self.stats.prefix_cached_blocks_reused += 1
            seq.block_table.append(block_id)

        prefix_usable = self.constraint.bind(seq, h, num_cached_blocks) if self.constraint is not None else True

        for i in range(num_cached_blocks, seq.num_blocks):
            content_hash = self._predicted_hash(seq, i, h)
            if content_hash != -1:
                h = content_hash
            seq.block_table.append(self._allocate_block(seq, content_hash))

        # Host state 尚在恢复时不能提前推进 cached boundary。
        if prefix_usable:
            seq.num_cached_tokens = num_cached_blocks * self.block_size

    def deallocate(self, seq: Sequence):
        """释放序列引用，保留可继续命中的 block 内容。"""
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id)

        seq.block_table.clear()
        seq.num_cached_tokens = 0
        seq.num_evicted_tokens = 0

    def release_for_swap(self, seq: Sequence) -> list[tuple[int, bool]]:
        """释放 swap source 的 KV 引用，并返回可回滚记录。"""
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

    def restore_swap_source_ownership(
        self,
        seq: Sequence,
        released: list[tuple[int, bool]],
    ) -> None:
        """回滚 `release_for_swap` 的 KV ownership。"""
        if seq.block_table:
            raise RuntimeError("hybrid swap source rollback 要求 sequence block table 为空")

        # 回滚前必须确认 ownership 未被改写。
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
                # 回滚只恢复所有权，不是内容访问。
                self.free_block_ids.claim(block_id)
                block.ref_count = 1
                self.used_block_ids.add(block_id)
            else:
                block.ref_count += 1

        seq.block_table.extend(block_id for block_id, _ in reversed(released))

    def _swap_chain_hashes(self, seq: Sequence) -> list[int]:
        """返回 swap checkpoint 中可注册块的链式哈希。

        结果按 generation 缓存在 ``seq.swap_chain_hashes``：换出期间 token_ids、
        num_cached_tokens 与 eviction_dirty 都不再变化（swapped 请求不参与调度与驱逐），
        prefix cache 开关是静态配置。缓存的只是身份，GPU 是否仍驻留由调用方每次重查。
        """
        if seq.swap_chain_hashes is None:
            seq.swap_chain_hashes = self._compute_swap_chain_hashes(seq)
        return seq.swap_chain_hashes

    def _compute_swap_chain_hashes(self, seq: Sequence) -> list[int]:
        hashes = [-1] * seq.swap_num_blocks
        if not self.enable_prefix_cache or seq.eviction_dirty:
            return hashes

        h = -1
        limit = min(
            seq.num_cached_tokens // self.block_size,
            seq.swap_num_blocks,
        )
        for i in range(limit):
            h = self.compute_hash(seq.block(i), h)
            hashes[i] = h
        return hashes

    def plan_swap_restore(self, seq: Sequence) -> list[int]:
        """查找仍驻留 GPU 的同内容块；-1 表示需要 H2D。"""
        plan = [-1] * seq.swap_num_blocks
        for i, h in enumerate(self._swap_chain_hashes(seq)):
            if h == -1:
                continue

            block_id = self.hash_to_block_id.get(h, -1)
            if block_id != -1 and self.blocks[block_id].token_ids == seq.block(i):
                plan[i] = block_id
        return plan

    def swap_restore_free_demand(self, plan: list[int]) -> int:
        """返回 restore 需要从空闲池取出的 block 数。"""
        return sum(1 for block_id in plan if block_id == -1 or block_id not in self.used_block_ids)

    def allocate_for_swap_restore(
        self,
        seq: Sequence,
        plan: list[int],
    ) -> list[bool]:
        """按 restore plan 绑定命中块并为 miss 分配新块。"""
        if seq.block_table:
            raise RuntimeError("restore 前 sequence block table 必须为空")
        if len(plan) != seq.swap_num_blocks:
            raise ValueError(f"restore plan 长度应为 checkpoint 的 {seq.swap_num_blocks}，实际 {len(plan)}")
        if len(self.free_block_ids) < self.swap_restore_free_demand(plan):
            raise RuntimeError("KV blocks 不足，不能开始 hybrid restore")

        h2d = [block_id == -1 for block_id in plan]

        # 先 claim 命中块，避免后续 miss 分配把它们选成 victim。
        for block_id in plan:
            if block_id == -1:
                continue

            block = self.blocks[block_id]
            block.last_accessed = max(block.last_accessed, seq.cache_access_time)
            if block_id in self.used_block_ids:
                block.ref_count += 1
                self.free_block_ids.touch(block_id)
            else:
                block.ref_count = 1
                self.free_block_ids.remove(block_id)
                self.used_block_ids.add(block_id)

            self.stats.swap_restore_reused_blocks += 1

        chain = self._swap_chain_hashes(seq)
        for i, block_id in enumerate(plan):
            if block_id == -1:
                block_id = self._allocate_block(seq, chain[i])
            seq.block_table.append(block_id)

        return h2d

    def publish_swap_restore(self, seq: Sequence) -> None:
        """H2D 完成后注册恢复出的封闭 blocks。"""
        for i, h in enumerate(self._swap_chain_hashes(seq)):
            if h == -1 or self.blocks[seq.block_table[i]].hash != -1:
                continue
            self._register_block(seq, i, h)
        seq.swap_chain_hashes = None

    def _register_block(
        self,
        seq: Sequence,
        index: int,
        content_hash: int,
    ) -> None:
        """发布 block；已有 canonical 时合并重复副本。"""
        block = self.blocks[seq.block_table[index]]
        token_ids = seq.block(index)
        canonical_id = self.hash_to_block_id.get(content_hash)

        if canonical_id is not None and canonical_id != block.block_id:
            canonical = self.blocks[canonical_id]
            if canonical.token_ids != token_ids:
                raise RuntimeError(
                    f"prefix hash collision: hash={content_hash}, "
                    f"existing_block={canonical_id}, "
                    f"new_block={block.block_id}"
                )
            self._merge_duplicate_block(seq, index, canonical_id)
            return

        block.update(content_hash, token_ids)
        block.num_hashed_tokens = (index + 1) * self.block_size
        self.hash_to_block_id[content_hash] = block.block_id
        self.free_block_ids.on_register(block.block_id, content_hash)

    def evict(self, seq: Sequence, table_indices: list[int]) -> int:
        """按块表下标驱逐，返回引用归零的真实回收块数。"""
        num_freed = 0

        for i in sorted(table_indices, reverse=True):
            block_id = seq.block_table.pop(i)
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id)
                num_freed += 1

        if table_indices:
            # 中间块驱逐后链式前缀身份失效。
            seq.eviction_dirty = True
            seq.num_evicted_tokens += self.block_size * len(table_indices)

        return num_freed

    def _blocks_for(self, num_tokens: int) -> int:
        return (num_tokens + self.block_size - 1) // self.block_size

    def append_demand(self, seq: Sequence) -> int:
        # 驱逐后按 retained_tokens 计算真实 block 需求。
        return self.demand_after(seq, 0)

    def demand_after(self, seq: Sequence, extra_tokens: int) -> int:
        """本步加其后 ``extra_tokens`` 个 token 需要新领的块数。

        ``retained_tokens`` 已含本步要写入 KV 的 token。decode 新块总是 hashless 新分配
        （见 ``may_append``），不受前缀共享影响，所以这是精确值而非估计。
        """
        return max(0, self._blocks_for(seq.retained_tokens + extra_tokens) - len(seq.block_table))

    def growth_after(self, seq: Sequence, extra_tokens: int) -> int:
        """当前逻辑长度之外再长 ``extra_tokens`` 个 token 要多出的块数（不含已欠的尾块）。"""
        return self._blocks_for(seq.retained_tokens + extra_tokens) - self._blocks_for(seq.retained_tokens)

    def can_append(self, seq: Sequence) -> bool:
        return len(self.free_block_ids) >= self.append_demand(seq)

    def swap_release_estimate(self, seq: Sequence) -> int:
        """估计在途 swap-out 完成后 ``release_for_swap`` 会真正归还的块数。

        只计本请求独占的块；共享前缀块只减引用、不回空闲池。这是调度提示而非
        承诺：完成前若有新请求命中其中某块，实际归还数会变少，调度器下一步按
        真实空闲数重新判断。
        """
        return sum(1 for block_id in seq.block_table if self.blocks[block_id].ref_count == 1)

    def may_append(self, seq: Sequence):
        # decode 新块内容尚未封闭，走 hashless 分配。
        target = self._blocks_for(seq.retained_tokens)
        while len(seq.block_table) < target:
            seq.block_table.append(self._allocate_block(seq))

    def _merge_duplicate_block(
        self,
        seq: Sequence,
        index: int,
        canonical_id: int,
    ) -> None:
        """将并发生成的重复 block 合并到 canonical block。"""
        duplicate_id = seq.block_table[index]
        if duplicate_id == canonical_id:
            return

        duplicate = self.blocks[duplicate_id]
        canonical = self.blocks[canonical_id]
        assert duplicate.ref_count == 1, (
            f"尚未发布的 duplicate block {duplicate_id} 应只有当前序列一个引用，实际 ref_count={duplicate.ref_count}"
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
            self.free_block_ids.claim(canonical_id)
            canonical.ref_count = 1
            self.used_block_ids.add(canonical_id)

        canonical.last_accessed = max(
            canonical.last_accessed,
            seq.cache_access_time,
        )
        seq.block_table[index] = canonical_id

    def preview_block_hash_at(
        self,
        seq: Sequence,
        prefix_tokens: int,
    ) -> int:
        """预览本步将注册的 prefix hash，不写入 block 或 prefix-cache 元数据。

        仅供 GDN ARC 在 reserve 时辨识 incoming checkpoint；正式身份仍须等待
        ``hash_blocks`` 的 canonical 注册结果。
        """
        if (
            seq.eviction_dirty
            or prefix_tokens <= 0
            or prefix_tokens % self.block_size
            or prefix_tokens <= seq.num_cached_tokens
            or prefix_tokens > seq.num_cached_tokens + seq.num_scheduled_tokens
        ):
            return -1

        start = seq.num_cached_tokens // self.block_size
        end = prefix_tokens // self.block_size
        if start > end or end > len(seq.block_table):
            return -1
        h = -1
        if start > 0:
            h = self.blocks[seq.block_table[start - 1]].hash
            if h == -1:
                return -1
        for index in range(start, end):
            block = seq.block(index)
            if len(block) != self.block_size:
                return -1
            h = self.compute_hash(block, h)
        return h

    def block_hash_at(
        self,
        seq: Sequence,
        prefix_tokens: int,
    ) -> int:
        """返回已注册前缀边界的链式哈希；不可用返回 -1。"""
        if seq.eviction_dirty or prefix_tokens <= 0 or prefix_tokens % self.block_size:
            return -1

        index = prefix_tokens // self.block_size - 1
        if index >= len(seq.block_table):
            return -1
        return self.blocks[seq.block_table[index]].hash

    def chain_hashes(self, seq: Sequence, prefix_tokens: int) -> tuple[int, ...]:
        """冻结前缀边界之前各块的链式哈希，供 GDN 检查点淘汰时检查可达性。"""
        return tuple(self.blocks[block_id].hash for block_id in seq.block_table[: prefix_tokens // self.block_size])

    def chain_resident(self, chain: tuple[int, ...]) -> bool:
        """链上每一块是否仍可按哈希命中；任一块失效，该边界的检查点就无法被再次命中。"""
        return bool(chain) and all(h in self.hash_to_block_id for h in chain)

    def hash_blocks(self, seq: Sequence):
        """注册本轮刚写满的 blocks。"""
        if not self.enable_prefix_cache:
            return
        # 中间驱逐会破坏链式前缀身份，禁止继续注册。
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
