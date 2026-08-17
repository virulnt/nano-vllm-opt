"""ARC 前缀缓存替换策略的算法与生命周期测试（纯 CPU，不起模型）。

覆盖 T1/T2 路由、B1/B2 ghost 记账、``target_t1``（论文的 p）的自适应方向与增量、
ghost 有界、纯空块优先（I3）、``ref_count>0`` 不入队（I2）、物理块覆盖后不继承旧
状态（I4）、``reset`` 清空全部策略状态（I7），以及 scan resistance。

``p`` 的增量按经典 ARC 手算对照，不写成「只要变大就行」：方向对而幅度错的实现
在合成 trace 上照样能出好看的命中率，只有钉住公式才能把它区分出来。
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from myvllm.engine.block_manager import Block, BlockManager
from myvllm.engine.prefix_cache import ArcFreeBlockQueue
from myvllm.engine.sequence import Sequence
from myvllm.sampling_params import SamplingParams

BS = 16


def _blocks(n: int) -> list[Block]:
    return [Block(i) for i in range(n)]


def _queue(n: int) -> tuple[ArcFreeBlockQueue, list[Block]]:
    """全新块池：n 个 hash == -1 的纯空块。"""
    blocks = _blocks(n)
    return ArcFreeBlockQueue(blocks), blocks


def _fill(queue: ArcFreeBlockQueue, blocks: list[Block], hashes: list[int]) -> list[int]:
    """把纯空块逐个取出、写上内容、再放回池子，返回分配到的 block_id。

    复刻引擎的真实顺序：``pop_victim`` → 写 hash（``hash_blocks``）→
    ``ref_count`` 归零后 ``append``。
    """
    ids = []
    for h in hashes:
        block_id = queue.pop_victim()
        blocks[block_id].hash = h
        queue.append(block_id)
        ids.append(block_id)
    return ids


def _recycle(queue: ArcFreeBlockQueue, blocks: list[Block], h: int) -> int:
    """引擎的一次完整分配周期：淘汰一个 victim，写入内容 ``h``，用完归还。

    池子大小保持不变，因此可以连续调用而不会耗尽——这正是运行期的稳态。
    """
    block_id = queue.pop_victim()
    blocks[block_id].hash = h
    queue.append(block_id)
    return block_id


# --- T1 / T2 路由 --------------------------------------------------------------


def test_first_cached_block_goes_to_t1():
    queue, blocks = _queue(4)
    _fill(queue, blocks, [101])
    assert queue.stats()["t1_size"] == 1
    assert queue.stats()["t2_size"] == 0


def test_prefix_hit_promotes_the_block_to_t2_on_return():
    """命中复活 → ref_count>0 → 释放回池，此时才落 T2。"""
    queue, blocks = _queue(4)
    (block_id,) = _fill(queue, blocks, [101])

    queue.remove(block_id)  # 前缀命中，块离开空闲池
    assert queue.stats()["t1_size"] == 0, "复活的块必须原子离开队列"
    queue.append(block_id)  # 请求结束，ref_count 归零

    assert queue.stats()["t2_size"] == 1
    assert queue.stats()["t1_size"] == 0


def test_touch_on_a_shared_in_use_block_also_promotes_to_t2():
    """命中一个 ref_count>0 的块不经过队列，只能靠 touch() 记账。"""
    queue, blocks = _queue(4)
    (block_id,) = _fill(queue, blocks, [101])
    queue.remove(block_id)  # 第一个请求持有它

    queue.touch(block_id)  # 第二个请求共享命中同一块
    queue.append(block_id)
    assert queue.stats()["t2_size"] == 1


# --- ghost 记账与 p 自适应 ------------------------------------------------------


def test_t1_victim_hash_goes_to_b1_and_t2_victim_hash_goes_to_b2():
    queue, blocks = _queue(2)
    a, b = _fill(queue, blocks, [101, 202])
    # b 证明过复用 → 回来时进 T2；a 留在 T1
    queue.remove(b)
    queue.append(b)
    assert (queue.stats()["t1_size"], queue.stats()["t2_size"]) == (1, 1)

    # target_t1 = 0 且 |T1| = 1 >= 0 → 先淘汰 T1
    assert queue.pop_victim() == a
    assert list(queue._b1) == [101] and list(queue._b2) == []
    # T1 空了，转而淘汰 T2
    assert queue.pop_victim() == b
    assert list(queue._b2) == [202]


def test_b1_ghost_hit_raises_target_t1_by_the_arc_delta():
    """B1 命中 → p += max(1, |B2|/|B1|)，且块路由到 T2。

    先把大部分块推进 T2 再造 ghost：``|T1| + |B1| <= c`` 意味着 T1 占满时 B1 只能
    是空的，ghost 根本留不住（这正是 ``_trim_ghosts`` 的界在起作用）。
    """
    queue, blocks = _queue(8)
    ids = _fill(queue, blocks, list(range(101, 109)))
    for block_id in ids[:6]:  # 6 块证明过复用 → T2；T1 只剩 2 块，B1 因此有空间
        queue.remove(block_id)
        queue.append(block_id)
    assert (queue.stats()["t1_size"], queue.stats()["t2_size"]) == (2, 6)
    assert queue.target_t1 == 0.0

    _recycle(queue, blocks, 901)  # 淘汰 T1 的 LRU 端（内容 107）→ B1
    assert list(queue._b1) == [107]

    # 内容 107 被重算并写进某个物理块，用完归还 → 此时才发现它在 B1 里。
    # 本次淘汰先把 108 也送进 B1，因此命中时 |B1| = 2。
    _recycle(queue, blocks, 107)

    # delta = max(1, |B2| / |B1|) = max(1, 0 / 2) = 1
    assert queue.target_t1 == pytest.approx(1.0)
    assert queue.stats()["b1_ghost_hits"] == 1
    assert queue.stats()["t2_size"] == 7, "ghost 命中的内容值得长期保留，进 T2"
    assert 107 not in queue._b1, "命中后必须把 key 移出 ghost"


def test_b2_ghost_hit_lowers_target_t1_by_the_arc_delta():
    """B2 命中 → p -= max(1, |B1|/|B2|)，说明重复热点保护不够。"""
    queue, blocks = _queue(2)
    ids = _fill(queue, blocks, [101, 202])
    for block_id in ids:  # 两块都证明过复用 → 都进 T2，T1 清空
        queue.remove(block_id)
        queue.append(block_id)
    assert (queue.stats()["t1_size"], queue.stats()["t2_size"]) == (0, 2)

    _recycle(queue, blocks, 303)  # T1 空 → 淘汰 T2 的 LRU 端，101 → B2
    assert list(queue._b2) == [101]
    _recycle(queue, blocks, 404)  # 现在 T1 有块，淘汰 303 → B1
    assert list(queue._b1) == [303]

    # 从一个非零起点出发，才能观察到真实降幅而不是被 0 下界吃掉
    queue.target_t1 = 5.0
    _recycle(queue, blocks, 101)  # 101 在 B2 里

    # delta = max(1, |B1| / |B2|)，命中时 |B1| 与 |B2| 都为 1
    assert queue.target_t1 == pytest.approx(4.0)
    assert queue.stats()["b2_ghost_hits"] == 1
    assert 101 not in queue._b2


def test_target_t1_is_clamped_to_capacity_and_zero():
    queue, _ = _queue(4)
    queue.target_t1 = 0.0
    queue._b2.update(dict.fromkeys(range(1000, 1000 + 50)))
    queue._b1[101] = None
    queue._adapt(grow=True)  # delta = 50 / 1
    assert queue.target_t1 == 4.0, "上界是 capacity（物理块总数）"

    queue._b1.clear()
    queue._b1.update(dict.fromkeys(range(2000, 2000 + 50)))
    queue._b2 = type(queue._b2)({202: None})
    queue._adapt(grow=False)
    assert queue.target_t1 == 0.0, "下界是 0"


def test_adapt_does_not_divide_by_zero_on_an_empty_ghost_list():
    queue, _ = _queue(4)
    queue._b1.clear()
    queue._b2.clear()
    queue._adapt(grow=True)
    queue._adapt(grow=False)
    assert queue.target_t1 == 0.0


def test_ghost_lists_obey_the_paper_bounds_not_a_flat_per_list_cap():
    """FAST'03 的两条界：``|T1| + |B1| <= c`` 且 ``|L1| + |L2| <= 2c``。

    **不是**「B1、B2 各自裁到 c」。后者会让 B1 在 |T1| 很小时留住 c 条陈旧 hash，
    持续触发 B1 命中并把 target_t1 单向推高（实测差异见 ``_trim_ghosts``），
    因此这里必须钉住紧的那条界，光断言 ``<= c`` 抓不到这个回归。
    """
    capacity = 8
    queue, blocks = _queue(capacity)
    for h in range(100, 200):
        _recycle(queue, blocks, h)
        stats = queue.stats()
        assert stats["t1_size"] + stats["b1_size"] <= capacity, stats
        assert stats["t1_size"] + stats["b1_size"] + stats["t2_size"] + stats["b2_size"] <= 2 * capacity, stats


# --- 与基类不变式的交互 ---------------------------------------------------------


def test_uncached_blocks_are_always_taken_before_any_cached_block():
    """I3：纯空块零代价，必须先用光才允许真正的 prefix 淘汰。"""
    queue, blocks = _queue(4)
    cached = _fill(queue, blocks, [101])  # 块 0 带内容回到池子
    taken = [queue.pop_victim() for _ in range(3)]
    assert cached[0] not in taken, f"缓存块 {cached[0]} 在纯空块耗尽前就被取走"
    assert queue.pop_victim() == cached[0]


def test_len_matches_free_blocks_on_every_path():
    """I1：len(queue) 必须恒等于可被取走的物理块数。"""
    queue, blocks = _queue(6)
    assert len(queue) == 6
    ids = _fill(queue, blocks, [101, 202, 303])
    assert len(queue) == 6

    queue.remove(ids[0])
    assert len(queue) == 5 and ids[0] not in queue
    queue.pop_victim()
    assert len(queue) == 4
    queue.append(ids[0])
    assert len(queue) == 5 and ids[0] in queue
    queue.reset(block.block_id for block in blocks)
    assert len(queue) == 6


def test_reset_clears_t1_t2_ghosts_and_p():
    """I7：只清 block 字段不够，策略内部状态必须一起重建。"""
    queue, blocks = _queue(4)
    ids = _fill(queue, blocks, [101, 202])
    queue.remove(ids[0])
    queue.append(ids[0])
    queue.pop_victim()
    queue.target_t1 = 3.0

    for block in blocks:
        block.hash = -1
    queue.reset(block.block_id for block in blocks)

    stats = queue.stats()
    assert (stats["t1_size"], stats["t2_size"], stats["b1_size"], stats["b2_size"]) == (0, 0, 0, 0)
    assert stats["target_t1"] == 0.0
    assert queue._reused == set()


def test_overwritten_block_does_not_inherit_its_reuse_history():
    """I4：物理块被新内容覆盖后，旧的 T2 归属与 touched 标记一律不继承。"""
    queue, blocks = _queue(2)
    a, b = _fill(queue, blocks, [101, 202])
    queue.remove(a)
    queue.append(a)  # a 进 T2
    assert (queue.stats()["t1_size"], queue.stats()["t2_size"]) == (1, 1)

    # 先掏空 T1，再把 a 从 T2 里淘汰出来（不归还，模拟它被一条长请求占住）
    assert queue.pop_victim() == b
    assert queue.pop_victim() == a
    blocks[a].hash = 999  # 从未出现过的新内容
    queue.append(a)

    assert a not in queue._t2, "被覆盖的块不得凭旧历史直接进 T2"
    assert a in queue._t1
    assert a not in queue._reused


# --- scan resistance -----------------------------------------------------------


def test_hot_block_in_t2_survives_a_flood_of_one_shot_blocks():
    """ARC 的核心卖点：一次性流量冲刷 T1 时，T2 里的热块必须存活。

    对照组是 LRU：热块的时间戳早于冲刷流，会被先删。这里只断言 ARC 侧的行为，
    LRU 的对照在 `test_prefix_evictor.py` 与 benchmark 层。
    """
    capacity = 8
    queue, blocks = _queue(capacity)
    (hot,) = _fill(queue, blocks, [777])
    queue.remove(hot)
    queue.append(hot)  # hot 证明过复用 → T2

    # 冲刷：反复分配一次性内容，每块只用一次
    for h in range(1000, 1000 + 200):
        block_id = queue.pop_victim()
        assert block_id != hot, f"热块在第 {h - 1000} 次冲刷时就被淘汰"
        blocks[block_id].hash = h
        queue.append(block_id)

    assert hot in queue._t2
    assert blocks[hot].hash == 777, "热块内容未被覆盖"


# --- 经 BlockManager 的端到端 ---------------------------------------------------


def _seq(tokens, access_time=100.0):
    Sequence.block_size = BS
    seq = Sequence(list(tokens), SamplingParams(temperature=1.0, ignore_eos=True))
    seq.cache_access_time = access_time
    return seq


def _prefill(bm: BlockManager, seq: Sequence) -> int:
    num_cached = bm.can_allocate(seq)
    assert num_cached >= 0
    bm.allocate(seq, num_cached)
    seq.num_scheduled_tokens = seq.num_tokens - seq.num_cached_tokens
    bm.hash_blocks(seq)
    seq.num_cached_tokens = seq.num_tokens
    seq.num_scheduled_tokens = 0
    return num_cached


def test_referenced_blocks_are_never_victim_candidates():
    """I2：在用块不在池子里，任何 victim 选择都碰不到它。"""
    bm = BlockManager(16, BS, "arc")
    holder = _seq(range(4 * BS))
    _prefill(bm, holder)
    held = set(holder.block_table)

    taken = {bm._allocate_block(_seq(range(BS), access_time=200.0)) for _ in range(len(bm.free_block_ids))}
    assert taken & held == set(), f"在用块 {taken & held} 被选为 victim"


def test_shared_hit_on_an_in_use_block_reaches_touch_through_block_manager():
    """共享命中的 touch 接线必须端到端可证。

    队列层的 ``touch()`` 单测不覆盖「``BlockManager.allocate()`` 到底有没有调它」。
    命中一个 ``ref_count > 0`` 的块不经过空闲队列，接线一断就是**静默**退化成
    「共享命中完全不可见」，命中率照常好看，只有 T1/T2 归属会错。
    """
    bm = BlockManager(16, BS, "arc")
    queue = bm.free_block_ids
    shared = list(range(4 * BS))

    holder = _seq(shared, access_time=10.0)
    _prefill(bm, holder)  # holder 一直持有这些块，它们不在空闲池里
    assert not (set(holder.block_table) & set(queue._t1) | set(holder.block_table) & set(queue._t2))

    follower = _seq(shared + [777], access_time=20.0)
    num_cached = bm.can_allocate(follower)
    assert num_cached > 0, "应命中 holder 仍在用的前缀"
    bm.allocate(follower, num_cached)
    hit_blocks = follower.block_table[:num_cached]
    assert all(bm.blocks[bid].ref_count > 1 for bid in hit_blocks), "这一条测的就是共享命中"
    assert set(hit_blocks) <= queue._reused, "共享命中未传达给策略：touch 接线断了"

    bm.deallocate(holder)
    bm.deallocate(follower)
    assert set(hit_blocks) <= set(queue._t2), "证明过复用的块回池后必须落 T2"


def test_block_manager_arc_end_to_end_prefers_evicting_one_shot_content():
    """经引擎路径验证：复用过的前缀活过一次性流量的冲刷。"""
    bm = BlockManager(12, BS, "arc")
    shared = list(range(4 * BS))

    donor = _seq(shared, access_time=10.0)
    _prefill(bm, donor)
    bm.deallocate(donor)
    # 复用一次，让这段前缀进入 T2
    reader = _seq(shared + [90_000], access_time=20.0)
    assert _prefill(bm, reader) > 0
    bm.deallocate(reader)

    # 一次性流量：每条内容各不相同，写完即释放
    for i in range(30):
        one_shot = _seq([500_000 + i * 1000 + j for j in range(3 * BS)], access_time=30.0 + i)
        _prefill(bm, one_shot)
        bm.deallocate(one_shot)

    survivor = _seq(shared + [91_000], access_time=200.0)
    assert bm.can_allocate(survivor) > 0, "被复用过的前缀应活过一次性流量冲刷"


def test_arc_reaches_the_engine_through_config_and_scheduler():
    from myvllm.engine.scheduler import Scheduler

    Sequence.block_size = BS
    cfg = SimpleNamespace(
        max_num_seqs=8,
        max_num_batched_tokens=1024,
        eos=-1,
        kvcache_block_size=BS,
        num_kvcache_blocks=16,
        prefix_cache_eviction_policy="arc",
    )
    scheduler = Scheduler(cfg)
    assert scheduler.block_manager.free_block_ids.stats()["policy"] == "arc"
