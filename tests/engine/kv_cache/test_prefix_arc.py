"""ARC 前缀缓存替换策略的算法与生命周期测试（纯 CPU，不起模型）。

覆盖 T1/T2 路由与 active 分区归属、B1/B2 ghost 记账、``target_t1``（论文的 p）的
自适应方向与增量、ghost 的界、纯空块优先（I3）、``ref_count>0`` 不入队（I2）、
物理块覆盖后不继承旧状态（I4）、``reset`` 清空全部策略状态（I7），以及 scan resistance。

本档实现按论文作者的 ``CustomizedARCEvictor`` 及其 allocator 接线移植，**不是 FAST'03
的直接实现**。逐事件对拍与作者原样参照在 ``test_prefix_arc_reference.py``；这里只钉住
移植后的行为。``p`` 的增量按作者的**整数**公式手算对照，不写成「只要变大就行」：方向对
而幅度错的实现在合成 trace 上照样能出好看的命中率，只有钉住公式才能把它区分出来。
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


def _write(queue: ArcFreeBlockQueue, blocks: list[Block], h: int, now: float) -> int:
    """引擎的一次完整分配周期：取块 → 写内容 → 用完归还。

    复刻真实顺序与真实参数：``pop_victim`` 带上**即将写进去的那份内容**的身份
    （``BlockManager._allocate_block`` 就是这么传的），``_allocate_block`` 随后把
    ``last_accessed`` 置为请求的 ``cache_access_time``——分区内序依赖这个时间戳，
    helper 不给它就会让所有块的排序键撞在一起，测不出 recency。
    """
    block_id = queue.pop_victim(h)
    blocks[block_id].hash = h
    blocks[block_id].last_accessed = now
    queue.append(block_id)
    return block_id


def _fill(queue: ArcFreeBlockQueue, blocks: list[Block], hashes: list[int],
          start: float = 1.0) -> list[int]:
    return [_write(queue, blocks, h, start + i) for i, h in enumerate(hashes)]


def _promote(queue: ArcFreeBlockQueue, block_id: int) -> None:
    """前缀命中复活再归还：块因此进入 T2。"""
    queue.remove(block_id)
    queue.append(block_id)


# --- T1 / T2 路由与 active 归属 --------------------------------------------------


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
    assert queue.stats()["t2_active"] == 1, "归属先登记，回池时才兑现"
    queue.append(block_id)  # 请求结束，ref_count 归零

    assert queue.stats()["t2_size"] == 1
    assert queue.stats()["t1_size"] == 0
    assert queue.stats()["t2_active"] == 0


def test_allocation_registers_the_active_partition_and_return_redeems_it():
    """两段式归属：cold miss 登记 T1_active，ghost 命中登记 T2_active。"""
    queue, blocks = _queue(4)
    _fill(queue, blocks, [101, 202, 303, 404])
    queue._b1[901] = None

    cold = queue.pop_victim(-1)
    assert cold in queue._t1_active and cold not in queue._t2_active
    blocks[cold].hash, blocks[cold].last_accessed = 555, 10.0
    queue.append(cold)
    assert cold in queue._t1

    ghost = queue.pop_victim(901)  # B1 命中
    assert ghost in queue._t2_active, "ghost 命中的内容值得长期保留，登记进 T2"
    blocks[ghost].hash, blocks[ghost].last_accessed = 901, 11.0
    queue.append(ghost)
    assert ghost in queue._t2


def test_a_shared_hit_alone_does_not_change_partition_ownership():
    """作者的 allocator 在共享命中路径上不通知策略；``touch`` 因此不得改归属。

    复用信号走的是 ``BlockManager.allocate`` 刷新 ``last_accessed``（见
    ``test_shared_hit_refreshes_the_recency_key_through_block_manager``），不是 touch。
    旧实现在这里把块记成「已复用」并路由进 T2，与作者不等价。
    """
    queue, blocks = _queue(4)
    _fill(queue, blocks, [101, 202, 303, 404])
    block_id = queue.pop_victim(-1)  # cold miss → 登记 T1_active

    queue.touch(block_id)

    assert block_id in queue._t1_active and block_id not in queue._t2_active
    blocks[block_id].hash, blocks[block_id].last_accessed = 555, 20.0
    queue.append(block_id)
    assert block_id in queue._t1, "touch 不应把块推进 T2"


def test_a_block_returning_without_a_hash_drops_its_active_registration():
    """内容最终没发布（中止 / 尾块）时，分配期的归属登记必须作废，否则永久泄漏。"""
    queue, blocks = _queue(4)
    _fill(queue, blocks, [101, 202, 303, 404])
    block_id = queue.pop_victim(-1)
    assert block_id in queue._t1_active

    blocks[block_id].hash = -1  # Block.reset() 之后一直没走到 hash_blocks
    queue.append(block_id)

    assert block_id not in queue._t1_active and block_id not in queue._t2_active
    assert block_id in queue, "它回到的是纯空块段"


# --- ghost 记账与 target_t1 自适应 ----------------------------------------------


def test_t1_victim_hash_goes_to_b1_and_t2_victim_hash_goes_to_b2():
    queue, blocks = _queue(4)
    ids = _fill(queue, blocks, [101, 202, 303, 404])
    _promote(queue, ids[1])
    _promote(queue, ids[2])
    assert (queue.stats()["t1_size"], queue.stats()["t2_size"]) == (2, 2)

    # |T1| + |T1_active| = 2 > target_t1 = 0 → 淘汰 T1 里 last_accessed 最小的（内容 101）
    victim = _write(queue, blocks, 900, now=5.0)
    assert victim == ids[0]
    assert list(queue._b1) == [101] and list(queue._b2) == []

    queue.target_t1 = 4  # 顶到 c：|T1| > target_t1 不再成立，_replace 只能挑 T2
    victim = _write(queue, blocks, 901, now=6.0)
    assert victim == ids[1], "T2 的 victim 也按 last_accessed 选"
    assert list(queue._b2) == [202]


def test_b1_ghost_hit_raises_target_t1_by_the_authors_integer_delta():
    """B1 命中 → ``p += max(1, |B2| // max(1, |B1|))``，整数除法，且块路由到 T2。"""
    queue, blocks = _queue(16)
    _fill(queue, blocks, list(range(101, 117)))
    queue._b1.update(dict.fromkeys((901, 902)))
    queue._b2.update(dict.fromkeys(range(910, 917)))  # |B2| = 7
    assert queue.target_t1 == 0

    block_id = _write(queue, blocks, 901, now=100.0)

    # delta = max(1, 7 // 2) = 3；FAST'03 的实数比值会给 3.5
    assert queue.target_t1 == 3
    assert queue.stats()["b1_ghost_hits"] == 1
    assert 901 not in queue._b1, "命中后必须把 key 移出 ghost"
    assert block_id in queue._t2, "ghost 命中的内容值得长期保留，进 T2"


def test_b2_ghost_hit_lowers_target_t1_by_the_authors_integer_delta():
    queue, blocks = _queue(16)
    _fill(queue, blocks, list(range(101, 117)))
    queue._b1.update(dict.fromkeys(range(901, 908)))  # |B1| = 7
    queue._b2.update(dict.fromkeys((910, 911)))
    queue.target_t1 = 9  # 从非零起点出发，降幅才不会被 0 下界吃掉

    block_id = _write(queue, blocks, 910, now=100.0)

    assert queue.target_t1 == 9 - max(1, 7 // 2) == 6
    assert queue.stats()["b2_ghost_hits"] == 1
    assert 910 not in queue._b2
    assert block_id in queue._t2


def test_replace_prefers_t1_on_the_equality_branch_only_for_a_b2_miss():
    """``n1 == target_t1`` 时：miss 在 B2 才选 T1，否则选 T2。等号分支的全部内容。"""

    def build():
        queue, blocks = _queue(4)
        ids = _fill(queue, blocks, [101, 202, 303, 404])
        for block_id in ids[1:]:
            _promote(queue, block_id)  # T1 只剩 ids[0]
        queue.target_t1 = 1  # n1 = |T1| + |T1_active| = 1，正好相等
        return queue, ids

    in_b2, ids = build()
    in_b2._b2[777] = None
    assert in_b2._replace(777) == ids[0]

    not_in_b2, ids = build()
    assert not_in_b2._replace(777) != ids[0], "非 B2 miss 在等号处应挑 T2"


def test_a_full_l1_cold_miss_evicts_t1_without_creating_a_ghost():
    """``L1 == c`` 且 ``|T1| + |T1_active| == c``：直接淘汰 T1，且不建 B1。

    用「统一 pop 后 trim」替代这个分支会凭空多出一条 B1 记录，进而多出一次假的
    ghost 命中。
    """
    queue, blocks = _queue(4)
    _fill(queue, blocks, [101, 202, 303, 404])
    assert queue.stats()["t1_size"] == 4 and not queue._b1

    _write(queue, blocks, 900, now=90.0)

    assert list(queue._b1) == [], "T1 已占满 c，victim 的哈希不进 B1"


def test_target_t1_is_clamped_to_capacity_and_zero():
    queue, _ = _queue(4)
    queue._b2.update(dict.fromkeys(range(1000, 1050)))
    queue._b1[101] = None
    queue._adapt(grow=True)  # delta = 50 // 1
    assert queue.target_t1 == 4, "上界是 capacity（物理块总数）"

    queue._b1.clear()
    queue._b1.update(dict.fromkeys(range(2000, 2050)))
    queue._b2 = type(queue._b2)({202: None})
    queue._adapt(grow=False)
    assert queue.target_t1 == 0, "下界是 0"


def test_adapt_does_not_divide_by_zero_on_an_empty_ghost_list():
    queue, _ = _queue(4)
    queue._b1.clear()
    queue._b2.clear()
    queue._adapt(grow=True)
    queue._adapt(grow=False)
    assert queue.target_t1 == 0


def test_ghost_lists_obey_the_authors_total_bound():
    """作者实际守住的是**总量** ``|L1| + |L2| <= 2c``，不是每列各 ≤ c。

    ``_prune_ghosts`` 自称守每列 ≤ c，但它只在「全新块」分支被调用，池子捂热后
    再也走不到（缺陷 A8，原样复现见 ``test_prefix_arc_reference.py``）。这里钉住
    真正成立的那条界；断言每列 ≤ c 会假失败，断言 ≤ 4c 又抓不到回归。
    """
    capacity = 8
    queue, blocks = _queue(capacity)
    for i, h in enumerate(range(100, 200)):
        _write(queue, blocks, h, now=float(i))
        stats = queue.stats()
        total = stats["t1_size"] + stats["t2_size"] + stats["t1_active"] \
            + stats["t2_active"] + stats["b1_size"] + stats["b2_size"]
        assert total <= 2 * capacity, stats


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


def test_reset_clears_partitions_ghosts_active_sets_and_p():
    """I7：只清 block 字段不够，策略内部状态必须一起重建。"""
    queue, blocks = _queue(4)
    ids = _fill(queue, blocks, [101, 202])
    _promote(queue, ids[0])
    queue.pop_victim()
    queue.target_t1 = 3

    for block in blocks:
        block.hash = -1
    queue.reset(block.block_id for block in blocks)

    stats = queue.stats()
    assert (stats["t1_size"], stats["t2_size"], stats["b1_size"], stats["b2_size"]) == (0, 0, 0, 0)
    assert (stats["t1_active"], stats["t2_active"]) == (0, 0)
    assert stats["target_t1"] == 0


def test_overwritten_block_does_not_inherit_its_reuse_history():
    """I4：物理块被新内容覆盖后，旧的 T2 归属一律不继承。"""
    queue, blocks = _queue(2)
    a, b = _fill(queue, blocks, [101, 202])
    _promote(queue, a)  # a 进 T2
    assert (queue.stats()["t1_size"], queue.stats()["t2_size"]) == (1, 1)

    # 掏空 T1，再把 a 从 T2 里淘汰出来（不归还，模拟它被一条长请求占住）
    assert queue.pop_victim() == b
    assert queue.pop_victim() == a
    blocks[a].hash, blocks[a].last_accessed = 999, 50.0  # 从未出现过的新内容
    queue.append(a)

    assert a not in queue._t2, "被覆盖的块不得凭旧归属直接进 T2"
    assert a in queue._t1


# --- scan resistance -----------------------------------------------------------


def test_hot_block_in_t2_survives_a_flood_of_one_shot_blocks():
    """ARC 的核心卖点：一次性流量冲刷 T1 时，T2 里的热块必须存活。

    对照组是 LRU：热块的时间戳早于冲刷流，会被先删。这里只断言 ARC 侧的行为，
    LRU 的对照在 `test_prefix_evictor.py` 与 benchmark 层。
    """
    capacity = 8
    queue, blocks = _queue(capacity)
    (hot,) = _fill(queue, blocks, [777])
    _promote(queue, hot)  # hot 证明过复用 → T2

    for i, h in enumerate(range(1000, 1200)):
        block_id = queue.pop_victim(h)
        assert block_id != hot, f"热块在第 {i} 次冲刷时就被淘汰"
        blocks[block_id].hash = h
        blocks[block_id].last_accessed = 100.0 + i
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


def test_allocate_passes_each_new_blocks_content_hash_to_the_policy():
    """学习点接线：每个**完整**新块都带着它自己将要注册的哈希去取块。

    接线一断就是静默退化成「策略永远收不到 miss 身份」，ghost 判定全部失效而命中率
    照常好看。未封闭尾块必须传 -1：内容还没定，伪造身份会把不存在的内容记进 ghost。
    """
    bm = BlockManager(16, BS, "arc")
    seen: list[int] = []
    original = bm.free_block_ids.pop_victim
    bm.free_block_ids.pop_victim = lambda content_hash=-1: (
        seen.append(content_hash), original(content_hash))[1]

    seq = _seq(range(2 * BS + 5))  # 2 个完整块 + 一个 5 token 的尾块
    bm.allocate(seq, bm.can_allocate(seq))

    expected = []
    h = -1
    for i in range(2):
        h = BlockManager.compute_hash(seq.block(i), h)
        expected.append(h)
    assert seen == expected + [-1], f"实际收到 {seen}"

    bm.free_block_ids.pop_victim = original
    seq.num_scheduled_tokens = seq.num_tokens
    bm.hash_blocks(seq)
    assert [bm.blocks[bid].hash for bid in seq.block_table[:2]] == expected, (
        "预测的身份必须与 hash_blocks 真正注册的一致"
    )


def test_same_batch_duplicate_prefixes_merge_to_one_canonical_block_chain():
    """同批请求在发布前都会 miss；发布后必须合并，不能让同 hash 占多份 ARC 容量。"""
    bm = BlockManager(6, BS, "arc")
    tokens = list(range(2 * BS))
    first = _seq(tokens, access_time=10.0)
    second = _seq(tokens, access_time=10.0)

    for seq in (first, second):
        assert bm.can_allocate(seq) == 0
        bm.allocate(seq, 0)
        seq.num_scheduled_tokens = seq.num_tokens
    bm.hash_blocks(first)
    bm.hash_blocks(second)

    assert second.block_table == first.block_table
    assert all(bm.blocks[block_id].ref_count == 2 for block_id in first.block_table)
    assert len(bm.used_block_ids) == 2

    bm.deallocate(first)
    bm.deallocate(second)
    cached_hashes = [block.hash for block in bm.blocks if block.hash != -1]
    assert len(cached_hashes) == len(set(cached_hashes)) == 2
    stats = bm.free_block_ids.stats()
    assert stats["t1_size"] == 2 and stats["t2_size"] == 0, "同批合并不是 prefix hit"
    assert stats["ghost_overlap"] == 0


def test_stale_heap_entry_with_the_same_timestamp_cannot_replace_new_content():
    """stale 校验必须比较完整抓拍，不能只凭可能相同的 access timestamp。"""
    queue, blocks = _queue(1)
    (block_id,) = _fill(queue, blocks, [101], start=1.0)
    _promote(queue, block_id)
    _promote(queue, block_id)  # T2 heap 留下同时间戳的 stale 101

    victim = queue.pop_victim(-1)
    blocks[victim].hash = 202
    blocks[victim].last_accessed = 1.0
    queue.append(victim)
    _promote(queue, victim)  # 新内容 202 也以同一个时间戳进入 T2

    queue.pop_victim(-1)
    assert 202 in queue._b2
    assert 101 not in queue._b2


def test_can_allocate_has_no_side_effect_on_the_policy():
    """D1 关闭：容量预检查不再学习，重试因此天然幂等。

    历史实现在这里上报 ``on_lookup_miss``；块池不足时调用方会重试，同一次 miss 被
    重复计账，而同哈希多副本还会让重试做出方向相反的两次学习。
    """
    bm = BlockManager(16, BS, "arc")
    donor = _seq(range(4 * BS))
    _prefill(bm, donor)
    bm.deallocate(donor)

    probe = _seq(range(9_000, 9_000 + 4 * BS), access_time=200.0)
    before = bm.free_block_ids.stats()
    for _ in range(5):
        bm.can_allocate(probe)
    assert bm.free_block_ids.stats() == before


def test_shared_hit_refreshes_the_recency_key_through_block_manager():
    """共享命中的复用信号是 ``last_accessed`` 被推前——在 last-access 定序下它真会改 victim。

    命中一个 ``ref_count > 0`` 的块不经过空闲队列，作者的 allocator 也不通知 evictor；
    唯一留下的痕迹就是这个时间戳。接线一断，共享命中对策略完全不可见。
    """
    bm = BlockManager(16, BS, "arc")
    shared = list(range(4 * BS))

    holder = _seq(shared, access_time=10.0)
    _prefill(bm, holder)
    hit_blocks = holder.block_table[:3]
    assert all(bm.blocks[bid].last_accessed == 10.0 for bid in hit_blocks)

    follower = _seq(shared + [777], access_time=20.0)
    num_cached = bm.can_allocate(follower)
    assert num_cached > 0, "应命中 holder 仍在用的前缀"
    bm.allocate(follower, num_cached)
    assert all(bm.blocks[bid].ref_count > 1 for bid in follower.block_table[:num_cached]), (
        "这一条测的就是共享命中"
    )

    assert all(bm.blocks[bid].last_accessed == 20.0 for bid in follower.block_table[:num_cached]), (
        "共享命中未刷新 last_accessed：复用信号丢失"
    )

    bm.deallocate(holder)
    bm.deallocate(follower)
    queue = bm.free_block_ids
    assert set(follower.block_table[:num_cached]) <= set(queue._t2) | set(queue._t1), (
        "块必须回到某个分区"
    )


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
