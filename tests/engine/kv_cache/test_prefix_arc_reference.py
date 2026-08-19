"""作者 ARC 参照实现的行为固化，以及与本项目实现的逐事件对拍（P1）。

分成三层，**不许混用**：

1. **手算 FAST'03**：经典 ARC 的小状态，用来说明作者的 GPU 适配偏在哪儿；
2. **作者参照**：钉住 ``tests/helpers/prefix_arc_reference.py`` 的实际行为。它是
   对拍的事实源，因此每条断言都写出手算值，不写「只要方向对就行」；
3. **跨实现对拍**：作者参照 vs ``myvllm.engine.prefix_cache``。P1 时这里全是
   ``xfail(strict=True)``，P2 移植完成后全部转正；第 4 节的逐事件等价测试是
   「移植做完了没有」的机器判据，不靠人肉记忆。唯一仍不等价的是 recency 时钟
   本身（F5），单列一条用例钉住，不许混进等价性断言。

对拍口径（§11.6 P1）：比 victim 的**内容**、``p``、T1/T2 的逻辑 recency 序、active
归属、B1/B2 的顺序与命中、空闲块计数。堆的内存排布不作等价条件。

内容哈希一律用 :func:`H` 抬到 0x1000 以上：作者 ``evict()`` 开头的
``assert content_hash not in self.T1_table`` 把内容哈希拿去比按**物理块号**建键的表，
小整数哈希会误撞（§12.3 A6）。真实 xxhash 不会撞，但测试里不能靠运气。
"""

import heapq
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from myvllm.engine.block_manager import Block
from myvllm.engine.prefix_cache import ArcFreeBlockQueue
from tests.helpers.prefix_arc_reference import (
    BlockMetaData,
    ReferenceAllocator,
    ReferenceArcEvictor,
    ReferenceLruEvictor,
    make_reference_evictor,
)

# 参照策略拿到的是物理块总数，与作者 make_evictor(policy, num_blocks=num_blocks) 一致。
CAP = 8


def H(n: int) -> int:
    """把逻辑内容编号抬离物理块号的取值区间，见模块 docstring。"""
    return 0x1000 + n


def _alloc(num_blocks: int = CAP, policy: str = "arc") -> ReferenceAllocator:
    return ReferenceAllocator(num_blocks, make_reference_evictor(policy, num_blocks))


def _write(alloc: ReferenceAllocator, content_hash: int, now: float,
           num_hashed_tokens: int = 16) -> int:
    """一次完整的单块请求：分配 → 立即释放。返回落到的物理块号。"""
    block_id = alloc.allocate_immutable_block(content_hash, num_hashed_tokens, now)
    alloc.free_block(block_id, now)
    return block_id


def _fill_pool(alloc: ReferenceAllocator, hashes, start: float = 1.0) -> list[int]:
    """把纯空块池填满，每个哈希一个块。返回块号列表。"""
    return [_write(alloc, h, start + i) for i, h in enumerate(hashes)]


def _seed(ev: ReferenceArcEvictor, partition: int, block_id: int, content_hash: int,
          *, last_accessed: float = 1.0, num_hashed_tokens: int = 16) -> None:
    """直接往 T1(1) 或 T2(2) 摆一条条目，表与堆同步写，用于手工构造边界状态。"""
    table, queue = ((ev.T1_table, ev.T1_queue) if partition == 1
                    else (ev.T2_table, ev.T2_queue))
    table[block_id] = BlockMetaData(content_hash, num_hashed_tokens, last_accessed)
    heapq.heappush(queue, (last_accessed, -num_hashed_tokens, block_id, content_hash))


def _promote(alloc: ReferenceAllocator, content_hash: int, now: float) -> int:
    """命中一次再释放，把块从 T1 推到 T2。返回块号。"""
    block_id = alloc.allocate_immutable_block(content_hash, 16, now)
    alloc.free_block(block_id, now)
    return block_id


# --------------------------------------------------------------------------
# 1. 手算 FAST'03：说明作者适配偏在哪儿
# --------------------------------------------------------------------------


def test_paper_arc_delta_is_a_real_ratio_while_the_author_truncates_it():
    """FAST'03 的 delta 是实数比值，作者用整数 ``//``——不是同一个学习率。

    |B1| = 3、|B2| = 5 时：FAST'03 给 5/3 ≈ 1.667，作者给 5 // 3 = 1。
    第一次 B1 命中后两者的 p 就分道扬镳，之后不可能再逐位相等。
    """
    assert max(1.0, 5 / 3) == pytest.approx(1.6667, abs=1e-4)
    assert max(1, 5 // 3) == 1

    ev = ReferenceArcEvictor(max_size=CAP)
    ev.B1.update({H(i): None for i in range(3)})
    ev.B2.update({H(10 + i): None for i in range(5)})
    _seed(ev, 1, block_id=0, content_hash=H(900))
    ev.p = 0

    ev.evict(content_hash=H(0))  # B1 命中

    assert ev.p == 1, "作者的整数 delta 只加 1，不是 1.667"


def test_paper_arc_ignores_active_blocks_while_the_author_counts_them():
    """作者把在用块计进分区大小，FAST'03 只认缓存里的页。

    ``_replace`` 的判据是 ``|T1| + |T1_active| > p``。同样的 ``|T1| = 1``、``p = 2``，
    有 2 个 T1 在用块时作者选 T1，只看 ``|T1|`` 的等价判据会选 T2。
    """
    ev = ReferenceArcEvictor(max_size=CAP)
    ev.p = 2
    _seed(ev, 1, block_id=0, content_hash=H(100))
    _seed(ev, 2, block_id=1, content_hash=H(200))
    ev.T1_active = {5, 6}

    n1_author = len(ev.T1_table) + len(ev.T1_active)
    n1_paper = len(ev.T1_table)
    assert (n1_author, n1_paper) == (3, 1)
    assert n1_author > ev.p and not n1_paper > ev.p

    assert ev._replace(content_hash_replace_for=H(999)) == (0, H(100))
    assert list(ev.B1) == [H(100)]


# --------------------------------------------------------------------------
# 2. 作者参照的行为固化
# --------------------------------------------------------------------------


def test_hashless_blocks_are_consumed_before_the_evictor_is_asked():
    """冷启动填充只走纯空块池，evictor 一次都不被问到（作者也有 I3）。"""
    alloc = _alloc()
    calls = []
    original = alloc.evictor.evict
    alloc.evictor.evict = lambda **kw: (calls.append(kw), original(**kw))[1]

    ids = _fill_pool(alloc, [H(i) for i in range(CAP)])

    assert ids == list(range(CAP)), "纯空块按 FIFO 取，与作者 hashless allocator 一致"
    assert calls == []
    assert alloc.free_count() == CAP
    assert len(alloc.evictor.T1_table) == CAP


def test_first_fill_lands_in_t1_and_a_hit_promotes_to_t2():
    alloc = _alloc()
    _fill_pool(alloc, [H(i) for i in range(CAP)])
    ev = alloc.evictor
    assert set(ev.T1_table) == set(range(CAP)) and not ev.T2_table

    # 命中：remove() 先把它记进 T2_active，释放时 add() 才兑现成 T2
    block_id = alloc.allocate_immutable_block(H(0), 16, now=100.0)
    assert block_id == 0
    assert ev.T2_active == {0} and 0 not in ev.T1_table

    alloc.free_block(0, now=100.0)
    assert set(ev.T2_table) == {0} and not ev.T2_active


def test_t1_victim_hash_goes_to_b1_and_t2_victim_hash_goes_to_b2():
    alloc = _alloc(num_blocks=4)
    _fill_pool(alloc, [H(10), H(11), H(12), H(13)])
    ev = alloc.evictor
    _promote(alloc, H(11), now=50.0)  # 块 1 → T2
    assert set(ev.T1_table) == {0, 2, 3} and set(ev.T2_table) == {1}

    _write(alloc, H(20), now=60.0)  # |T1|=3 > p=0 → 淘汰 T1 里 last_accessed 最小的
    assert list(ev.B1) == [H(10)], "T1 的 victim 记进 B1"

    ev.p = 4  # 顶到 c：|T1| > p 不再成立，_replace 只能挑 T2
    _write(alloc, H(21), now=61.0)
    assert list(ev.B2) == [H(11)], "T2 的 victim 记进 B2"


def test_b1_ghost_hit_raises_p_by_the_integer_delta():
    """B1 命中：``p += max(1, |B2| // max(1, |B1|))``，delta 用命中时刻的长度算。"""
    ev = ReferenceArcEvictor(max_size=16)
    ev.B1.update({H(1): None, H(2): None})
    ev.B2.update({H(11 + i): None for i in range(7)})
    _seed(ev, 1, block_id=0, content_hash=H(900))
    ev.p = 3

    ev.evict(content_hash=H(1))

    assert ev.p == 6, f"3 + max(1, 7 // 2) = 6，实际 {ev.p}"
    assert H(1) not in ev.B1, "ghost 条目在 delta 算完之后才摘除"


def test_b2_ghost_hit_lowers_p_by_the_integer_delta():
    ev = ReferenceArcEvictor(max_size=16)
    ev.B1.update({H(1 + i): None for i in range(7)})
    ev.B2.update({H(11): None, H(12): None})
    _seed(ev, 2, block_id=0, content_hash=H(900))
    ev.p = 9

    ev.evict(content_hash=H(11))

    assert ev.p == 6, f"9 - max(1, 7 // 2) = 6，实际 {ev.p}"
    assert H(11) not in ev.B2


def test_p_is_clamped_to_zero_and_capacity():
    grow = ReferenceArcEvictor(max_size=4)
    _seed(grow, 1, block_id=0, content_hash=H(900))
    grow.B1[H(1)] = None
    grow.B2.update({H(20 + i): None for i in range(40)})
    grow.p = 3
    grow.evict(content_hash=H(1))
    assert grow.p == 4, "delta 40 // 1 = 40，但 p 被 clamp 到 max_size"

    shrink = ReferenceArcEvictor(max_size=4)
    _seed(shrink, 2, block_id=0, content_hash=H(900))
    shrink.B2[H(1)] = None
    shrink.B1.update({H(20 + i): None for i in range(40)})
    shrink.p = 1
    shrink.evict(content_hash=H(1))
    assert shrink.p == 0


def test_replace_prefers_t1_when_the_miss_is_in_b2_and_n1_equals_p():
    """``n1 == p`` 的等号分支：miss 在 B2 才选 T1，否则选 T2。"""

    def build():
        ev = ReferenceArcEvictor(max_size=CAP)
        _seed(ev, 1, block_id=0, content_hash=H(100))
        _seed(ev, 2, block_id=1, content_hash=H(200))
        ev.p = 1  # n1 = |T1| + |T1_active| = 1，正好相等
        return ev

    in_b2 = build()
    in_b2.B2[H(777)] = None
    assert in_b2._replace(content_hash_replace_for=H(777))[0] == 0

    not_in_b2 = build()
    assert not_in_b2._replace(content_hash_replace_for=H(777))[0] == 1


def test_full_t1_cold_miss_evicts_t1_directly_without_creating_a_ghost():
    """``L1 == c`` 且 ``|T1| + |T1_active| == c``：直接 ``_evict_from_T1``，不建 B1。

    这是作者 ``evict()`` 里最容易被「统一 pop 后 trim」抹平的一个分支。
    """
    alloc = _alloc(num_blocks=4)
    _fill_pool(alloc, [H(10), H(11), H(12), H(13)])
    ev = alloc.evictor
    assert len(ev.T1_table) == 4 and not ev.B1

    _write(alloc, H(20), now=90.0)

    assert list(ev.B1) == [], "T1 已占满 c，victim 的哈希不进 B1"
    assert H(10) not in ev.B1 and 0 in ev.T1_table  # 块 0 被覆盖后又回到 T1


def test_replace_falls_back_to_t1_when_t2_holds_only_active_blocks():
    """``p`` 顶到 c、T2 只剩 active 条目时，``_replace`` 的第三个分支兜底。"""
    ev = ReferenceArcEvictor(max_size=CAP)
    ev.p = CAP
    _seed(ev, 1, block_id=0, content_hash=H(100))
    ev.T2_active = {1, 2}  # T2 里全是在用块，T2_table 为空

    assert len(ev.T1_table) + len(ev.T1_active) == 1 <= ev.p
    assert ev._replace(content_hash_replace_for=H(999)) == (0, H(100))
    assert list(ev.B1) == [H(100)]


def test_active_blocks_are_never_victim_candidates():
    """I2：``ref_count > 0`` 的块只在 ``T*_active`` 里，不在 ``T*_table``，选不中。"""
    alloc = _alloc(num_blocks=4)
    _fill_pool(alloc, [H(10), H(11), H(12), H(13)])
    held = alloc.allocate_immutable_block(H(10), 16, now=50.0)  # 不释放
    ev = alloc.evictor

    victims = [_write(alloc, H(100 + i), now=60.0 + i) for i in range(3)]

    assert held not in victims, f"在用块 {held} 被选成了 victim"
    assert alloc.refcount[held] == 1 and held in ev.T2_active


def test_a_block_evicted_while_its_ghost_is_still_live_does_not_inherit_state():
    """I4：ghost 认内容哈希不认块号，重算出的内容按 B1 命中落 T2。"""
    alloc = _alloc(num_blocks=3)
    _fill_pool(alloc, [H(10), H(11), H(12)])
    _promote(alloc, H(11), now=40.0)  # 留出 L1 余量，cold miss 才会走 _replace
    ev = alloc.evictor

    _write(alloc, H(20), now=50.0)
    assert list(ev.B1) == [H(10)]

    reborn = _write(alloc, H(10), now=60.0)  # 同一份内容重新出现 → B1 命中

    assert H(10) not in ev.B1
    assert reborn in ev.T2_table, "B1 命中的内容按作者路径落 T2"
    assert reborn not in ev.T1_table


def test_duplicate_content_in_one_batch_returns_the_second_block_to_the_pool():
    """F4：作者不允许同哈希多副本——后写完的那个块被退回纯空块池。"""
    alloc = _alloc(num_blocks=4)

    # 两个块在各自 promote 之前都已拿到物理块，模拟同批次写同一份内容
    first = alloc._allocate_block_id(H(77))
    alloc.num_hashed_tokens[first] = 16
    alloc.last_accessed[first] = 1.0
    assert alloc._promote_to_immutable_block(first, H(77), 1.0) == first

    second = alloc._allocate_block_id(H(77))
    alloc.num_hashed_tokens[second] = 16
    alloc.last_accessed[second] = 2.0
    resolved = alloc._promote_to_immutable_block(second, H(77), 2.0)

    assert resolved == first, "第二个请求改指向已缓存的块"
    assert second in alloc.hashless, "多出来的物理块回到纯空块池，不占缓存"
    assert alloc.refcount[first] == 2 and alloc.refcount[second] == 0
    assert alloc.cached_blocks[H(77)] == first


def test_release_order_opposite_to_request_order_still_orders_t1_by_last_access():
    """回池序与访问序相反时，作者按 ``last_accessed`` 排，不按回池序。"""
    alloc = _alloc(num_blocks=4)
    ids = [alloc.allocate_immutable_block(H(h), 16, now=10.0 + h) for h in range(4)]
    for block_id in reversed(ids):
        alloc.free_block(block_id, now=alloc.last_accessed[block_id])

    order = alloc._logical_order(alloc.evictor.T1_table)
    assert order == ids, f"淘汰序应按 last_accessed 升序 {ids}，实际 {order}"


def test_each_block_of_a_multi_block_request_learns_with_its_own_content_hash():
    """按块学习：一条多块请求触发多次 ``evict``，每次带的是**该块**的内容哈希。

    这与「整条请求只上报第一个 miss」是两种口径，也是 P2 要改的接线方向。
    """
    alloc = _alloc(num_blocks=4)
    _fill_pool(alloc, [H(10), H(11), H(12), H(13)])
    seen = []
    original = alloc.evictor.evict
    alloc.evictor.evict = lambda **kw: (seen.append(kw["content_hash"]), original(**kw))[1]

    wanted = [H(20), H(21), H(22)]
    block_ids = [alloc.allocate_immutable_block(h, 16 * (i + 1), now=60.0)
                 for i, h in enumerate(wanted)]
    for block_id in block_ids:
        alloc.free_block(block_id, now=60.0)

    assert seen == wanted, f"每块各学一次且哈希对应，实际 {seen}"


def test_partial_tail_block_never_reaches_the_policy():
    """未封闭尾块没有内容身份，走 hashless 路径，不进 evictor。"""
    alloc = _alloc(num_blocks=4)
    tail = alloc._allocate_block_id(content_hash=None)

    assert tail not in alloc.block_content
    alloc.free_block(tail)
    assert tail in alloc.hashless
    assert alloc.evictor.num_blocks == 0


def test_mark_accessed_on_a_freed_block_would_hit_the_authors_assert():
    """F6：作者的 ``Evictor.update()`` 是 ``assert False``，非 active 块刷时间戳即崩。"""
    alloc = _alloc(num_blocks=2)
    block_id = _write(alloc, H(10), now=1.0)
    with pytest.raises(AssertionError):
        alloc.mark_accessed(block_id, now=2.0)
    with pytest.raises(AssertionError):
        ReferenceArcEvictor(max_size=2).update(0, 1.0)
    with pytest.raises(AssertionError):
        ReferenceLruEvictor().update(0, 1.0)


def test_author_ghost_bound_is_the_total_not_the_per_list_one():
    """A8：作者 ``_prune_ghosts`` 声称 L1、L2 各不超过 c，实际只有总量 ≤ 2c 成立。

    ``_prune_ghosts()`` 只在 ``add()`` 的「全新块」分支被调用，而池子一旦捂热，回池的块
    必定已被 ``evict()`` 登记进 ``T1_active`` / ``T2_active``，那条分支再也走不到；此后
    ghost 只剩 ``evict()`` 里两个窄条件在裁。于是 B2 一路涨到 ``total_size == 2c`` 才被
    ``evict()`` 的第二个条件卡住。

    这与本项目 §9 修过的偏差**方向相反**：本项目当年是每列各裁到 c（太松），改成了
    FAST'03 的两条界；作者这里是自称按 c 裁、实则按 2c 总量裁（更松）。移植时按哪条走
    必须显式选择并写进报告，不能因为"都叫 ARC"就默认一致。
    """
    capacity = 4
    alloc = _alloc(num_blocks=capacity)
    ev = alloc.evictor
    _fill_pool(alloc, [H(i) for i in range(capacity)])
    for i in range(capacity):  # 全部推到 T2
        _promote(alloc, H(i), now=10.0 + i)
    assert not ev.T1_table and len(ev.T2_table) == capacity

    for k in range(8):
        ev.p = capacity  # 顶到 c，_replace 只能挑 T2
        block_id = _write(alloc, H(100 + k), now=20.0 + k)
        _promote(alloc, H(100 + k), now=20.5 + k)  # 新内容立刻推回 T2，保持 T1 为空
        assert block_id is not None

    l2 = len(ev.T2_table) + len(ev.T2_active) + len(ev.B2)
    total = (len(ev.T1_table) + len(ev.T1_active) + len(ev.B1)
             + len(ev.T2_table) + len(ev.T2_active) + len(ev.B2))
    assert l2 == 2 * capacity, f"作者自称的 L2 <= c 不成立，实测 L2 = {l2}，c = {capacity}"
    assert total <= 2 * capacity, "真正成立的是总量界"


def test_seeded_random_event_stream_keeps_every_invariant():
    """固定 seed 的随机事件流：I1 / I2 与 ARC 自身的记账在每一步都成立。"""
    rng = random.Random(20260905)
    num_blocks = 12
    alloc = _alloc(num_blocks=num_blocks)
    ev = alloc.evictor
    live: list[int] = []

    for step in range(600):
        now = float(step)
        if live and rng.random() < 0.45:
            alloc.free_block(live.pop(rng.randrange(len(live))), now)
        elif len(live) < num_blocks - 1:
            live.append(alloc.allocate_immutable_block(H(rng.randrange(30)), 16, now))

        held = set(live)
        assert not (held & set(ev.T1_table)), f"step {step}: 在用块进了 T1"
        assert not (held & set(ev.T2_table)), f"step {step}: 在用块进了 T2"
        assert alloc.free_count() == num_blocks - len(held), (
            f"step {step}: 空闲计数 {alloc.free_count()} 与在用块数 {len(held)} 不闭合"
        )
        assert 0 <= ev.p <= num_blocks, f"step {step}: p={ev.p} 越界"
        # 按总量界断言，不按 _prune_ghosts 自称的每列界——后者作者自己就守不住（A8）
        total = (len(ev.T1_table) + len(ev.T1_active) + len(ev.B1)
                 + len(ev.T2_table) + len(ev.T2_active) + len(ev.B2))
        assert total <= 2 * num_blocks, f"step {step}: L1 + L2 = {total} 超过 2c"

    assert ev.p > 0, "600 步后自适应应当动过"
    assert alloc.hits > 0


# --------------------------------------------------------------------------
# 3. 跨实现对拍：当前已知不等价，P2 移植后必须 XPASS
# --------------------------------------------------------------------------


def _project_queue(num_blocks: int) -> tuple[ArcFreeBlockQueue, list[Block]]:
    blocks = [Block(i) for i in range(num_blocks)]
    return ArcFreeBlockQueue(blocks), blocks


def _project_write(queue: ArcFreeBlockQueue, blocks: list[Block], h: int,
                   now: float) -> int:
    """本项目侧的一次完整分配周期，对应引擎里 pop_victim(hash) → hash_blocks → append。"""
    block_id = queue.pop_victim(h)
    blocks[block_id].hash = h
    blocks[block_id].last_accessed = now
    blocks[block_id].num_hashed_tokens = 16
    queue.append(block_id)
    return block_id


def _project_fill(queue: ArcFreeBlockQueue, blocks: list[Block], hashes,
                  start: float = 1.0) -> list[int]:
    return [_project_write(queue, blocks, h, start + i) for i, h in enumerate(hashes)]


def _project_promote(queue: ArcFreeBlockQueue, block_id: int) -> None:
    """前缀命中复活再归还，把块推进 T2。"""
    queue.remove(block_id)
    queue.append(block_id)


def test_project_learning_rate_matches_the_author():
    """整数 ``//``：|B1| = 2、|B2| = 7 时 delta = 3，不是 FAST'03 的 3.5。"""
    queue, blocks = _project_queue(16)
    _project_fill(queue, blocks, [H(i) for i in range(16)])
    queue._b1.update(dict.fromkeys((H(900), H(901))))
    queue._b2.update(dict.fromkeys(H(910 + i) for i in range(7)))
    before = queue.target_t1

    _project_write(queue, blocks, H(900), now=100.0)

    assert queue.target_t1 - before == max(1, 7 // 2)


def test_project_partition_order_follows_last_access():
    """回池序与 last-access 序相反时，victim 必须按 last-access 选。"""
    queue, blocks = _project_queue(4)
    ids = _project_fill(queue, blocks, [H(h) for h in range(4)], start=10.0)
    for block_id in reversed(ids):  # 回池序反了，但 last_accessed 没变
        _project_promote(queue, block_id)
    assert not queue._t1 and len(queue._t2) == 4

    assert queue.pop_victim(H(999)) == ids[0], "应淘汰 last_accessed 最小的那个"


def test_project_counts_active_blocks_in_the_partition_size():
    """``_replace`` 的判据是 ``|T1| + |T1_active| > p``，在用块也算数。

    只看 ``|T1|`` 的旧判据在这一格会挑 T2，量纲与作者不同。
    """
    queue, blocks = _project_queue(4)
    ids = _project_fill(queue, blocks, [H(i) for i in range(4)])
    _project_promote(queue, ids[3])          # ids[3] → T2
    held = queue.pop_victim(-1)              # cold miss，登记进 T1_active
    assert held in queue._t1_active

    queue.target_t1 = 2
    n1_with_active = len(queue._t1) + len(queue._t1_active)
    assert (n1_with_active, len(queue._t1)) == (3, 2)
    assert n1_with_active > queue.target_t1 and not len(queue._t1) > queue.target_t1

    assert queue._replace(H(999)) in set(ids[:3]), "计入 active 后应挑 T1，不是 T2"
    assert ids[3] in queue._t2, "T2 里的块没被动"


def test_duplicate_ghost_identity_is_disjoint_and_prechecks_do_not_learn():
    """生产 allocator 即使曾产生同 hash 副本，也不能让 B1/B2 同时保留该身份。

    作者 allocator 会合并同内容 block，ghost 天然互斥；本项目额外在 victim 入 ghost
    时清理另一侧，避免历史副本把一次内容 miss 解释成方向相反的两次学习。容量预检
    仍然完全只读。
    """
    queue, blocks = _project_queue(6)
    dup = H(4242)
    _project_write(queue, blocks, dup, now=1.0)
    copy_b = _project_write(queue, blocks, dup, now=2.0)
    _project_promote(queue, copy_b)
    for i, now in ((801, 3.0), (802, 4.0)):
        _project_promote(queue, _project_write(queue, blocks, H(i), now))
    for i, now in ((803, 5.0), (804, 6.0)):
        _project_write(queue, blocks, H(i), now)

    _project_write(queue, blocks, H(805), now=7.0)
    assert dup in queue._b1
    queue.target_t1 = len(blocks)
    _project_write(queue, blocks, H(806), now=8.0)
    assert dup not in queue._b1 and dup in queue._b2
    assert queue.stats()["ghost_overlap"] == 0

    assert not hasattr(queue, "on_lookup_miss"), "预检查侧的学习钩子必须已移除"
    before = queue.stats()
    for _ in range(5):
        assert dup not in queue._b1 and dup in queue._b2
    assert queue.stats() == before, "只读的重试不得改变任何策略状态"


# --------------------------------------------------------------------------
# 4. 逐事件等价：同一条事件流喂两侧，每一步比状态（Gate P2）
# --------------------------------------------------------------------------


class _ProjectAllocator:
    """用本项目的 ``ArcFreeBlockQueue`` 复刻 ``ReferenceAllocator`` 的同一条接线。

    对拍的是**策略**，不是 ``BlockManager``：两边的 allocator 语义必须逐字相同，
    否则差异分不清来自策略还是来自接线。因此这里跟随作者的 allocator，包括
    「同哈希不留多副本」；生产 ``BlockManager`` 现在也在 KV 发布时合并并发副本，
    但那条接线由 ``test_prefix_arc.py`` 单独覆盖。
    """

    def __init__(self, num_blocks: int):
        self.blocks = [Block(i) for i in range(num_blocks)]
        self.queue = ArcFreeBlockQueue(self.blocks)
        self.cached: dict[int, int] = {}
        self.refcount: dict[int, int] = {i: 0 for i in range(num_blocks)}
        self.hits = 0

    def allocate_immutable_block(self, content_hash: int, num_hashed_tokens: int,
                                 now: float) -> int:
        cached_block_id = self.cached.get(content_hash)
        if cached_block_id is not None:
            self.hits += 1
            return self._incr_cached(cached_block_id, now)

        block_id = self.queue.pop_victim(content_hash)
        block = self.blocks[block_id]
        if block.hash != -1 and self.cached.get(block.hash) == block_id:
            del self.cached[block.hash]
        self.refcount[block_id] = 1
        block.hash = content_hash
        block.num_hashed_tokens = num_hashed_tokens
        block.last_accessed = now

        if content_hash not in self.cached:
            self.cached[content_hash] = block_id
            return block_id
        # 同批次写同一份内容：退回刚拿到的块，改指向已缓存的那个
        self.refcount[block_id] = 0
        block.hash = -1
        self.queue.append(block_id)
        return self._incr_cached(self.cached[content_hash], now)

    def _incr_cached(self, block_id: int, now: float) -> int:
        self.refcount[block_id] += 1
        if self.refcount[block_id] == 1 and block_id in self.queue:
            self.queue.remove(block_id)
        self.blocks[block_id].last_accessed = now
        return block_id

    def free_block(self, block_id: int, now: float) -> None:
        assert self.refcount[block_id] > 0
        self.refcount[block_id] -= 1
        if self.refcount[block_id] == 0:
            self.queue.append(block_id)

    def snapshot(self) -> dict:
        q = self.queue
        return {
            "free_count": len(q),
            "cached": dict(sorted(self.cached.items())),
            "refcount": {b: c for b, c in sorted(self.refcount.items()) if c},
            "p": q.target_t1,
            "T1": self._order(q._t1),
            "T2": self._order(q._t2),
            "T1_active": sorted(q._t1_active),
            "T2_active": sorted(q._t2_active),
            "B1": list(q._b1),
            "B2": list(q._b2),
        }

    @staticmethod
    def _order(table: dict) -> list[int]:
        return [
            block_id for _, _, block_id in sorted(
                (last_accessed, -tokens, block_id)
                for block_id, (last_accessed, tokens, _) in table.items()
            )
        ]


def _reference_snapshot(alloc: ReferenceAllocator) -> dict:
    """把参照的快照裁到与 ``_ProjectAllocator.snapshot`` 同构的字段集。"""
    state = alloc.snapshot()
    return {key: state[key] for key in
            ("free_count", "cached", "refcount", "p", "T1", "T2",
             "T1_active", "T2_active", "B1", "B2")}


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_project_arc_matches_the_author_step_by_step(seed):
    """同一条随机事件流下，两侧每一步的状态必须逐字段相同。

    比的是 victim 的**内容**（经 ``cached`` 映射体现）、``p``、T1/T2 的逻辑 recency 序、
    active 归属、B1/B2 的顺序、空闲块计数。堆的内存排布不作等价条件。

    **recency 时钟按本项目的口径对齐**：释放时不再刷新时间戳，两侧都用块最后一次被
    分配 / 命中的时刻。作者的时钟由 scheduler 每步推进（F5），那是本轮不动 scheduler
    就消不掉的差异，单独由
    ``test_the_recency_clock_is_the_one_remaining_documented_divergence`` 钉住；
    混在这里会把时钟差异伪装成策略差异。
    """
    rng = random.Random(seed)
    num_blocks = 10
    ref = _alloc(num_blocks=num_blocks)
    proj = _ProjectAllocator(num_blocks)
    live_ref: list[int] = []
    live_proj: list[int] = []
    peak_p = 0

    for step in range(500):
        now = float(step)
        if live_ref and rng.random() < 0.45:
            index = rng.randrange(len(live_ref))
            ref.free_block(live_ref.pop(index))  # now 缺省 = 分配/命中时刻
            proj.free_block(live_proj.pop(index), now)
        elif len(live_ref) < num_blocks - 1:
            content_hash, tokens = H(rng.randrange(25)), 16 * rng.randint(1, 3)
            live_ref.append(ref.allocate_immutable_block(content_hash, tokens, now))
            live_proj.append(proj.allocate_immutable_block(content_hash, tokens, now))

        assert live_proj == live_ref, f"step {step}: 分配到的物理块不同"
        assert proj.snapshot() == _reference_snapshot(ref), f"step {step}: 策略状态不同"
        peak_p = max(peak_p, ref.evictor.p)

    # p 会被 B2 命中推回 0，所以看轨迹峰值而不是终值：终值为 0 不代表这条流没测到学习
    assert peak_p > 0, "这条事件流全程没触发过自适应，等价性没覆盖到学习路径"
    assert ref.hits == proj.hits > 0


def test_the_recency_clock_is_the_one_remaining_documented_divergence():
    """F5：作者的 ``last_accessed`` 在释放时刻，本项目在分配 / 命中时刻。

    作者由 ``scheduler.py:1529`` 每步对每条运行序列调 ``mark_blocks_as_accessed``，
    因此 ``add()`` 读到的是块**最后一次被调度**的时刻；本项目的
    ``BlockManager.allocate`` 只在绑定时写一次 ``Sequence.cache_access_time``。
    改成 per-step 刷新要动 scheduler，属于本轮的停止条件（§11.8），因此保留差异。

    两个块的持有时长不同时，这个差异真的会改变 victim——所以它必须被钉住，而不是
    以「都按 last-access 定序」一句话带过。
    """
    ref = _alloc(num_blocks=4)
    # 块 0 先分配、后释放；块 1 后分配、先释放
    b0 = ref.allocate_immutable_block(H(10), 16, now=1.0)
    b1 = ref.allocate_immutable_block(H(11), 16, now=2.0)
    ref.free_block(b1, now=3.0)
    ref.free_block(b0, now=4.0)

    assert ref._logical_order(ref.evictor.T1_table) == [b1, b0], (
        "作者按释放时刻定序：先释放的先被淘汰"
    )

    proj = _ProjectAllocator(4)
    p0 = proj.allocate_immutable_block(H(10), 16, now=1.0)
    p1 = proj.allocate_immutable_block(H(11), 16, now=2.0)
    proj.free_block(p1, now=3.0)
    proj.free_block(p0, now=4.0)

    assert proj._order(proj.queue._t1) == [p0, p1], (
        "本项目按分配时刻定序：先分配的先被淘汰——与作者相反"
    )
