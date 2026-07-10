"""Prefix Cache 替换策略的生命周期与不变式测试。

覆盖 legacy 与 lru 两档：空闲块池语义（I1）、``ref_count>0`` 不入队（I2）、
命中复活原子离队、纯空块优先淘汰（I3）、``reset_prefix_cache`` 无 stale entry，
以及 ``last_accessed`` 的单调性（I6）与 ``cache_access_time`` 的不可变性。
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from helpers import make_scheduler_config

import myvllm.config as config_module
from myvllm.config import Config
from myvllm.engine.block_manager import BlockManager
from myvllm.engine.scheduler import Scheduler
from myvllm.engine.sequence import Sequence
from myvllm.sampling_params import SamplingParams

BS = 16
NUM_BLOCKS = 8
# 恰好占满 4 个整块：hash_blocks 会注册全部 4 块，can_allocate 只认前 3 块
# （尾块可能继续追加 token，不参与跨序列共享）。
PREFIX = list(range(4 * BS))


def make_seq(token_ids, *, access_time=None):
    Sequence.block_size = BS
    seq = Sequence(list(token_ids), SamplingParams(temperature=1.0, ignore_eos=True))
    if access_time is not None:
        # 注入确定的逻辑到达时刻。不变式约束的是引擎不得改写它，测试在构造后立刻
        # 设定等价于「这条请求在该时刻到达」，不依赖真实时钟。
        seq.cache_access_time = access_time
    return seq


def full_prefill(bm: BlockManager, seq: Sequence, *, register_hashes=True) -> int:
    """模拟调度器一次完整 prefill：命中判定 → 分配 → 写整块哈希。"""
    num_cached_blocks = bm.can_allocate(seq)
    assert num_cached_blocks >= 0, "块池不足，测试场景配置错误"
    bm.allocate(seq, num_cached_blocks)
    seq.num_scheduled_tokens = seq.num_tokens - seq.num_cached_tokens
    if not register_hashes:
        # 复用引擎的真实断链路径：驱逐过的序列不再向 prefix cache 供货
        seq.eviction_dirty = True
    bm.hash_blocks(seq)
    seq.num_cached_tokens = seq.num_tokens
    seq.num_scheduled_tokens = 0
    return num_cached_blocks


def _cached_and_uncached_pool(policy: str) -> BlockManager:
    """构造「先归还 4 个 cached 块、再归还 4 个纯空块」的空闲池。

    legacy 的 FIFO 会先取 cached 块（更早归还），lru 必须先取纯空块。
    """
    bm = BlockManager(NUM_BLOCKS, BS, policy)
    cached = make_seq(PREFIX)
    full_prefill(bm, cached)
    uncached = make_seq([50_000 + i for i in range(4 * BS)])
    full_prefill(bm, uncached, register_hashes=False)
    assert cached.block_table == [0, 1, 2, 3] and uncached.block_table == [4, 5, 6, 7]
    bm.deallocate(cached)
    bm.deallocate(uncached)
    return bm


def test_legacy_fifo_takes_cached_block_before_empty_block():
    bm = _cached_and_uncached_pool("legacy")
    # deallocate 反序归还：队列为 [3,2,1,0, 7,6,5,4]，FIFO 取队首的 cached 块
    victim = bm.free_block_ids.pop_victim()
    assert victim == 3, f"legacy victim 应为最早归还的 3，实际 {victim}"
    assert bm.blocks[victim].hash != -1


def test_lru_takes_empty_block_before_any_cached_block():
    bm = _cached_and_uncached_pool("lru")
    # 纯空块优先：覆盖它没有任何 cache miss 代价
    victim = bm.free_block_ids.pop_victim()
    assert victim in (4, 5, 6, 7), f"lru 应先取纯空块 4~7，实际 {victim}"
    assert bm.blocks[victim].hash == -1, f"block {victim} 不是纯空块"
    # 四个纯空块耗尽后才开始真正的 prefix 淘汰
    rest = {victim} | {bm.free_block_ids.pop_victim() for _ in range(3)}
    assert rest == {4, 5, 6, 7}, f"前四次淘汰应恰为纯空块集合，实际 {sorted(rest)}"
    assert bm.blocks[bm.free_block_ids.pop_victim()].hash != -1


@pytest.mark.parametrize("policy", ["legacy", "lru"])
def test_free_but_cached_block_revives_and_leaves_queue(policy):
    bm = BlockManager(NUM_BLOCKS, BS, policy)
    seq_a = make_seq(PREFIX)
    full_prefill(bm, seq_a)
    prefix_blocks = list(seq_a.block_table)
    bm.deallocate(seq_a)
    assert len(bm.free_block_ids) == NUM_BLOCKS

    seq_b = make_seq(PREFIX + [90_000, 90_001])
    # seq_b 共 5 块，can_allocate 只扫前 4 块（尾块不参与共享），四块全命中
    assert bm.can_allocate(seq_b) == 4, "seq_a 的四个整块应全部命中"
    bm.allocate(seq_b, 4)
    # I3：复活的块必须原子离开队列，不允许同时在队列和 used 里
    assert seq_b.block_table[:4] == prefix_blocks
    assert all(bid not in bm.free_block_ids for bid in prefix_blocks)
    assert all(bid in bm.used_block_ids for bid in prefix_blocks)
    assert len(bm.free_block_ids) == NUM_BLOCKS - len(seq_b.block_table)


@pytest.mark.parametrize("policy", ["legacy", "lru"])
def test_referenced_blocks_never_enter_free_queue(policy):
    bm = BlockManager(NUM_BLOCKS, BS, policy)
    seq_a = make_seq(PREFIX)
    full_prefill(bm, seq_a)
    seq_b = make_seq(PREFIX + [90_000, 90_001])
    bm.allocate(seq_b, bm.can_allocate(seq_b))
    shared = list(seq_a.block_table)

    # I2：共享块引用降为 1 仍在用，不得进队列
    bm.deallocate(seq_a)
    assert all(bm.blocks[bid].ref_count == 1 for bid in shared)
    assert all(bid not in bm.free_block_ids for bid in shared)

    bm.deallocate(seq_b)
    assert all(bm.blocks[bid].ref_count == 0 for bid in shared)
    assert all(bid in bm.free_block_ids for bid in shared)


@pytest.mark.parametrize("policy", ["legacy", "lru"])
def test_queue_length_matches_actual_free_blocks_on_every_path(policy):
    bm = BlockManager(NUM_BLOCKS, BS, policy)

    def check():
        # I1：队列长度必须等于「可被 _allocate_block 取走的物理块数」，
        # 它直接就是 can_allocate 的容量判据
        free = {b.block_id for b in bm.blocks if b.ref_count == 0}
        assert len(bm.free_block_ids) == len(free), f"{len(bm.free_block_ids)} != {len(free)}"
        assert free & bm.used_block_ids == set()
        assert free | bm.used_block_ids == {b.block_id for b in bm.blocks}

    seq_a = make_seq(PREFIX)
    full_prefill(bm, seq_a)  # 分配
    check()
    bm.deallocate(seq_a)  # 回收
    check()
    seq_b = make_seq(PREFIX + [90_000, 90_001])
    bm.allocate(seq_b, bm.can_allocate(seq_b))  # 复活
    check()
    seq_c = make_seq([70_000 + i for i in range(3 * BS)])
    bm.allocate(seq_c, bm.can_allocate(seq_c))  # 覆盖（真实淘汰）
    check()


@pytest.mark.parametrize("policy", ["legacy", "lru"])
def test_reset_prefix_cache_leaves_no_stale_entry(policy):
    bm = BlockManager(NUM_BLOCKS, BS, policy)
    seq_a = make_seq(PREFIX)
    full_prefill(bm, seq_a)
    bm.deallocate(seq_a)
    assert bm.can_allocate(make_seq(PREFIX)) == 3

    bm.reset_prefix_cache()
    assert bm.hash_to_block_id == {}
    assert len(bm.free_block_ids) == NUM_BLOCKS
    assert bm.can_allocate(make_seq(PREFIX)) == 0, "reset 之后同前缀不得再命中"
    # 队列也必须重建：所有块都回到「纯空块」档位
    assert all(bm.blocks[bid].hash == -1 for bid in range(NUM_BLOCKS))


def test_default_policy_is_arc():
    """默认值是执行路径的事实源：改默认必须有用例钉住，不能靠读代码推断。"""
    import dataclasses

    field = next(f for f in dataclasses.fields(Config) if f.name == "prefix_cache_eviction_policy")
    assert field.default == "arc"
    # BlockManager 的同名参数默认值必须与 Config 一致，否则两条构造路径行为分叉
    assert BlockManager(NUM_BLOCKS, BS).free_block_ids.stats()["policy"] == "arc"


def test_fresh_pool_allocation_order_is_identical_to_legacy():
    """全新块池里 lru 与 legacy 的分配顺序必须逐块一致。

    Gate 0 的核心：两档策略的差异只应来自「纯空块优先」（I3）与排序键。所有块
    hash == -1 时不存在缓存块，I3 不生效，排序键也无从区分，因此顺序必须相同——
    出现差异就说明重构动了块生命周期本身，而不是只换了 victim 选择。
    """
    orders = {}
    for policy in ("legacy", "lru"):
        bm = BlockManager(NUM_BLOCKS, BS, policy)
        orders[policy] = [bm._allocate_block(make_seq(PREFIX, access_time=1.0)) for _ in range(NUM_BLOCKS)]
    assert orders["lru"] == orders["legacy"] == list(range(NUM_BLOCKS))


def test_lru_prefix_hit_semantics_identical_to_legacy():
    """victim 选择不同不改变命中判定：同一串请求两侧命中结果必须逐条相同。"""
    stream = [
        PREFIX,
        PREFIX + [90_000, 90_001],
        [70_000 + i for i in range(3 * BS)],
        PREFIX + [91_000],
    ]
    results = {}
    for policy in ("legacy", "lru"):
        bm = BlockManager(NUM_BLOCKS, BS, policy)
        hits = []
        for tokens in stream:
            seq = make_seq(tokens)
            hits.append((full_prefill(bm, seq), seq.num_cached_tokens))
            bm.deallocate(seq)
        results[policy] = hits
    assert results["lru"] == results["legacy"], results


def test_num_hashed_tokens_tracks_prefix_depth():
    """``num_hashed_tokens`` 表达「本块覆盖到 prefix 的第几个 token」，供 tie-break 用。"""
    bm = BlockManager(NUM_BLOCKS, BS, "lru")
    writer = make_seq(PREFIX, access_time=10.0)
    full_prefill(bm, writer)
    assert [bm.blocks[bid].num_hashed_tokens for bid in writer.block_table] == [
        BS,
        2 * BS,
        3 * BS,
        4 * BS,
    ]
    bm.deallocate(writer)

    # 命中只刷新时间戳，不重算深度
    reader = make_seq(PREFIX + [90_000], access_time=20.0)
    bm.allocate(reader, bm.can_allocate(reader))
    shared = reader.block_table[0]
    assert bm.blocks[shared].num_hashed_tokens == BS
    assert bm.blocks[shared].last_accessed == 20.0


@pytest.mark.parametrize("policy", ["legacy", "lru"])
def test_last_accessed_never_moves_backwards(policy):
    bm = BlockManager(NUM_BLOCKS, BS, policy)
    seq_a = make_seq(PREFIX, access_time=10.0)
    full_prefill(bm, seq_a)
    bm.deallocate(seq_a)

    late = make_seq(PREFIX + [90_000], access_time=100.0)
    bm.allocate(late, bm.can_allocate(late))
    shared = late.block_table[0]
    assert bm.blocks[shared].last_accessed == 100.0
    bm.deallocate(late)

    # 早到但晚恢复的请求（抢占重跑、慢启动流）不得把时间戳往回拨
    early = make_seq(PREFIX + [91_000], access_time=50.0)
    bm.allocate(early, bm.can_allocate(early))
    assert bm.blocks[shared].last_accessed == 100.0, (
        f"block {shared} 的 last_accessed 被回拨到 {bm.blocks[shared].last_accessed}"
    )


def test_preempt_does_not_rewrite_cache_access_time():
    """抢占是引擎内部重算，不是一次新的外部 prefix 复用，不得刷新逻辑到达时刻。"""
    Sequence.block_size = BS
    cfg = make_scheduler_config(
        max_num_batched_tokens=1024,
        kvcache_block_size=BS,
        num_kvcache_blocks=NUM_BLOCKS,
        prefix_cache_eviction_policy="lru",
    )
    scheduler = Scheduler(cfg)
    seq = make_seq(PREFIX, access_time=7.5)
    scheduler.add(seq)
    scheduler.schedule()
    before = seq.cache_access_time
    scheduler.preempt(seq)
    assert seq.cache_access_time == before == 7.5


def _hf():
    return SimpleNamespace(max_position_embeddings=4096)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"prefix_cache_eviction_policy": "fifo"}, "prefix_cache_eviction_policy"),
        ({"prefix_cache_eviction_policy": "wa"}, "prefix_cache_eviction_policy"),
    ],
)
def test_config_rejects_invalid_policy_combinations(tmp_path, monkeypatch, kwargs, message):
    monkeypatch.setattr(config_module.AutoConfig, "from_pretrained", lambda _: _hf())
    with pytest.raises(ValueError, match=message):
        Config(str(tmp_path), **kwargs)


def test_unknown_policy_is_rejected_at_queue_construction():
    with pytest.raises(ValueError, match="fifo"):
        BlockManager(NUM_BLOCKS, BS, "fifo")
