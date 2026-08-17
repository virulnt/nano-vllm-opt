"""Prefix Cache 替换策略与 PagedEviction / 投机解码组合时的生命周期正确性。

只覆盖 **correctness**，不测组合性能：前缀命中会禁用该序列的 EAGLE-3 投机，
active eviction 又有损且改变有效 context，混在一起测吞吐无法归因。

组合矩阵按策略参数化：换 victim 选择不得改变块生命周期本身。
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from myvllm.engine.block_manager import BlockManager
from myvllm.engine.scheduler import Scheduler
from myvllm.engine.sequence import Sequence
from myvllm.sampling_params import SamplingParams

BS = 16
NUM_BLOCKS = 32
POLICIES = ("legacy", "lru", "arc")


def _seq(tokens, access_time=100.0):
    Sequence.block_size = BS
    seq = Sequence(list(tokens), SamplingParams(temperature=1.0, ignore_eos=True))
    seq.cache_access_time = access_time
    return seq


def _prefill(bm, seq):
    bm.allocate(seq, bm.can_allocate(seq))
    seq.num_scheduled_tokens = seq.num_tokens - seq.num_cached_tokens
    bm.hash_blocks(seq)
    seq.num_cached_tokens = seq.num_tokens
    seq.num_scheduled_tokens = 0
    return seq


def _check_pool(bm):
    free = {b.block_id for b in bm.blocks if b.ref_count == 0}
    assert len(bm.free_block_ids) == len(free), f"{len(bm.free_block_ids)} != {len(free)}"
    assert free & bm.used_block_ids == set()


def _scheduler(policy, **overrides):
    Sequence.block_size = BS
    cfg = SimpleNamespace(
        max_num_seqs=8,
        max_num_batched_tokens=4096,
        eos=-1,
        kvcache_block_size=BS,
        num_kvcache_blocks=NUM_BLOCKS,
        prefix_cache_eviction_policy=policy,
        ngram_max=3,
        ngram_min=2,
        ngram_corpus_max_entries=1024,
        **overrides,
    )
    return Scheduler(cfg)


@pytest.mark.parametrize("policy", POLICIES)
def test_active_eviction_returns_blocks_to_the_prefix_queue_consistently(policy):
    """PagedEviction 释放的块必须按同一套语义回到空闲池，两套淘汰不共享分数。"""
    bm = BlockManager(NUM_BLOCKS, BS, policy)
    seq = _prefill(bm, _seq(range(6 * BS)))
    _check_pool(bm)
    free_before = len(bm.free_block_ids)

    # 驱逐中间两页：引用归零 → 回收进队列；哈希链断裂 → 本序列不再供货
    evicted = [seq.block_table[1], seq.block_table[2]]
    freed = bm.evict(seq, [1, 2])
    assert freed == 2
    assert seq.eviction_dirty is True
    _check_pool(bm)
    assert len(bm.free_block_ids) == free_before + 2
    # evict 只解引用、不清内容元数据：回到池里的块仍带 hash，因此算缓存块而非纯空块
    assert all(bm.blocks[bid].hash != -1 for bid in evicted)

    # eviction_dirty 之后 hash_blocks 整体跳过，不会往 prefix cache 里写断链前缀
    before = dict(bm.hash_to_block_id)
    seq.num_scheduled_tokens = BS
    bm.hash_blocks(seq)
    assert bm.hash_to_block_id == before

    bm.deallocate(seq)
    _check_pool(bm)
    assert len(bm.free_block_ids) == NUM_BLOCKS


@pytest.mark.parametrize("policy", POLICIES)
def test_evicted_prefix_is_not_reused_by_a_later_sequence(policy):
    """驱逐破坏的哈希链不得让后续序列复用到残缺前缀。"""
    bm = BlockManager(NUM_BLOCKS, BS, policy)
    tokens = list(range(6 * BS))
    donor = _prefill(bm, _seq(tokens))
    bm.evict(donor, [3])
    bm.deallocate(donor)

    # donor 在被驱逐前已注册前 6 块；driver 命中的是仍然完整的那一段前缀，
    # 被驱逐的第 4 块内容仍在物理块里（evict 只解引用，不清元数据），
    # 关键是引擎不得因为「块表变短」而错配后续块。
    follower = _seq(tokens + [999])
    num_cached = bm.can_allocate(follower)
    bm.allocate(follower, num_cached)
    for i in range(num_cached):
        assert bm.blocks[follower.block_table[i]].token_ids == follower.block(i), f"第 {i} 块内容不匹配"
    _check_pool(bm)


@pytest.mark.parametrize("policy", POLICIES)
def test_ngram_speculation_keeps_pool_invariant(policy):
    """ngram 投机会把 draft 暂存进逻辑长度，块需求随之增长；池不变式必须保持。"""
    scheduler = _scheduler(policy, speculative=True, speculative_method="ngram", num_speculative_tokens=4)
    bm = scheduler.block_manager
    seq = _seq(list(range(2 * BS)) + list(range(2 * BS)))  # 自带重复后缀，ngram 能提案
    scheduler.add(seq)
    scheduler.schedule()
    scheduler.postprocess([seq], [7], True)
    for _ in range(6):
        scheduled, is_prefill = scheduler.schedule()
        scheduler.postprocess(list(scheduled), [7] * len(scheduled), is_prefill)
        _check_pool(bm)
    assert seq.num_tokens > 4 * BS


@pytest.mark.parametrize("policy", POLICIES)
def test_prefix_hit_disables_eagle3_speculation_under_every_policy(policy):
    """前缀命中禁用 EAGLE-3 投机是策略无关的行为，换 victim 选择不改变它。"""
    scheduler = _scheduler(policy, speculative=True, speculative_method="eagle3", num_speculative_tokens=4)
    bm = scheduler.block_manager
    donor = _seq(range(4 * BS))
    scheduler.add(donor)
    scheduler.schedule()
    scheduler.postprocess([donor], [1], True)
    bm.deallocate(donor)

    follower = _seq(list(range(4 * BS)) + [4242])
    scheduler.add(follower)
    scheduler.schedule()
    assert follower.num_cached_tokens > 0, "应命中 donor 写下的前缀"
    assert follower.speculation_disabled is True
    _check_pool(bm)
