"""Critical-pressure active KV 的全局单页回收与候选保护测试。"""

import torch

from myvllm.engine.block_manager import BlockManager
from myvllm.engine.eviction import EvictionStats, PagedEvictionRunner
from myvllm.engine.sequence import Sequence
from myvllm.sampling_params import SamplingParams

BS = 16
NUM_BLOCKS = 32


def make_runner(bm, scores, min_retained_blocks=2, recent_window=2, stats=None):
    if scores.ndim == 1:
        scores = scores[:, None, None].expand(-1, BS, 1)
    return PagedEvictionRunner(
        block_manager=bm,
        block_size=BS,
        min_retained_tokens=min_retained_blocks * BS,
        recent_window=recent_window,
        score_provider=lambda: scores,
        stats=stats,
    )


def make_active_seq(bm, num_tokens):
    Sequence.block_size = BS
    seq = Sequence(
        list(range(num_tokens)),
        SamplingParams(temperature=1.0, ignore_eos=True),
    )
    bm.allocate(seq, 0)
    seq.num_cached_tokens = seq.num_tokens
    seq.is_prefill = False
    return seq


def test_candidates_exclude_recent_pages_open_tail_and_shared_blocks():
    bm = BlockManager(NUM_BLOCKS, BS)
    seq = make_active_seq(bm, 6 * BS + 3)
    shared_index = 1
    bm.blocks[seq.block_table[shared_index]].ref_count = 2
    runner = make_runner(bm, torch.zeros(NUM_BLOCKS), recent_window=2)

    assert runner.candidates(seq) == [0, 2, 3]


def test_candidates_stop_at_retention_floor():
    bm = BlockManager(NUM_BLOCKS, BS)
    seq = make_active_seq(bm, 3 * BS)
    runner = make_runner(
        bm,
        torch.zeros(NUM_BLOCKS),
        min_retained_blocks=3,
        recent_window=0,
    )

    assert runner.candidates(seq) == []
    assert runner.reclaim_one_page([seq]) == 0
    assert seq.retained_tokens == 3 * BS


def test_reclaim_one_page_selects_global_lowest_page_mean():
    bm = BlockManager(NUM_BLOCKS, BS)
    first = make_active_seq(bm, 5 * BS)
    second = make_active_seq(bm, 5 * BS)
    scores = torch.full((NUM_BLOCKS, BS, 2), 10.0)
    first_victim = first.block_table[1]
    second_victim = second.block_table[2]
    scores[first_victim] = 0.2
    scores[second_victim] = 0.1
    stats = EvictionStats()
    runner = make_runner(bm, scores, recent_window=1, stats=stats)

    freed = runner.reclaim_one_page([first, second])

    assert freed == 1
    assert first_victim in first.block_table
    assert second_victim not in second.block_table
    assert len(first.block_table) == 5
    assert len(second.block_table) == 4
    assert stats.lossy_reclaim_attempts == 1
    assert stats.lossy_reclaim_successes == 1
    assert stats.evicted_blocks == 1
    assert stats.freed_blocks == 1


def test_reclaim_one_page_uses_plain_token_head_mean():
    bm = BlockManager(NUM_BLOCKS, BS)
    seq = make_active_seq(bm, 5 * BS)
    scores = torch.full((NUM_BLOCKS, BS, 2), 100.0)
    uniform = seq.block_table[0]
    spiky = seq.block_table[1]
    scores[uniform] = 1.0
    scores[spiky] = 0.0
    scores[spiky, :2] = 4.0
    runner = make_runner(bm, scores, recent_window=1)

    assert runner.reclaim_one_page([seq]) == 1

    assert spiky not in seq.block_table
    assert uniform in seq.block_table


def test_reclaim_failure_never_dereferences_shared_page():
    bm = BlockManager(NUM_BLOCKS, BS)
    seq = make_active_seq(bm, 4 * BS)
    for block_id in seq.block_table:
        bm.blocks[block_id].ref_count = 2
    stats = EvictionStats()
    runner = make_runner(bm, torch.zeros(NUM_BLOCKS), recent_window=0, stats=stats)

    assert runner.reclaim_one_page([seq]) == 0

    assert len(seq.block_table) == 4
    assert all(bm.blocks[block_id].ref_count == 2 for block_id in seq.block_table)
    assert stats.lossy_reclaim_attempts == 1
    assert stats.lossy_reclaim_successes == 0
    assert stats.evicted_blocks == 0
