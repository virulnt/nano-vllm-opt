import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from myvllm.engine.block_manager import BlockManager
from myvllm.engine.sequence import Sequence
from myvllm.sampling_params import SamplingParams

BS = 256


def make_seq(n):
    Sequence.block_size = BS
    return Sequence(list(range(n)), SamplingParams(temperature=1.0, ignore_eos=True))


def test_may_append_multi_token_crosses_block():
    bm = BlockManager(num_blocks=8, block_size=BS)
    seq = make_seq(BS)  # 恰好 1 块
    seq.block_table = [0]
    bm.used_block_ids = {0}
    bm.free_block_ids.remove(0)
    # 暂存 5 个 draft → num_tokens = BS+5，需要第 2 块
    seq.stage_drafts(list(range(5)))
    assert bm.can_append(seq) is True
    bm.may_append(seq)
    assert len(seq.block_table) == 2  # 覆盖 BS+5 需 2 块


def test_single_token_growth_matches_old_behavior():
    bm = BlockManager(num_blocks=8, block_size=BS)
    seq = make_seq(BS)
    seq.block_table = [0]
    bm.used_block_ids = {0}
    bm.free_block_ids.remove(0)
    seq.append_token(999)  # num_tokens = BS+1，跨入新块
    assert bm.can_append(seq) is True
    bm.may_append(seq)
    assert len(seq.block_table) == 2


def test_no_new_block_when_room_in_current():
    bm = BlockManager(num_blocks=8, block_size=BS)
    seq = make_seq(10)
    seq.block_table = [0]
    bm.used_block_ids = {0}
    bm.free_block_ids.remove(0)
    seq.stage_drafts([1, 2, 3])  # 10+3 仍在第 1 块内
    bm.may_append(seq)
    assert len(seq.block_table) == 1


def test_can_append_false_when_blocks_exhausted():
    bm = BlockManager(num_blocks=1, block_size=BS)
    seq = make_seq(BS)
    seq.block_table = [0]
    bm.used_block_ids = {0}
    bm.free_block_ids.remove(0)  # 无 free block
    seq.stage_drafts([1, 2])  # 需第 2 块但没有
    assert bm.can_append(seq) is False


def test_kv_pressure_counts_used_physical_blocks():
    bm = BlockManager(num_blocks=4, block_size=BS)
    seq = make_seq(BS)

    assert bm.num_blocks == 4
    assert bm.num_free_blocks == 4
    assert bm.kv_utilization == 0.0

    bm.allocate(seq, 0)

    assert bm.num_free_blocks == 3
    assert bm.kv_utilization == 0.25


def test_level1_metrics_distinguish_prefix_reuse_overwrite_and_pure_free():
    bm = BlockManager(num_blocks=2, block_size=BS, policy="lru")
    original = make_seq(BS + 1)
    bm.allocate(original, 0)
    original.num_scheduled_tokens = original.num_tokens
    bm.hash_blocks(original)
    original.num_cached_tokens = original.num_tokens
    bm.deallocate(original)

    reused = make_seq(BS + 7)
    assert bm.can_allocate(reused) == 1
    bm.allocate(reused, 1)

    assert bm.stats.prefix_cached_blocks_reused == 1
    bm.deallocate(reused)

    before_pure = bm.stats.pure_free_blocks_allocated
    replacement = Sequence(
        [token + 10_000 for token in range(BS + 1)],
        SamplingParams(temperature=1.0, ignore_eos=True),
    )
    assert bm.can_allocate(replacement) == 0
    bm.allocate(replacement, 0)

    assert bm.stats.prefix_cached_blocks_overwritten == 1
    assert bm.stats.pure_free_blocks_allocated == before_pure + 1
