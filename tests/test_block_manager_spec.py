import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from myvllm.engine.block_manager import BlockManager
from myvllm.engine.sequence import Sequence
from myvllm.sampling_params import SamplingParams

BS = 256


def make_seq(n):
    Sequence.block_size = BS
    return Sequence(list(range(n)), SamplingParams(temperature=1.0, ignore_eos=True))


def test_may_append_multi_token_crosses_block():
    bm = BlockManager(num_blocks=8, block_size=BS)
    seq = make_seq(BS)                 # 恰好 1 块
    seq.block_table = [0]
    bm.used_block_ids = {0}
    bm.free_block_ids.remove(0)
    # 暂存 5 个 draft → num_tokens = BS+5，需要第 2 块
    seq.stage_drafts(list(range(5)))
    assert bm.can_append(seq) is True
    bm.may_append(seq)
    assert len(seq.block_table) == 2   # 覆盖 BS+5 需 2 块


def test_single_token_growth_matches_old_behavior():
    bm = BlockManager(num_blocks=8, block_size=BS)
    seq = make_seq(BS)
    seq.block_table = [0]
    bm.used_block_ids = {0}
    bm.free_block_ids.remove(0)
    seq.append_token(999)              # num_tokens = BS+1，跨入新块
    assert bm.can_append(seq) is True
    bm.may_append(seq)
    assert len(seq.block_table) == 2


def test_no_new_block_when_room_in_current():
    bm = BlockManager(num_blocks=8, block_size=BS)
    seq = make_seq(10)
    seq.block_table = [0]
    bm.used_block_ids = {0}
    bm.free_block_ids.remove(0)
    seq.stage_drafts([1, 2, 3])        # 10+3 仍在第 1 块内
    bm.may_append(seq)
    assert len(seq.block_table) == 1


def test_can_append_false_when_blocks_exhausted():
    bm = BlockManager(num_blocks=1, block_size=BS)
    seq = make_seq(BS)
    seq.block_table = [0]
    bm.used_block_ids = {0}
    bm.free_block_ids.remove(0)        # 无 free block
    seq.stage_drafts([1, 2])           # 需第 2 块但没有
    assert bm.can_append(seq) is False
