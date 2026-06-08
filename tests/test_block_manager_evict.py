"""块管理器驱逐执行器单测（阶段四 T2，纯 CPU）。

覆盖 spec `2026-07-25-stage4-paged-eviction-int8-design.md` 3.3/3.5 与
第五节 T2 判据：共享块解引用不回收、独占块回收、eviction_dirty 后
hash_blocks 整体跳过、回收数与驱逐数分列。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from myvllm.engine.block_manager import BlockManager
from myvllm.engine.sequence import Sequence
from myvllm.sampling_params import SamplingParams

BS = 256
PREFIX = list(range(2 * BS))


def make_seq(token_ids):
    Sequence.block_size = BS
    return Sequence(list(token_ids), SamplingParams(temperature=1.0, ignore_eos=True))


def full_prefill(bm: BlockManager, seq: Sequence) -> int:
    num_cached_blocks = bm.can_allocate(seq)
    assert num_cached_blocks >= 0, "块池不足，测试场景配置错误"
    bm.allocate(seq, num_cached_blocks)
    seq.num_scheduled_tokens = seq.num_tokens - seq.num_cached_tokens
    bm.hash_blocks(seq)
    seq.num_cached_tokens = seq.num_tokens
    seq.num_scheduled_tokens = 0
    return num_cached_blocks


def test_evict_exclusive_block_frees_memory():
    bm = BlockManager(num_blocks=8, block_size=BS)
    seq = make_seq(list(range(4 * BS)))
    full_prefill(bm, seq)
    victim = seq.block_table[1]

    num_freed = bm.evict(seq, [1])

    # 独占块：驱逐即回收，进空闲队列且引用归零；块表紧凑化保持相对顺序
    assert num_freed == 1
    assert victim in bm.free_block_ids
    assert victim not in bm.used_block_ids
    assert bm.blocks[victim].ref_count == 0
    assert len(seq.block_table) == 3
    assert victim not in seq.block_table
    assert seq.eviction_dirty


def test_evict_shared_block_only_derefs():
    bm = BlockManager(num_blocks=8, block_size=BS)
    seq_a = make_seq(PREFIX + [10_000 + i for i in range(88)])
    full_prefill(bm, seq_a)
    seq_b = make_seq(PREFIX + [20_000 + i for i in range(88)])
    assert bm.can_allocate(seq_b) == 2
    bm.allocate(seq_b, 2)
    shared = seq_b.block_table[0]
    assert bm.blocks[shared].ref_count == 2

    num_freed = bm.evict(seq_b, [0])

    # 共享块：只解引用（TPOT 收益），显存仍由 seq_a 持有，不产生回收收益
    assert num_freed == 0
    assert bm.blocks[shared].ref_count == 1
    assert shared in bm.used_block_ids
    assert shared not in bm.free_block_ids
    assert shared in seq_a.block_table  # 其他引用者语义不变
    assert shared not in seq_b.block_table
    assert seq_b.eviction_dirty
    assert not seq_a.eviction_dirty


def test_evict_mixed_batch_reports_freed_count_separately():
    bm = BlockManager(num_blocks=8, block_size=BS)
    seq_a = make_seq(PREFIX + [10_000 + i for i in range(BS)])
    full_prefill(bm, seq_a)
    seq_b = make_seq(PREFIX + [20_000 + i for i in range(BS)])
    bm.allocate(seq_b, bm.can_allocate(seq_b))
    seq_b.num_scheduled_tokens = BS
    bm.hash_blocks(seq_b)
    seq_b.num_cached_tokens = seq_b.num_tokens

    # 一次驱逐 2 个共享前缀块 + 1 个独占尾块：回收数只计独占块
    assert bm.evict(seq_b, [0, 1, 2]) == 1
    assert seq_b.block_table == []


def test_hash_blocks_skipped_after_eviction():
    bm = BlockManager(num_blocks=8, block_size=BS)
    seq = make_seq(list(range(3 * BS)))
    bm.allocate(seq, bm.can_allocate(seq))
    seq.num_scheduled_tokens = 2 * BS  # 先注册前两块
    bm.hash_blocks(seq)
    seq.num_cached_tokens = 2 * BS
    seq.num_scheduled_tokens = 0
    registered = dict(bm.hash_to_block_id)
    assert len(registered) == 2

    bm.evict(seq, [1])

    # 驱逐后任何注册都被整体跳过：映射与块哈希不再变化
    seq.num_scheduled_tokens = BS
    bm.hash_blocks(seq)
    assert bm.hash_to_block_id == registered

    # 已注册的旧映射不受影响：其他序列仍可命中未被回收的共享块
    seq_c = make_seq(list(range(2 * BS)) + [50_000])
    assert bm.can_allocate(seq_c) >= 1


def test_evict_empty_indices_is_noop():
    bm = BlockManager(num_blocks=8, block_size=BS)
    seq = make_seq(list(range(2 * BS)))
    full_prefill(bm, seq)

    assert bm.evict(seq, []) == 0
    assert not seq.eviction_dirty
    assert len(seq.block_table) == 2
