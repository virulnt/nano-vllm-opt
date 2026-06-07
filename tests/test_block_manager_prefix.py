"""块管理器前缀共享生命周期单测（阶段三 T1，纯 CPU）。

覆盖 spec `2026-07-25-stage3-prefix-reuse-convergence.md` 第三节 T1 的三组场景：
共享（引用计数 > 1）、复活（空闲队列命中取回）、失效（reset 清哈希后安全退化）。

配置隔离不变式（spec 第二节，文档化裁决、不写防御代码）：
`compute_hash` 只吃 token 序列与前缀哈希，不含 `kvcache_dtype`；但
`hash_to_block_id` 是 `BlockManager` 实例私有、每进程单引擎单配置，
跨配置污染在现架构下无发生路径——本文件所有断言均建立在该前提上。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from myvllm.engine.block_manager import BlockManager
from myvllm.engine.sequence import Sequence
from myvllm.sampling_params import SamplingParams

BS = 256
# 公共前缀恰好占满两个整块；尾块各不相同且不满，制造「整块命中 + 尾块独立」结构。
PREFIX = list(range(2 * BS))


def make_seq(token_ids):
    Sequence.block_size = BS
    return Sequence(list(token_ids), SamplingParams(temperature=1.0, ignore_eos=True))


def full_prefill(bm: BlockManager, seq: Sequence) -> int:
    """模拟调度器一次完整 prefill：命中判定 → 分配 → 写整块哈希。"""
    num_cached_blocks = bm.can_allocate(seq)
    assert num_cached_blocks >= 0, "块池不足，测试场景配置错误"
    bm.allocate(seq, num_cached_blocks)
    seq.num_scheduled_tokens = seq.num_tokens - seq.num_cached_tokens
    bm.hash_blocks(seq)
    seq.num_cached_tokens = seq.num_tokens
    seq.num_scheduled_tokens = 0
    return num_cached_blocks


def test_shared_prefix_ref_count_and_release():
    bm = BlockManager(num_blocks=16, block_size=BS)
    seq_a = make_seq(PREFIX + [10_000 + i for i in range(88)])
    assert full_prefill(bm, seq_a) == 0          # 冷启动无命中

    seq_b = make_seq(PREFIX + [20_000 + i for i in range(88)])
    assert bm.can_allocate(seq_b) == 2           # 两个整块命中，尾块不参与
    bm.allocate(seq_b, 2)
    # 命中块物理编号相同、引用计数为 2；尾块各自独立
    assert seq_b.block_table[:2] == seq_a.block_table[:2]
    assert all(bm.blocks[bid].ref_count == 2 for bid in seq_b.block_table[:2])
    assert seq_b.block_table[2] != seq_a.block_table[2]
    assert seq_b.num_cached_tokens == 2 * BS

    shared = list(seq_a.block_table[:2])
    bm.deallocate(seq_a)
    # 释放其一：共享块仍在用（引用降为 1），不进空闲队列
    assert all(bm.blocks[bid].ref_count == 1 for bid in shared)
    assert all(bid in bm.used_block_ids for bid in shared)

    bm.deallocate(seq_b)
    # 双双释放：全部进空闲队列，引用归零
    assert not bm.used_block_ids
    assert len(bm.free_block_ids) == 16
    assert all(block.ref_count == 0 for block in bm.blocks)


def test_freed_prefix_blocks_revive_on_hit():
    bm = BlockManager(num_blocks=16, block_size=BS)
    seq_a = make_seq(PREFIX + [10_000 + i for i in range(88)])
    full_prefill(bm, seq_a)
    prefix_blocks = list(seq_a.block_table[:2])
    bm.deallocate(seq_a)

    # 空闲队列复活不变式：deallocate 保留哈希与 hash_to_block_id 映射，
    # 被重新分配前仍可命中并从空闲队列取回——这是「串行两问即可测热命中」的前提。
    seq_c = make_seq(PREFIX + [30_000 + i for i in range(88)])
    assert bm.can_allocate(seq_c) == 2
    bm.allocate(seq_c, 2)
    assert seq_c.block_table[:2] == prefix_blocks
    assert all(bm.blocks[bid].ref_count == 1 for bid in prefix_blocks)
    assert all(bid in bm.used_block_ids for bid in prefix_blocks)
    assert all(bid not in bm.free_block_ids for bid in prefix_blocks)
    assert seq_c.num_cached_tokens == 2 * BS

    bm.deallocate(seq_c)
    assert not bm.used_block_ids


def test_recycled_blocks_degrade_to_cold_allocation():
    # 块池收紧到恰好一条序列的规模，迫使空闲块被无关序列取走。
    bm = BlockManager(num_blocks=3, block_size=BS)
    seq_a = make_seq(PREFIX + [10_000 + i for i in range(88)])
    full_prefill(bm, seq_a)
    bm.deallocate(seq_a)

    # 无关序列吃掉全部空闲块：_allocate_block 的 reset 清哈希并删映射
    seq_x = make_seq([90_000 + i for i in range(3 * BS)])
    assert bm.can_allocate(seq_x) == 0
    full_prefill(bm, seq_x)
    bm.deallocate(seq_x)

    # 同前缀请求不再命中，静默退化为全新分配——安全而非报错。
    # 这就是热表必须同时记录实际命中块数的原因：池紧张时热命中会无声消失。
    seq_c = make_seq(PREFIX + [30_000 + i for i in range(88)])
    assert bm.can_allocate(seq_c) == 0
    bm.allocate(seq_c, 0)
    assert seq_c.num_cached_tokens == 0
    assert len(seq_c.block_table) == 3
    bm.deallocate(seq_c)
    assert not bm.used_block_ids
