"""`retained_tokens` 的簿记测试：RoPE 位置按真实 token 序号增长，其余槽位、块数和 decode 上下文由保留长度推导。驱逐后状态逐项对照手工截断到保留集合的结果。"""

import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pytest
import torch

from myvllm.engine.block_manager import BlockManager
from myvllm.engine.sequence import Sequence
from myvllm.sampling_params import SamplingParams

BS = 256


def make_seq(num_tokens):
    Sequence.block_size = BS
    return Sequence(list(range(num_tokens)), SamplingParams(temperature=1.0, ignore_eos=True))


def prefilled(bm: BlockManager, num_tokens: int) -> Sequence:
    seq = make_seq(num_tokens)
    bm.allocate(seq, 0)
    seq.num_cached_tokens = num_tokens
    seq.is_prefill = False
    return seq


def test_evict_updates_retained_bookkeeping():
    bm = BlockManager(num_blocks=16, block_size=BS)
    seq = prefilled(bm, 3 * BS + 5)
    table_before = list(seq.block_table)

    bm.evict(seq, [1])

    # 手工截断期望：蒸发 1 整块后保留 517 token、3 块、尾块 5 token
    assert seq.num_evicted_tokens == BS
    assert seq.retained_tokens == 3 * BS + 5 - BS
    assert seq.num_blocks == 3
    assert seq.last_block_num_tokens == 5
    assert seq.block_table == [table_before[0], table_before[2], table_before[3]]
    # 真实长度与 RoPE 位置不受驱逐影响
    assert seq.num_tokens == 3 * BS + 5


def test_decode_after_eviction_appends_by_retained_length():
    bm = BlockManager(num_blocks=16, block_size=BS)
    seq = prefilled(bm, 3 * BS + 5)
    bm.evict(seq, [1])

    # 尾块还有 251 个空位：以保留长度推导不需要新块（真实长度会高估）
    for _ in range(BS - 5):
        seq.append_token(7)
        assert bm.can_append(seq)
        bm.may_append(seq)
        assert len(seq.block_table) == 3
    assert seq.last_block_num_tokens == BS

    # 保留长度跨块边界：恰好在此刻分配 1 个新块
    seq.append_token(7)
    bm.may_append(seq)
    assert len(seq.block_table) == 4
    assert seq.last_block_num_tokens == 1


def test_deallocate_resets_eviction_bookkeeping():
    bm = BlockManager(num_blocks=16, block_size=BS)
    seq = prefilled(bm, 3 * BS)
    bm.evict(seq, [0])
    bm.deallocate(seq)

    # 抢占后整段重新 prefill：保留长度回到全长，块需求按真实长度计
    assert seq.num_evicted_tokens == 0
    assert seq.retained_tokens == seq.num_tokens
    assert seq.num_blocks == 3
    assert not seq.block_table


def test_serialization_carries_num_evicted_tokens():
    bm = BlockManager(num_blocks=16, block_size=BS)
    seq = prefilled(bm, 3 * BS + 5)
    bm.evict(seq, [1])
    seq.num_scheduled_tokens = 1

    restored = pickle.loads(pickle.dumps(seq))

    # worker 侧槽位与解码上下文长度必须能由保留长度重建
    assert restored.num_evicted_tokens == BS
    assert restored.retained_tokens == seq.retained_tokens
    assert restored.last_block_num_tokens == seq.last_block_num_tokens
    assert restored.block_table == seq.block_table


@pytest.mark.gpu
def test_prepare_prefill_mixed_batch_with_evicted_decode_seq():
    """混合批（prefill + 驱逐后的 decode 序列）走 prepare_prefill 的寻址。

    真实下标寻址会在紧凑化块表上越界（场景 C 并发复现的 bug）；
    KV 可见长度与写槽位必须按保留口径推导，token 与位置保持真实序号。
    """
    from myvllm.engine.model_runner import ModelRunner
    from myvllm.utils.context import get_context, reset_context

    bm = BlockManager(num_blocks=16, block_size=BS)
    decode_seq = prefilled(bm, 3 * BS + 5)
    bm.evict(decode_seq, [1])
    # 混合批中 decode 序列以 num_cached = num_tokens-1、scheduled=1 进入
    decode_seq.num_cached_tokens = decode_seq.num_tokens - 1
    decode_seq.num_scheduled_tokens = 1

    prefill_seq = make_seq(300)
    bm.allocate(prefill_seq, 0)
    prefill_seq.num_scheduled_tokens = 300

    runner = ModelRunner.__new__(ModelRunner)
    runner.block_size = BS
    runner.kv_score_sum = None
    input_ids, positions = ModelRunner.prepare_prefill(runner, [decode_seq, prefill_seq])
    context = get_context()
    torch.cuda.synchronize()

    assert input_ids.tolist() == [decode_seq.last_token, *range(300)]
    assert positions.tolist() == [decode_seq.num_tokens - 1, *range(300)]
    assert context.cu_seqlens_q.tolist() == [0, 1, 301]
    assert context.cu_seqlens_k.tolist() == [0, decode_seq.retained_tokens, decode_seq.retained_tokens + 300]
    assert context.max_seqlen_q == 300
    assert context.max_seqlen_k == decode_seq.retained_tokens
    assert context.query_lengths == (1, 300)
    assert context.block_tables.tolist() == [
        decode_seq.block_table,
        [*prefill_seq.block_table, -1],
    ]

    expected_slot = decode_seq.block_table[-1] * BS + decode_seq.last_block_num_tokens - 1
    expected_prefill_slots = [
        *range(prefill_seq.block_table[0] * BS, (prefill_seq.block_table[0] + 1) * BS),
        *range(prefill_seq.block_table[1] * BS, prefill_seq.block_table[1] * BS + 44),
    ]
    assert context.slot_mapping.tolist() == [expected_slot, *expected_prefill_slots]
    # mixed batch 必须保留一次 model forward，但 attention metadata 分成
    # cache-backed decode 与 fresh prefill；后者不能继承整批 block table。
    assert context.prefill_groups is not None
    assert [(group.query_start, group.query_end) for group in context.prefill_groups] == [
        (0, 1),
        (1, 301),
    ]
    assert context.prefill_groups[0].block_tables is not None
    assert context.prefill_groups[0].block_tables[0].tolist() == decode_seq.block_table
    assert context.prefill_groups[1].block_tables is None
    assert context.prefill_groups[1].cu_seqlens_q.tolist() == [0, 300]
    assert context.prefill_groups[1].cu_seqlens_k.tolist() == [0, 300]
    # decode run 额外带 context_lens：backend 据此改走 decode kernel，避免混批 decode 行
    # 承担 tiled paged prefill「一个 CTA 串完整条 KV」的固定开销。
    assert context.prefill_groups[0].context_lens is not None
    assert context.prefill_groups[0].context_lens.tolist() == [decode_seq.retained_tokens]
    assert context.prefill_groups[1].context_lens is None
    # 位置保持真实序号
    assert positions[0].item() == decode_seq.num_tokens - 1
    reset_context()


@pytest.mark.gpu
def test_prepare_decode_uses_retained_addressing():
    from myvllm.engine.model_runner import ModelRunner
    from myvllm.utils.context import get_context, reset_context

    bm = BlockManager(num_blocks=16, block_size=BS)
    seq = prefilled(bm, 3 * BS + 5)
    bm.evict(seq, [1])

    runner = ModelRunner.__new__(ModelRunner)  # 只用 prepare_decode 的最小依赖
    runner.block_size = BS
    runner.kv_score_sum = None
    input_ids, positions = ModelRunner.prepare_decode(runner, [seq])
    context = get_context()
    torch.cuda.synchronize()

    # RoPE 位置 = 真实序号；上下文长度与槽位 = 保留长度推导（手工截断期望）
    assert input_ids.tolist() == [seq.last_token]
    assert positions.tolist() == [seq.num_tokens - 1]
    assert context.cu_seqlens_q.tolist() == [0, 1]
    assert context.cu_seqlens_k is None
    assert context.max_seqlen_q == 1
    assert context.max_seqlen_k == seq.retained_tokens
    assert context.context_lens.tolist() == [seq.retained_tokens]
    assert context.query_lengths == (1,)
    expected_slot = seq.block_table[-1] * BS + seq.last_block_num_tokens - 1
    assert context.slot_mapping.tolist() == [expected_slot]
    assert context.block_tables.tolist() == [seq.block_table]
    reset_context()


@pytest.mark.gpu
def test_prepare_prefill_keeps_multi_token_draft_metadata():
    from myvllm.engine.model_runner import ModelRunner
    from myvllm.utils.context import get_context, reset_context

    bm = BlockManager(num_blocks=16, block_size=BS)
    seq = prefilled(bm, 3 * BS + 5)
    seq.num_cached_tokens = seq.num_tokens - 1
    seq.stage_drafts([900, 901])
    seq.num_scheduled_tokens = 3

    runner = ModelRunner.__new__(ModelRunner)
    runner.block_size = BS
    input_ids, positions = ModelRunner.prepare_prefill(runner, [seq])
    context = get_context()
    torch.cuda.synchronize()

    assert input_ids.tolist() == [3 * BS + 4, 900, 901]
    assert positions.tolist() == [3 * BS + 4, 3 * BS + 5, 3 * BS + 6]
    assert context.cu_seqlens_q.tolist() == [0, 3]
    assert context.cu_seqlens_k.tolist() == [0, 3 * BS + 7]
    assert context.query_lengths == (3,)
    expected_start = seq.block_table[-1] * BS + 4
    assert context.slot_mapping.tolist() == [expected_start, expected_start + 1, expected_start + 2]
    assert context.block_tables.tolist() == [seq.block_table]
    assert context.prefill_groups is None
    reset_context()
