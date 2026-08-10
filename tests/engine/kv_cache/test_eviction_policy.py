"""块级 PagedEviction 的触发、候选保护与 page-mean 选择测试。"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pytest
import torch

from myvllm.engine.block_manager import BlockManager
from myvllm.engine.eviction import PagedEvictionRunner
from myvllm.engine.sequence import Sequence
from myvllm.sampling_params import SamplingParams

BS = 256
NUM_BLOCKS = 16


def make_runner(
    bm,
    scores,
    budget_blocks=4,
    recent_window=2,
    strategy="score",
):
    if scores.ndim == 1:
        scores = scores[:, None, None].expand(-1, BS, 1)
    return PagedEvictionRunner(
        bm,
        BS,
        budget_blocks * BS,
        recent_window,
        lambda: scores,
        strategy=strategy,
    )


def make_decoded_seq(bm, prompt_tokens, completion_tokens):
    """构造完成 prefill 并追加若干 completion 的运行中序列。"""
    Sequence.block_size = BS
    seq = Sequence(
        list(range(prompt_tokens)),
        SamplingParams(temperature=1.0, ignore_eos=True),
    )
    for _ in range(completion_tokens):
        seq.append_token(9)
    bm.allocate(seq, 0)
    seq.num_cached_tokens = seq.num_tokens
    seq.is_prefill = False
    return seq


def test_candidates_exclude_recent_pages_and_open_tail():
    bm = BlockManager(NUM_BLOCKS, BS)
    runner = make_runner(bm, torch.zeros(NUM_BLOCKS))

    # 尾块未封闭：近期 2 个已封闭块与未封闭尾块受保护。
    seq = make_decoded_seq(bm, 5 * BS + 100, 1)
    assert runner.candidates(seq) == [0, 1, 2]

    # 尾块恰好封闭：保护后缀只剩近期窗口。
    bm2 = BlockManager(NUM_BLOCKS, BS)
    seq2 = make_decoded_seq(bm2, 6 * BS - 1, 1)
    assert runner.candidates(seq2) == [0, 1, 2, 3]


def test_prefill_closeout_evicts_to_budget_by_lowest_page_mean():
    bm = BlockManager(NUM_BLOCKS, BS)
    scores = torch.zeros(NUM_BLOCKS)
    runner = make_runner(bm, scores, budget_blocks=4)
    seq = make_decoded_seq(bm, 5 * BS + 100, 1)
    first, second = seq.block_table[:2]
    scores[first] = -2.0
    scores[second] = -1.0
    survivors_expected = seq.block_table[2:]

    runner.step([seq])

    assert seq.block_table == survivors_expected
    assert runner.stats.prefill_evictions == 1
    assert runner.stats.evicted_blocks == 2
    assert runner.stats.freed_blocks == 2
    assert seq.num_evicted_tokens == 2 * BS


def test_decode_closure_evicts_single_lowest_page():
    bm = BlockManager(NUM_BLOCKS, BS)
    scores = torch.zeros(NUM_BLOCKS)
    runner = make_runner(bm, scores, budget_blocks=4)
    seq = make_decoded_seq(bm, 5 * BS - 2, 2)
    scores[seq.block_table[2]] = -1.0
    victim = seq.block_table[2]

    runner.step([seq])

    assert len(seq.block_table) == 4
    assert victim not in seq.block_table
    assert runner.stats.decode_evictions == 1
    assert runner.stats.evicted_blocks == 1


def test_no_trigger_between_closures_or_under_budget():
    bm = BlockManager(NUM_BLOCKS, BS)
    runner = make_runner(bm, torch.zeros(NUM_BLOCKS), budget_blocks=4)

    seq = make_decoded_seq(bm, 6 * BS - 2, 3)
    runner.step([seq])
    assert len(seq.block_table) == 7

    bm2 = BlockManager(NUM_BLOCKS, BS)
    runner2 = make_runner(bm2, torch.zeros(NUM_BLOCKS), budget_blocks=8)
    seq2 = make_decoded_seq(bm2, 6 * BS - 1, 1)
    runner2.step([seq2])
    assert len(seq2.block_table) == 6
    assert runner2.stats.evicted_blocks == 0


def test_mid_chunk_prefill_never_triggers():
    bm = BlockManager(NUM_BLOCKS, BS)
    runner = make_runner(bm, torch.zeros(NUM_BLOCKS), budget_blocks=4)
    seq = make_decoded_seq(bm, 6 * BS, 0)
    runner.step([seq])
    assert len(seq.block_table) == 6
    assert runner.stats.evicted_blocks == 0


def test_oldest_strategy_is_sliding_window_baseline():
    bm = BlockManager(NUM_BLOCKS, BS)
    scores = torch.zeros(NUM_BLOCKS)
    runner = make_runner(bm, scores, budget_blocks=5, strategy="oldest")
    seq = make_decoded_seq(bm, 5 * BS + 100, 1)
    oldest = seq.block_table[0]
    scores[oldest] = 100.0

    runner.step([seq])

    assert oldest not in seq.block_table
    assert len(seq.block_table) == 5


def test_page_score_is_plain_token_head_mean():
    bm = BlockManager(NUM_BLOCKS, BS)
    scores = torch.full((NUM_BLOCKS, BS, 2), 100.0, dtype=torch.float32)
    runner = make_runner(bm, scores, budget_blocks=5)
    seq = make_decoded_seq(bm, 5 * BS + 100, 1)
    uniform, spiky = seq.block_table[0], seq.block_table[1]
    scores[uniform] = 1.0
    scores[spiky] = 0.0
    scores[spiky, :4] = 10.0

    runner.step([seq])

    # arithmetic mean: spiky=40/BS < uniform=1，故尖峰块被逐。
    assert spiky not in seq.block_table
    assert uniform in seq.block_table


def test_runner_rejects_budget_smaller_than_protected_suffix():
    bm = BlockManager(NUM_BLOCKS, BS)
    with pytest.raises(AssertionError):
        make_runner(bm, torch.zeros(NUM_BLOCKS), budget_blocks=2, recent_window=2)


def test_config_rejects_invalid_eviction_combinations():
    from myvllm.config import Config

    model = os.environ.get(
        "MYVLLM_TEST_MODEL_4B", os.path.expanduser("~/huggingface/Qwen3-4B")
    )
    if not os.path.isdir(model):
        pytest.skip("需要本地模型目录")

    # 驱逐开关覆盖仓库全部规范 KV payload：原精度（随模型为 FP16/BF16）及 INT8/FP8。
    for kvcache_dtype in ("fp16", "int8", "fp8_per_token_head"):
        config = Config(model, kvcache_dtype=kvcache_dtype, kv_eviction_budget_tokens=2048)
        assert config.kv_eviction_budget_tokens == 2048
    with pytest.raises(AssertionError):
        Config(model, kvcache_dtype="int8", kv_eviction_budget_tokens=2001)
    with pytest.raises(AssertionError, match="tp=1"):
        Config(
            model,
            kvcache_dtype="int8",
            kv_eviction_budget_tokens=2048,
            tensor_parallel_size=2,
        )
    with pytest.raises(AssertionError, match="recent window"):
        Config(model, kvcache_dtype="int8", kv_eviction_budget_tokens=512)

    for kvcache_dtype in ("int8", "fp8_per_token_head"):
        for strategy in ("score", "oldest"):
            combined = Config(
                model,
                kvcache_dtype=kvcache_dtype,
                kv_eviction_budget_tokens=2048,
                kv_eviction_strategy=strategy,
                speculative=True,
                speculative_method="ngram",
            )
            assert combined.speculative
            assert combined.tensor_parallel_size == 1

    # 上述三档均可构造；backend 与 score store 的实际数值路径由 kernel 用例覆盖。
