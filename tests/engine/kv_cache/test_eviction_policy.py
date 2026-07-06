"""块级 PagedEviction 触发与候选选择单测（阶段四 T4，纯 CPU）。

覆盖 spec 3.1（两阶段触发）、3.3（保护规则与优先级）、3.4（保护优先于
预算）与第五节 T4 判据。分数用假 float32 张量注入，不依赖 CUDA。
"""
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
    bm, scores, budget_blocks=4, recent_window=2, protect_sink=True, strategy="score"
):
    return PagedEvictionRunner(
        bm,
        BS,
        budget_blocks * BS,
        recent_window,
        protect_sink,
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


def test_candidates_respect_protection_priority():
    bm = BlockManager(NUM_BLOCKS, BS)
    scores = torch.zeros(NUM_BLOCKS)
    runner = make_runner(bm, scores)

    # 尾块未封闭：沉没块 + 近期 2 已封闭块 + 未封闭尾块受保护
    seq = make_decoded_seq(bm, 5 * BS + 100, 1)  # 6 块，尾块 101 token
    assert runner.candidates(seq) == [1, 2]

    # 尾块恰好封闭：保护后缀只剩近期窗口
    bm2 = BlockManager(NUM_BLOCKS, BS)
    seq2 = make_decoded_seq(bm2, 6 * BS - 1, 1)  # 6 块，尾块满
    assert runner.candidates(seq2) == [1, 2, 3]


def test_candidates_sink_ablation_matches_paper_behavior():
    bm = BlockManager(NUM_BLOCKS, BS)
    runner = make_runner(bm, torch.zeros(NUM_BLOCKS), protect_sink=False)
    seq = make_decoded_seq(bm, 5 * BS + 100, 1)
    # 论文原始行为：无沉没块保护，块 0 进入候选
    assert runner.candidates(seq) == [0, 1, 2]


def test_prefill_closeout_evicts_to_budget_by_lowest_score():
    bm = BlockManager(NUM_BLOCKS, BS)
    scores = torch.arange(NUM_BLOCKS, dtype=torch.float32)
    runner = make_runner(bm, scores, budget_blocks=4)
    seq = make_decoded_seq(bm, 5 * BS + 100, 1)  # 6 块 > 预算 4，收口驱逐 2
    survivors_expected = [seq.block_table[0]] + seq.block_table[3:]

    runner.step([seq])

    # 候选 [1,2] 分数低者先逐；此处两者都需驱逐
    assert len(seq.block_table) == 4
    assert seq.block_table == survivors_expected
    assert runner.stats.prefill_evictions == 1
    assert runner.stats.evicted_blocks == 2
    assert runner.stats.freed_blocks == 2  # 独占块驱逐即回收
    assert seq.num_evicted_tokens == 2 * BS


def test_decode_closure_evicts_single_lowest_block():
    bm = BlockManager(NUM_BLOCKS, BS)
    scores = torch.zeros(NUM_BLOCKS)
    runner = make_runner(bm, scores, budget_blocks=4)
    # 稳态：5 块恰好超预算 1、尾块封闭、completion=2 → 解码期单块驱逐；
    # 压低候选 [2] 的分数使其成为受害者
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

    # 超预算但尾块未封闭且非收口时刻：不驱逐（每 256 步一次）
    seq = make_decoded_seq(bm, 6 * BS - 2, 3)  # 1537 token = 7 块，尾块 1 token
    runner.step([seq])
    assert len(seq.block_table) == 7

    # 预算内：任何时机都不驱逐
    bm2 = BlockManager(NUM_BLOCKS, BS)
    runner2 = make_runner(bm2, torch.zeros(NUM_BLOCKS), budget_blocks=8)
    seq2 = make_decoded_seq(bm2, 6 * BS - 1, 1)
    runner2.step([seq2])
    assert len(seq2.block_table) == 6
    assert runner2.stats.evicted_blocks == 0


def test_protection_takes_precedence_over_budget():
    bm = BlockManager(NUM_BLOCKS, BS)
    runner = make_runner(bm, torch.zeros(NUM_BLOCKS), budget_blocks=2)
    # 5 块超预算 3，但候选只有 [1]：保护优先，只驱逐 1 块并记录缺口
    seq = make_decoded_seq(bm, 4 * BS + 100, 1)

    runner.step([seq])

    assert len(seq.block_table) == 4
    assert runner.stats.evicted_blocks == 1
    assert runner.stats.protection_shortfalls == 1


def test_mid_chunk_prefill_never_triggers():
    bm = BlockManager(NUM_BLOCKS, BS)
    runner = make_runner(bm, torch.zeros(NUM_BLOCKS), budget_blocks=2)
    seq = make_decoded_seq(bm, 6 * BS, 0)  # completion=0：chunked prefill 中间态
    runner.step([seq])
    assert len(seq.block_table) == 6
    assert runner.stats.evicted_blocks == 0


def test_oldest_strategy_ignores_scores():
    """对照组基线：oldest 策略按最旧候选驱逐，分数不参与。

    protect_sink=True 即 StreamingLLM 块级等价物；False 即滑动窗口。
    """
    bm = BlockManager(NUM_BLOCKS, BS)
    scores = torch.zeros(NUM_BLOCKS)
    runner = make_runner(bm, scores, budget_blocks=5, strategy="oldest")
    seq = make_decoded_seq(bm, 5 * BS + 100, 1)  # 6 块超预算 1，候选 [1,2]
    scores[seq.block_table[2]] = -100.0  # 分数即使更低也不该被 oldest 选中
    oldest, low_score = seq.block_table[1], seq.block_table[2]

    runner.step([seq])

    assert oldest not in seq.block_table
    assert low_score in seq.block_table
    assert len(seq.block_table) == 5

    bm2 = BlockManager(NUM_BLOCKS, BS)
    runner2 = make_runner(
        bm2, torch.zeros(NUM_BLOCKS), budget_blocks=4, strategy="oldest",
        protect_sink=False,
    )
    seq2 = make_decoded_seq(bm2, 5 * BS + 100, 1)
    sink = seq2.block_table[0]
    runner2.step([seq2])
    # 滑动窗口：沉没块不受保护，作为最旧者最先被逐
    assert sink not in seq2.block_table


def test_config_rejects_invalid_eviction_combinations():
    import os

    from myvllm.config import Config

    model = os.environ.get(
        "MYVLLM_TEST_MODEL_4B", os.path.expanduser("~/huggingface/Qwen3-4B")
    )
    if not os.path.isdir(model):
        pytest.skip("需要本地模型目录")
    # 预算开启必须是 per-token-head 8-bit KV。
    with pytest.raises(AssertionError, match="8-bit"):
        Config(model, kv_eviction_budget_tokens=2048)
    # 预算必须整除块大小（2001 相对默认 block_size=16 不整除；256 时代用的 2000
    # 在 16 下已整除，改用不整除 16 的值）
    with pytest.raises(AssertionError):
        Config(model, kvcache_dtype="int8", kv_eviction_budget_tokens=2001)
    # tp>1 仍缺少跨卡 score transaction 聚合，必须明确拒绝。
    with pytest.raises(AssertionError, match="tp=1"):
        Config(
            model,
            kvcache_dtype="int8",
            kv_eviction_budget_tokens=2048,
            tensor_parallel_size=2,
        )
    # 单卡 ngram 组合对两种 8-bit KV 和两种 victim strategy 都显式放行。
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
    config = Config(model, kvcache_dtype="int8", kv_eviction_budget_tokens=2048)
    assert config.kv_eviction_budget_tokens == 2048
    fp8_config = Config(
        model, kvcache_dtype="fp8_per_token_head", kv_eviction_budget_tokens=2048
    )
    assert fp8_config.kv_eviction_budget_tokens == 2048
