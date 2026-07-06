"""PagedEviction + speculative 的 query score transaction 生命周期测试。"""

import pytest
import torch

from myvllm.engine.llm_engine import LLMEngine
from myvllm.engine.model_runner import (
    EvictionScoreSpan,
    ModelRunner,
    PendingEvictionScore,
)
from myvllm.engine.sequence import Sequence
from myvllm.utils.context import get_context, reset_context, set_context


def _runner_with_pending(delta, slots, spans, *, blocks=4, block_size=16):
    runner = ModelRunner.__new__(ModelRunner)
    runner.block_size = block_size
    runner.kv_score_sum = torch.zeros(blocks, dtype=torch.float32)
    runner._pending_eviction_score = PendingEvictionScore(
        torch.tensor(delta, dtype=torch.float32),
        torch.tensor(slots, dtype=torch.int32),
        tuple(spans),
    )
    return runner


def test_reset_context_clears_query_score_delta():
    delta = torch.ones(3, dtype=torch.float32)
    set_context(True, kv_score_delta=delta)
    assert get_context().kv_score_delta is delta

    reset_context()

    assert get_context().kv_score_delta is None


def test_all_accepted_transaction_matches_direct_block_aggregation():
    spans = (
        EvictionScoreSpan(1, 0, 3, False),
        EvictionScoreSpan(2, 3, 2, True),
    )
    runner = _runner_with_pending(
        [1.0, 2.0, 3.0, 4.0, 5.0], [0, 1, 17, 18, 33], spans
    )

    runner.commit_speculative_scores({1: 3, 2: 2})

    expected = torch.tensor([3.0, 7.0, 5.0, 0.0])
    assert torch.equal(runner.kv_score_sum, expected)
    assert runner._pending_eviction_score is None


def test_partial_rejection_and_invalid_slot_only_commit_selected_prefix():
    spans = (
        EvictionScoreSpan(10, 0, 4, False),
        EvictionScoreSpan(20, 4, 2, True),
    )
    runner = _runner_with_pending(
        [1.0, 2.0, 100.0, 200.0, 3.0, 4.0],
        [0, -1, 16, 17, 18, 19],
        spans,
    )

    runner.commit_speculative_scores({10: 2, 20: 2})

    # decode 的 rejected 尾行未提交，slot=-1 也不进入正式表；prefill 两行全提交。
    assert torch.equal(runner.kv_score_sum, torch.tensor([1.0, 7.0, 0.0, 0.0]))


@pytest.mark.parametrize(
    "commit_rows",
    [
        {1: 1},
        {1: -1, 2: 0},
        {1: 3, 2: 0},
        {1: True, 2: 0},
    ],
)
def test_invalid_commit_metadata_raises_and_clears_pending(commit_rows):
    spans = (EvictionScoreSpan(1, 0, 2, False), EvictionScoreSpan(2, 2, 1, True))
    runner = _runner_with_pending([1.0, 2.0, 3.0], [0, 1, 2], spans)

    with pytest.raises(ValueError):
        runner.commit_speculative_scores(commit_rows)

    assert runner._pending_eviction_score is None


def test_missing_or_repeated_transaction_is_explicit_error():
    runner = ModelRunner.__new__(ModelRunner)
    runner._pending_eviction_score = None

    with pytest.raises(RuntimeError, match="没有可提交"):
        runner.commit_speculative_scores({})
    runner.assert_no_pending_speculative_scores()


def test_engine_orders_scheduler_commit_before_score_commit_and_eviction():
    events = []
    seq = Sequence([1])
    seq.is_prefill = False
    seq.num_scheduled_tokens = 1

    class FakeScheduler:
        speculative = True

        @staticmethod
        def schedule():
            return [seq], False

        @staticmethod
        def drain_dead_seq_ids():
            return []

        @staticmethod
        def postprocess_speculative(seqs, accepted):
            events.append("scheduler_commit")
            return {seq.seq_id: 1}

    class FakeRunner:
        @staticmethod
        def call(method, *args):
            events.append(method)
            if method == "run_speculative":
                return [[2]]
            return None

    class FakeEviction:
        @staticmethod
        def step(seqs):
            events.append("eviction")

    engine = LLMEngine.__new__(LLMEngine)
    engine.scheduler = FakeScheduler()
    engine.model_runner = FakeRunner()
    engine.eviction = FakeEviction()
    engine.eos = -1

    engine.step()

    assert events == [
        "run_speculative",
        "scheduler_commit",
        "commit_speculative_scores",
        "assert_no_pending_speculative_scores",
        "eviction",
    ]


def test_eviction_guard_rejects_pending_transaction_and_discard_recovers():
    spans = (EvictionScoreSpan(1, 0, 1, False),)
    runner = _runner_with_pending([1.0], [0], spans)

    with pytest.raises(RuntimeError, match="PagedEviction"):
        runner.assert_no_pending_speculative_scores()
    runner.discard_speculative_scores()
    runner.assert_no_pending_speculative_scores()
