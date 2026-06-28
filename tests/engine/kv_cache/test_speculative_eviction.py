"""PagedEviction + speculative 的幂等 score 与开放尾块边界测试。"""

from types import SimpleNamespace

import torch

from myvllm.engine.eviction import PagedEvictionRunner
from myvllm.engine.llm_engine import LLMEngine
from myvllm.engine.scheduler import Scheduler
from myvllm.engine.sequence import Sequence, SequenceStatus
from myvllm.sampling_params import SamplingParams
from myvllm.utils.context import get_context, reset_context, set_context
from operators.kv_cache.pytorch import scatter_int8_reference


def _cache(*, blocks=2, block_size=16, heads=2, head_dim=8):
    k = torch.zeros(blocks, block_size, heads, head_dim, dtype=torch.int8)
    v = torch.zeros_like(k)
    ks = torch.zeros(blocks, block_size, heads, dtype=torch.float32)
    vs = torch.zeros_like(ks)
    return k, v, ks, vs


def test_context_has_no_speculative_score_transaction_state():
    set_context(True, slot_mapping=torch.tensor([0], dtype=torch.int32))
    try:
        assert not hasattr(get_context(), "kv_score_delta")
    finally:
        reset_context()


def test_rejected_physical_tail_score_is_overwritten_by_later_write():
    torch.manual_seed(2)
    slots = torch.tensor([4, 5, 6], dtype=torch.int32)
    draft_key = torch.randn(3, 2, 8, dtype=torch.float16)
    draft_value = torch.randn_like(draft_key)
    real_key = torch.randn_like(draft_key)
    real_value = torch.randn_like(draft_key)
    rewritten_cache = _cache()
    direct_cache = _cache()
    rewritten_score = torch.full((2, 16, 2), -7.0)
    direct_score = rewritten_score.clone()

    scatter_int8_reference(
        draft_key,
        draft_value,
        slots,
        *rewritten_cache,
        score_sum=rewritten_score,
        layer_id=0,
    )
    scatter_int8_reference(
        real_key,
        real_value,
        slots,
        *rewritten_cache,
        score_sum=rewritten_score,
        layer_id=0,
    )
    scatter_int8_reference(
        real_key,
        real_value,
        slots,
        *direct_cache,
        score_sum=direct_score,
        layer_id=0,
    )

    for rewritten, direct in zip(rewritten_cache, direct_cache):
        assert torch.equal(rewritten, direct)
    assert torch.equal(rewritten_score, direct_score)


def test_open_tail_is_not_an_eviction_candidate():
    seq = Sequence([1] * 33)
    seq.block_table = [4, 5, 6]
    seq.num_cached_tokens = 33
    runner = PagedEvictionRunner(
        block_manager=object(),
        block_size=16,
        budget_tokens=16,
        recent_window=0,
        score_provider=lambda: torch.zeros(8, 16, 2),
    )

    assert runner.candidates(seq) == [0, 1]


def test_partial_rejection_tail_is_unhashed_until_closure_then_prefix_shareable():
    Sequence.block_size = 16
    config = SimpleNamespace(
        max_num_seqs=4,
        max_num_batched_tokens=128,
        eos=-1,
        kvcache_block_size=16,
        num_kvcache_blocks=16,
        speculative=True,
        speculative_method="eagle3",
        num_speculative_tokens=4,
        ngram_max=3,
        ngram_min=2,
        ngram_corpus_max_entries=128,
        kv_eviction_budget_tokens=64,
    )
    scheduler = Scheduler(config)
    params = SamplingParams(temperature=1.0, max_tokens=100, ignore_eos=True)
    seq = Sequence(([5, 6, 7] * 4) + [5, 6], params)
    seq.status = SequenceStatus.RUNNING
    seq.is_prefill = False
    scheduler.block_manager.allocate(seq, 0)
    seq.num_cached_tokens = 13
    scheduler.running.append(seq)

    scheduled, _ = scheduler.schedule()
    assert len(seq.draft_tokens) == 1
    scheduler.postprocess_speculative(scheduled, [[900]])
    first_block = scheduler.block_manager.blocks[seq.block_table[0]]
    assert first_block.hash == -1

    scheduled, _ = scheduler.schedule()
    assert seq.draft_tokens == []  # 距 closure 只剩一个 query 行，不能再预留 draft。
    scheduler.postprocess_speculative(scheduled, [[901]])
    assert first_block.hash == -1

    scheduled, _ = scheduler.schedule()
    assert seq.draft_tokens  # block 0 本步封闭；更远 draft 只落在开放 block 1。
    scheduler.postprocess_speculative(scheduled, [[902]])
    assert first_block.hash != -1
    assert scheduler.block_manager.hash_to_block_id[first_block.hash] == first_block.block_id
    assert scheduler.block_manager.blocks[seq.block_table[1]].hash == -1

    runner = PagedEvictionRunner(
        scheduler.block_manager,
        16,
        16,
        0,
        lambda: torch.zeros(16, 16, 1),
    )
    assert runner.candidates(seq) == [0]

    prefix = Sequence(seq.token_ids[:16] + [777], params)
    cached_blocks = scheduler.block_manager.can_allocate(prefix)
    assert cached_blocks == 1
    scheduler.block_manager.allocate(prefix, cached_blocks)
    assert prefix.block_table[0] == first_block.block_id
    assert first_block.ref_count == 2


def test_engine_runs_scheduler_commit_then_eviction_without_score_transaction():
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

    assert events == ["run_speculative", "scheduler_commit", "eviction"]
