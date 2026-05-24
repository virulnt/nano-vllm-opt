import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from myvllm.engine.scheduler import Scheduler
from myvllm.engine.sequence import Sequence, SequenceStatus
from myvllm.engine.speculative import (
    NgramProposer,
    max_speculative_drafts_before_eviction_boundary,
)
from myvllm.sampling_params import SamplingParams

BS = 256


def make_sched(
    spec=True,
    k=4,
    max_tokens_budget=1024,
    num_blocks=64,
    method="ngram",
    block_size=BS,
    eviction=False,
):
    Sequence.block_size = block_size
    cfg = SimpleNamespace(
        max_num_seqs=8, max_num_batched_tokens=max_tokens_budget, eos=-1,
        kvcache_block_size=block_size, num_kvcache_blocks=num_blocks,
        speculative=spec, speculative_method=method,
        num_speculative_tokens=k, ngram_max=3, ngram_min=2,
        kv_eviction_budget_tokens=block_size * 4 if eviction else None,
    )
    return Scheduler(cfg)


def add_decode_seq(sched, tokens, next_token, max_tokens=1000):
    """prefill `tokens`，再喂 next_token 让其进入 decode 阶段。
    next_token 选得让 token 历史出现可匹配的重复后缀，以便 proposer 产出 draft。"""
    sp = SamplingParams(temperature=1.0, max_tokens=max_tokens, ignore_eos=True)
    seq = Sequence(tokens, sp)
    sched.add(seq)
    seqs, _ = sched.schedule()                   # prefill
    sched.postprocess_speculative(seqs, [[next_token]])
    return seq


def test_prefill_commit_rows_cover_all_query_rows_not_verify_output():
    sched = make_sched(spec=True, k=3)
    seq = Sequence([1, 2, 3, 4, 5])
    sched.add(seq)
    seqs, _ = sched.schedule()
    query_rows = seq.num_scheduled_tokens

    commit_rows = sched.postprocess_speculative(seqs, [[]])

    assert commit_rows == {seq.seq_id: query_rows}


def test_schedule_stages_draft_when_repetition():
    sched = make_sched(spec=True, k=3)
    # prompt [5,6,7,5,6] + 生成 7 → 历史 [5,6,7,5,6,7]，后缀 [5,6,7] 命中 index 0
    seq = add_decode_seq(sched, [5, 6, 7, 5, 6], 7)
    seqs, _ = sched.schedule()
    assert seq in seqs
    assert len(seq.draft_tokens) >= 1              # 提出了 draft
    assert seq.num_scheduled_tokens == 1 + len(seq.draft_tokens)


def test_postprocess_partial_accept_kv_invariant():
    sched = make_sched(spec=True, k=3)
    seq = add_decode_seq(sched, [5, 6, 7, 5, 6], 7)
    seqs, _ = sched.schedule()
    L = seq.num_cached_tokens                       # 提交前 cached
    d = len(seq.draft_tokens)
    assert d >= 1
    # 接受 1 个 draft + 1 纠正（a=1）
    accepted = [seq.draft_tokens[0], 999]
    commit_rows = sched.postprocess_speculative(seqs, [accepted])
    assert commit_rows == {seq.seq_id: len(accepted)}
    assert seq.num_tokens == seq.num_cached_tokens + 1          # 不变量
    assert seq.num_cached_tokens == L + len(accepted)           # +2
    assert seq.draft_tokens == []
    assert seq.token_ids[-1] == 999


def test_postprocess_all_accepted_advances_by_k_plus_1():
    sched = make_sched(spec=True, k=2)
    seq = add_decode_seq(sched, [5, 6, 7, 5, 6], 7)
    before = seq.num_completion_tokens              # 本步前完成数（未受 stage 污染）
    seqs, _ = sched.schedule()
    d = len(seq.draft_tokens)
    assert d >= 1
    accepted = list(seq.draft_tokens) + [111]       # 全接受 + bonus
    sched.postprocess_speculative(seqs, [accepted])
    assert seq.num_completion_tokens == before + len(accepted)
    assert seq.num_tokens == seq.num_cached_tokens + 1


def test_max_tokens_truncates_accepted():
    sched = make_sched(spec=True, k=3)
    # prompt 长度 5，max_tokens=2；生成 7 后历史 [5,6,7,5,6,7]，decode 步可提 draft
    seq = add_decode_seq(sched, [5, 6, 7, 5, 6], 7, max_tokens=2)
    assert not seq.is_finished                          # completion=1 < 2
    seqs, _ = sched.schedule()                          # decode，stage draft
    d = len(seq.draft_tokens)
    assert d >= 1
    commit_rows = sched.postprocess_speculative(
        seqs, [[9, 8, 7, 6][:d + 1]]
    )  # 想接受多个 → 截断到 max
    assert commit_rows == {seq.seq_id: 0}               # finished blocks 已释放
    assert seq.num_completion_tokens == 2               # 被 max_tokens 截断
    assert seq.token_ids[-1] == 9
    assert seq.is_finished


def test_schedule_falls_back_to_shared_corpus_when_self_has_no_repeat():
    sched = make_sched(spec=True, k=4)
    # 模拟另一条序列早前贡献的语料：上下文 [4,5,6] 后面接 777
    sched.corpus.record([100, 4, 5, 6, 777])
    # 本序列自身历史 [1,2,3,4,5,6] 全不重复，自身 proposer 找不到任何 draft
    seq = add_decode_seq(sched, [1, 2, 3, 4, 5], 6)
    seqs, _ = sched.schedule()
    assert seq in seqs
    assert seq.draft_tokens == [777]        # 靠共享语料命中，不是自身历史


def test_decode_commit_records_into_shared_corpus():
    sched = make_sched(spec=True, k=4)
    add_decode_seq(sched, [1, 2, 3, 4], 5)         # 自身历史全不重复，不触发 draft
    seqs, _ = sched.schedule()
    sched.postprocess_speculative(seqs, [[111]])
    # 提交后，共享语料应该能查到刚生成的延续，供其它序列复用。
    assert sched.corpus.lookup([1, 2, 3, 4, 5]) == [111]


def test_default_method_is_ngram():
    sched = make_sched(spec=True)
    assert isinstance(sched.proposer, NgramProposer)


def test_eagle3_method_constructs_without_cpu_proposer():
    # eagle3 的 draft 只能在 worker 侧算（需要目标前向的融合特征），调度器
    # 不为它构造任何 CPU 提案器，也没有共享语料——这两者是 ngram 专属的。
    sched = make_sched(spec=True, method="eagle3")
    assert sched.proposer is None
    assert sched.corpus is None
    assert sched.speculative_method == "eagle3"


def test_eviction_boundary_draft_limit_matrix():
    block_size = 16
    for retained in (1, 14, 15, 16, 17, 31, 32):
        distance = block_size - retained % block_size
        for configured_k in (1, 4, 16, 32):
            staged = max_speculative_drafts_before_eviction_boundary(
                retained, block_size, configured_k
            )
            assert 0 <= staged <= configured_k
            assert 1 + staged <= distance


def test_eviction_closure_without_draft_may_defer_uncached_tail_block():
    sched = make_sched(method="ngram", block_size=16, eviction=True, k=4)
    seq = Sequence(list(range(16)))
    seq.status = SequenceStatus.RUNNING
    seq.is_prefill = False
    sched.block_manager.allocate(seq, 0)
    seq.num_cached_tokens = 15
    sched.running.append(seq)

    scheduled, _ = sched.schedule()
    assert seq.draft_tokens == []
    assert len(seq.block_table) == 1

    commit_rows = sched.postprocess_speculative(scheduled, [[17]])

    assert commit_rows == {seq.seq_id: 1}
    assert seq.retained_tokens == 17
    assert seq.num_cached_tokens == 16
    assert len(seq.block_table) == 1
    assert seq.num_blocks == 2


def test_eagle3_eviction_schedule_uses_dynamic_k_and_zero_at_closure():
    for retained, expected_drafts in ((14, 1), (15, 0), (16, 4), (17, 4), (31, 0)):
        sched = make_sched(method="eagle3", block_size=16, eviction=True, k=4)
        seq = Sequence(list(range(retained)))
        seq.status = SequenceStatus.RUNNING
        seq.is_prefill = False
        sched.block_manager.allocate(seq, 0)
        seq.num_cached_tokens = retained - 1
        sched.running.append(seq)

        scheduled, _ = sched.schedule()

        assert scheduled == [seq]
        assert len(seq.draft_tokens) == expected_drafts
        assert seq.num_scheduled_tokens == 1 + expected_drafts


def test_eagle3_method_without_speculative_is_inert():
    # speculative=False 时行为与 method 取值无关，不触发 eagle3 校验。
    sched = make_sched(spec=False, method="eagle3")
    assert sched.proposer is None
    assert sched.corpus is None
