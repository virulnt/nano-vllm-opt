import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from myvllm.engine.scheduler import Scheduler
from myvllm.engine.sequence import Sequence
from myvllm.sampling_params import SamplingParams

BS = 256


def make_sched(spec=True, k=4, max_tokens_budget=1024, num_blocks=64):
    Sequence.block_size = BS
    cfg = SimpleNamespace(
        max_num_seqs=8, max_num_batched_tokens=max_tokens_budget, eos=-1,
        kvcache_block_size=BS, num_kvcache_blocks=num_blocks,
        speculative=spec, num_speculative_tokens=k, ngram_max=3, ngram_min=2,
    )
    return Scheduler(cfg)


def add_decode_seq(sched, tokens, next_token, max_tokens=1000):
    """prefill `tokens`，再喂 next_token 让其进入 decode 阶段。
    next_token 选得让 token 历史出现可匹配的重复后缀，以便 proposer 产出 draft。"""
    sp = SamplingParams(temperature=1.0, max_tokens=max_tokens, ignore_eos=True)
    seq = Sequence(tokens, sp)
    sched.add(seq)
    seqs, is_prefill = sched.schedule()          # prefill
    sched.postprocess_speculative(seqs, [[next_token]])
    return seq


def test_schedule_stages_draft_when_repetition():
    sched = make_sched(spec=True, k=3)
    # prompt [5,6,7,5,6] + 生成 7 → 历史 [5,6,7,5,6,7]，后缀 [5,6,7] 命中 index 0
    seq = add_decode_seq(sched, [5, 6, 7, 5, 6], 7)
    seqs, is_prefill = sched.schedule()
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
    sched.postprocess_speculative(seqs, [accepted])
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
    sched.postprocess_speculative(seqs, [[9, 8, 7, 6][:d + 1]])  # 想接受多个 → 截断到 max
    assert seq.num_completion_tokens == 2               # 被 max_tokens 截断
    assert seq.token_ids[-1] == 9
    assert seq.is_finished
