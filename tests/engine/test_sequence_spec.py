import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import myvllm.engine.sequence as sequence_module
from myvllm.engine.sequence import Sequence
from myvllm.sampling_params import SamplingParams


def make_seq(tokens):
    return Sequence(tokens, SamplingParams(temperature=1.0, ignore_eos=True))


def test_default_sampling_params_are_created_per_sequence(monkeypatch):
    created = []

    def make_params():
        params = SamplingParams()
        created.append(params)
        return params

    monkeypatch.setattr(sequence_module, "SamplingParams", make_params)
    Sequence([1])
    Sequence([2])
    assert len(created) == 2
    assert created[0] is not created[1]


def test_stage_then_drop_restores_state():
    seq = make_seq([1, 2, 3])
    seq.stage_drafts([9, 8])
    assert seq.token_ids == [1, 2, 3, 9, 8]
    assert seq.num_tokens == 5
    assert seq.last_token == 8
    assert seq.draft_tokens == [9, 8]
    seq.drop_drafts()
    assert seq.token_ids == [1, 2, 3]
    assert seq.num_tokens == 3
    assert seq.last_token == 3
    assert seq.draft_tokens == []


def test_commit_partial_accept_rolls_back_rejected():
    seq = make_seq([1, 2, 3])  # t_L = 3
    seq.stage_drafts([9, 8, 7])  # 提案 3 个
    # 接受 d1=9，纠正 c=5（拒 d2）
    seq.commit_verified([9, 5])
    assert seq.token_ids == [1, 2, 3, 9, 5]
    assert seq.num_tokens == 5
    assert seq.last_token == 5
    assert seq.draft_tokens == []


def test_commit_all_accepted_plus_bonus():
    seq = make_seq([1, 2, 3])
    seq.stage_drafts([9, 8])
    seq.commit_verified([9, 8, 4])  # 全接受 + bonus
    assert seq.token_ids == [1, 2, 3, 9, 8, 4]
    assert seq.num_tokens == 6


def test_commit_empty_draft_is_plain_decode():
    seq = make_seq([1, 2, 3])
    seq.stage_drafts([])
    seq.commit_verified([7])
    assert seq.token_ids == [1, 2, 3, 7]
    assert seq.num_tokens == 4
