import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from myvllm.engine.speculative import rejection_verify
from myvllm.layers.sampler import Sampler

S = Sampler()


def onehot(idx, v):
    p = torch.zeros(v)
    p[idx] = 1.0
    return p


def greedy_reference(draft, scores):
    """独立实现贪心投机定义，不能复用 rejection_verify。"""
    expected = []
    for token, row in zip(draft, scores):
        target = int(row.argmax())
        if token != target:
            return expected + [target]
        expected.append(token)
    return expected + [int(scores[len(draft)].argmax())]


def test_greedy_verification_matches_reference_for_first_rejection():
    scores = torch.tensor([[0.1, 0.6, 0.3], [0.8, 0.1, 0.1], [0.2, 0.3, 0.5]])
    draft = [0, 2]
    assert rejection_verify(draft, scores, S, temperature=0) == greedy_reference(
        draft, scores
    )


def test_greedy_verification_matches_reference_for_partial_match():
    scores = torch.tensor([[0.1, 0.8, 0.1], [0.1, 0.2, 0.7], [0.6, 0.2, 0.2]])
    draft = [1, 0]
    assert rejection_verify(draft, scores, S, temperature=0) == greedy_reference(
        draft, scores
    )


def test_greedy_verification_matches_reference_for_all_matches():
    scores = torch.tensor([[0.1, 0.8, 0.1], [0.2, 0.1, 0.7], [0.6, 0.2, 0.2]])
    draft = [1, 2]
    assert rejection_verify(draft, scores, S, temperature=0) == greedy_reference(
        draft, scores
    )


def test_all_accepted_appends_bonus():
    # 每个 draft 在对应分布上概率=1 → 必接受；bonus 从 probs[d] 取
    v = 5
    draft = [1, 2]
    probs = torch.stack([onehot(1, v), onehot(2, v), onehot(4, v)])
    assert rejection_verify(draft, probs, S) == [1, 2, 4]


def test_reject_first_resamples_from_residual():
    # draft[0] 在 probs[0] 概率=0 → 必拒；残差是去掉 x 后的重归一，这里剩一个 argmax
    v = 4
    draft = [0, 1]
    probs = torch.stack([onehot(3, v), onehot(1, v), onehot(2, v)])
    # p[0][0]=0 → reject，residual = onehot(3) → corrective=3，停止
    assert rejection_verify(draft, probs, S) == [3]


def test_partial_accept_then_reject():
    v = 6
    draft = [1, 2, 3]
    probs = torch.stack([onehot(1, v), onehot(5, v), onehot(3, v), onehot(0, v)])
    # d0: accept 1；d1: p[1][2]=0 reject → residual=onehot(5) → 5，停止
    assert rejection_verify(draft, probs, S) == [1, 5]


def test_empty_draft_samples_from_first_row():
    v = 3
    probs = onehot(2, v).unsqueeze(0)  # (1, V)
    assert rejection_verify([], probs, S) == [2]


def test_acceptance_rate_matches_target_prob():
    # draft token x 的目标概率 0.3；接受率应≈0.3（q(x)=1 ⇒ min(1,p)=p）
    torch.manual_seed(0)
    v = 2
    p_row = torch.tensor([0.7, 0.3])
    bonus = torch.tensor([1.0, 0.0])
    accepts = 0
    N = 20000
    for _ in range(N):
        out = rejection_verify([1], torch.stack([p_row, bonus]), S)
        if out[0] == 1:  # draft 被接受
            accepts += 1
    assert abs(accepts / N - 0.3) < 0.02
