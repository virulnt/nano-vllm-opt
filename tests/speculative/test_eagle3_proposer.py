import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest
import torch

from myvllm.engine.speculative import Eagle3Proposer, Eagle3SeqState


class FakeDraftModel:
    """记录调用参数的假 drafter：验证 Eagle3Proposer 的配对与生命周期逻辑，
    不依赖真实 EAGLE-3 权重或 GPU。``prime``/``forward_chain`` 的返回值形状
    与真实 ``Eagle3DraftModel`` 一致（kv 是长度可增长的张量元组），使
    ``advance`` 里的 KV 预算计算（读 ``state.kv[0].size(0)``）在假实现下也成立。
    """

    def __init__(self):
        self.prime_calls = []
        self.forward_chain_calls = []

    def prime(self, fused, tokens, start, kv):
        self.prime_calls.append((fused, list(tokens), start, kv))
        prev_len = kv[0].size(0) if kv is not None else 0
        new_len = prev_len + len(tokens)
        return (torch.zeros(new_len, 1), torch.zeros(new_len, 1))

    def forward_chain(self, fused_last, last_token_id, k, next_position, kv):
        self.forward_chain_calls.append((fused_last, last_token_id, k, next_position, kv))
        return list(range(100, 100 + k)), "unused_seed_kv"


def test_advance_fresh_then_continuing_primes_correct_positions():
    model = FakeDraftModel()
    prop = Eagle3Proposer(model, k=3, max_draft_kv_tokens=100)

    # 第一次（prefill 首块）：4 个真实位置 0..3，位置 0 没有前一个 tap，不可 prime。
    fused = torch.arange(4).unsqueeze(-1).float()
    prop.advance(seq_id=1, fused_rows=fused, first_position=0, tokens=[10, 11, 12, 13])
    state = prop.states[1]
    assert state.next_position == 4
    assert state.kv[0].size(0) == 3  # 位置 1、2、3 被 prime，位置 0 跳过
    assert torch.equal(state.fused_last, fused[3:4])  # 最后一个 tap 留给下一次

    seed_fused, seed_tokens, start, kv = model.prime_calls[0]
    assert torch.equal(seed_fused, fused[:3])
    assert seed_tokens == [11, 12, 13]
    assert start == 1
    assert kv is None

    # 第二次（decode 一步，2 个新真实位置 4、5）：用上次留存的 fused_last 起步。
    fused2 = torch.tensor([[40.0], [50.0]])
    prop.advance(seq_id=1, fused_rows=fused2, first_position=4, tokens=[14, 15])
    assert state.next_position == 6
    assert state.kv[0].size(0) == 5  # 3 + 本次新 prime 的 2 个位置

    seed_fused2, seed_tokens2, start2, kv2 = model.prime_calls[1]
    assert torch.equal(seed_fused2, torch.cat([fused[3:4], fused2[:1]], dim=0))
    assert seed_tokens2 == [14, 15]
    assert start2 == 4


def test_advance_with_zero_new_tokens_is_noop():
    model = FakeDraftModel()
    prop = Eagle3Proposer(model, k=2, max_draft_kv_tokens=100)
    prop.advance(seq_id=1, fused_rows=torch.zeros(0, 1), first_position=0, tokens=[])
    assert not prop.has_state(1)  # 空批次不应创建任何状态
    assert model.prime_calls == []


def test_advance_fused_last_survives_source_tensor_mutation():
    # advance() 必须 clone 保存的 tap，否则 state.fused_last 会引用调用方那块大
    # 张量的底层存储；调用方复用/覆写该张量时，已保存的状态会被意外污染。
    model = FakeDraftModel()
    prop = Eagle3Proposer(model, k=2, max_draft_kv_tokens=100)
    fused = torch.zeros(2, 1)
    prop.advance(seq_id=1, fused_rows=fused, first_position=0, tokens=[1, 2])
    saved = prop.states[1].fused_last.clone()
    fused.fill_(999.0)  # 模拟调用方复用/覆写同一块显存
    assert torch.equal(prop.states[1].fused_last, saved)


def test_release_removes_state_and_tolerates_unknown_ids():
    model = FakeDraftModel()
    prop = Eagle3Proposer(model, k=2, max_draft_kv_tokens=100)
    prop.advance(1, torch.zeros(2, 1), 0, [1, 2])
    prop.advance(2, torch.zeros(2, 1), 0, [3, 4])
    assert prop.has_state(1) and prop.has_state(2)

    prop.release([1, 999])  # 999 从未出现过，不应报错
    assert not prop.has_state(1)
    assert prop.has_state(2)


def test_advance_raises_when_draft_kv_budget_exceeded():
    model = FakeDraftModel()
    prop = Eagle3Proposer(model, k=2, max_draft_kv_tokens=2)
    prop.advance(1, torch.zeros(3, 1), 0, [1, 2, 3])  # 位置 1、2 被 prime，占满上限 2
    with pytest.raises(RuntimeError, match="eagle3_draft_kv_max_tokens"):
        prop.advance(1, torch.zeros(1, 1), 3, [4])


def test_propose_requires_existing_fused_last():
    model = FakeDraftModel()
    prop = Eagle3Proposer(model, k=2, max_draft_kv_tokens=100)
    prop.states[1] = Eagle3SeqState()  # fused_last 仍为 None：还没见过任何 tap
    fake_seq = SimpleNamespace(
        seq_id=1, draft_tokens=[0, 0], last_committed_token=lambda: 7
    )
    with pytest.raises(AssertionError, match="融合特征"):
        prop.propose(fake_seq)


def test_propose_forwards_state_to_forward_chain_and_returns_drafts():
    model = FakeDraftModel()
    prop = Eagle3Proposer(model, k=3, max_draft_kv_tokens=100)
    prop.advance(1, torch.zeros(2, 1), 0, [5, 6])  # next_position=2, fused_last=fused[1:2]
    fake_seq = SimpleNamespace(
        seq_id=1, draft_tokens=[0, 0], last_committed_token=lambda: 6
    )

    drafts = prop.propose(fake_seq)

    assert drafts == [100, 101]
    fused_last, last_token, k, next_position, kv = model.forward_chain_calls[0]
    assert torch.equal(fused_last, prop.states[1].fused_last)
    assert last_token == 6
    assert k == 2
    assert next_position == 2


def test_propose_rejects_zero_or_excess_dynamic_k():
    model = FakeDraftModel()
    prop = Eagle3Proposer(model, k=3, max_draft_kv_tokens=100)
    prop.advance(1, torch.zeros(2, 1), 0, [5, 6])
    for drafts in ([], [0, 0, 0, 0]):
        fake_seq = SimpleNamespace(
            seq_id=1, draft_tokens=drafts, last_committed_token=lambda: 6
        )
        with pytest.raises(AssertionError, match="本步 draft 数"):
            prop.propose(fake_seq)
