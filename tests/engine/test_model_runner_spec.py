import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from types import SimpleNamespace

import pytest
import torch

from myvllm.engine.model_runner import ModelRunner
from myvllm.engine.sequence import Sequence
from myvllm.layers.sampler import Sampler
from myvllm.sampling_params import SamplingParams


def make_seq(prompt_len, temp=1.0):
    return Sequence(list(range(prompt_len)), SamplingParams(temperature=temp, ignore_eos=True))


def bind_verify():
    """构造一个仅挂 sampler 的壳，直接调用 ModelRunner.verify_seq（不初始化模型）。"""
    shell = SimpleNamespace(sampler=Sampler())
    return lambda seq, logits: ModelRunner.verify_seq(shell, seq, logits)


def peaked_logits(rows_argmax, v):
    out = torch.full((len(rows_argmax), v), -10.0)
    for r, idx in enumerate(rows_argmax):
        out[r, idx] = 10.0
    return out


def test_model_runner_syncs_sequence_block_size_before_worker_setup(monkeypatch):
    class StopInitialization(Exception):
        pass

    config = SimpleNamespace(
        hf_config=SimpleNamespace(),
        kvcache_block_size=32,
        enforce_eager=True,
        tensor_parallel_size=2,
    )

    def stop_initialization(self):
        raise StopInitialization

    monkeypatch.setattr(ModelRunner, "_init_distributed", stop_initialization)
    previous_block_size = Sequence.block_size
    Sequence.block_size = 16
    try:
        with pytest.raises(StopInitialization):
            ModelRunner(config, rank=1, event=SimpleNamespace())
        assert Sequence.block_size == 32
    finally:
        Sequence.block_size = previous_block_size


def test_partial_prefill_returns_empty():
    verify = bind_verify()
    seq = make_seq(10)
    seq.is_prefill = True
    seq.num_cached_tokens = 0
    seq.num_scheduled_tokens = 4  # 只 prefill 了前 4 个 < 10
    logits = peaked_logits([0, 1, 2, 3], v=16)
    assert verify(seq, logits) == []


def test_complete_prefill_samples_last_row():
    verify = bind_verify()
    seq = make_seq(10)
    seq.is_prefill = True
    seq.num_cached_tokens = 6
    seq.num_scheduled_tokens = 4  # 6+4 == 10 完成
    logits = peaked_logits([0, 0, 0, 9], v=16)  # 末行 argmax=9
    assert verify(seq, logits) == [9]


def test_decode_with_draft_all_accepted():
    verify = bind_verify()
    seq = make_seq(5)
    seq.is_prefill = False
    seq.stage_drafts([2, 3])
    seq.num_scheduled_tokens = 3  # 1 + 2 drafts
    seq.num_cached_tokens = 5
    # probs 行：位置0 argmax=2（接受 d0=2），位置1 argmax=3（接受 d1=3），位置2 bonus argmax=7
    logits = peaked_logits([2, 3, 7], v=16)
    assert verify(seq, logits) == [2, 3, 7]


def test_decode_with_draft_reject_middle():
    verify = bind_verify()
    seq = make_seq(5)
    seq.is_prefill = False
    seq.stage_drafts([2, 3])
    seq.num_scheduled_tokens = 3
    seq.num_cached_tokens = 5
    # 位置0 argmax=2 接受；位置1 argmax=8 ≠ draft 3 且 p[3]≈0 → 拒 → 纠正=8
    logits = peaked_logits([2, 8, 7], v=16)
    assert verify(seq, logits) == [2, 8]


def test_presence_penalty_applies_once_per_seen_token():
    seq = Sequence([1, 1, 2], SamplingParams(presence_penalty=1.5))
    logits = torch.tensor([[0.0, 3.0, 2.0, 1.0]])
    adjusted = ModelRunner.apply_presence_penalty(logits, [seq])
    assert torch.equal(adjusted, torch.tensor([[0.0, 1.5, 0.5, 1.0]]))
    assert torch.equal(logits, torch.tensor([[0.0, 3.0, 2.0, 1.0]]))
