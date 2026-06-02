import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from myvllm.layers.sampler import Sampler


def test_probs_are_temperature_scaled_softmax():
    s = Sampler()
    logits = torch.tensor([[1.0, 1.0, 1.0, 1.0]])
    temps = torch.tensor([1.0])
    p = s.probs(logits, temps)
    # full_like/ones_like 继承 p 的 dtype/device，避免受其它测试遗留的默认 device/dtype 影响
    assert torch.allclose(p, torch.full_like(p, 0.25), atol=1e-6)
    assert torch.allclose(p.sum(-1), torch.ones_like(p.sum(-1)), atol=1e-6)


def test_probs_does_not_mutate_input():
    s = Sampler()
    logits = torch.tensor([[2.0, 0.0, -1.0]])
    before = logits.clone()
    s.probs(logits, torch.tensor([0.7]))
    assert torch.equal(logits, before)


def test_sample_does_not_mutate_probs():
    s = Sampler()
    p = torch.tensor([[0.1, 0.2, 0.7]])
    before = p.clone()
    s.sample(p)
    assert torch.equal(p, before)


def test_sample_returns_argmax_for_peaked_dist():
    s = Sampler()
    p = torch.tensor([[0.0, 0.0, 1.0, 0.0]])
    assert s.sample(p).tolist() == [2]


def test_sample_distribution_is_correct():
    torch.manual_seed(0)
    s = Sampler()
    p = torch.tensor([[0.2, 0.8]]).repeat(20000, 1)
    draws = s.sample(p)
    freq1 = (draws == 1).float().mean().item()
    assert abs(freq1 - 0.8) < 0.02
