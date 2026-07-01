import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest
import torch

from myvllm.layers.sampler import Sampler
from myvllm.sampling_params import SamplingParams


def test_temperature_zero_returns_argmax():
    s = Sampler()
    logits = torch.tensor([[0.5, 3.0, -1.0, 0.0]])
    temps = torch.tensor([0.0])
    assert s.forward(logits, temps).tolist() == [1]


def test_temperature_zero_no_nan_and_deterministic():
    s = Sampler()
    logits = torch.randn(4, 32)
    temps = torch.zeros(4)
    expected = logits.argmax(dim=-1)
    for _ in range(5):
        out = s.forward(logits, temps)
        assert torch.equal(out, expected)


def test_mixed_batch_greedy_and_random():
    s = Sampler()
    # 行 0 贪心；行 1 温度 1 但 logits 极尖，softmax 近 one-hot，采样结果确定
    logits = torch.tensor([[0.0, 5.0, 1.0], [100.0, 0.0, 0.0]])
    temps = torch.tensor([0.0, 1.0])
    assert s.forward(logits, temps).tolist() == [1, 0]


def test_random_path_distribution_unchanged():
    torch.manual_seed(0)
    s = Sampler()
    logits = torch.log(torch.tensor([[0.2, 0.8]])).repeat(20000, 1)
    temps = torch.ones(20000)
    draws = s.forward(logits, temps)
    freq1 = (draws == 1).float().mean().item()
    assert abs(freq1 - 0.8) < 0.02


def test_sampling_params_accepts_zero_temperature():
    sp = SamplingParams(temperature=0.0)
    assert sp.temperature == 0.0


def test_sampling_params_rejects_negative_temperature():
    with pytest.raises(AssertionError):
        SamplingParams(temperature=-0.1)


def test_sampling_params_rejects_non_positive_max_tokens():
    # max_tokens<=0 时判停条件 num_completion_tokens == max_tokens 永不命中，序列无界增长
    with pytest.raises(AssertionError):
        SamplingParams(max_tokens=0)
    with pytest.raises(AssertionError):
        SamplingParams(max_tokens=-5)


def test_sampling_params_validate_distribution_filters():
    sp = SamplingParams(top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5)
    assert (sp.top_p, sp.top_k, sp.min_p, sp.presence_penalty) == (0.8, 20, 0.0, 1.5)
    for kwargs in (
        {"top_p": 0.0},
        {"top_p": 1.1},
        {"top_k": -1},
        {"min_p": -0.1},
        {"min_p": 1.1},
        {"presence_penalty": -2.1},
        {"presence_penalty": 2.1},
    ):
        with pytest.raises(AssertionError):
            SamplingParams(**kwargs)


def test_top_k_filters_and_renormalizes_distribution():
    sampler = Sampler()
    logits = torch.tensor([[4.0, 3.0, 2.0, 1.0]])
    probs = sampler.probs(
        logits,
        torch.tensor([1.0]),
        top_ps=torch.tensor([1.0]),
        top_ks=torch.tensor([2]),
        min_ps=torch.tensor([0.0]),
    )
    assert torch.equal(probs[0, 2:], torch.zeros(2))
    assert torch.allclose(probs.sum(-1), torch.ones(1), atol=1e-6)


def test_top_p_keeps_first_token_crossing_threshold():
    sampler = Sampler()
    logits = torch.log(torch.tensor([[0.5, 0.3, 0.2]]))
    probs = sampler.probs(
        logits,
        torch.tensor([1.0]),
        top_ps=torch.tensor([0.6]),
        top_ks=torch.tensor([0]),
        min_ps=torch.tensor([0.0]),
    )
    assert torch.allclose(probs, torch.tensor([[0.625, 0.375, 0.0]]), atol=1e-6)


def test_min_p_is_relative_to_most_likely_token():
    sampler = Sampler()
    logits = torch.log(torch.tensor([[0.6, 0.25, 0.15]]))
    probs = sampler.probs(
        logits,
        torch.tensor([1.0]),
        top_ps=torch.tensor([1.0]),
        top_ks=torch.tensor([0]),
        min_ps=torch.tensor([0.3]),
    )
    assert torch.equal(probs[0, 2:], torch.zeros(1))
    assert torch.allclose(probs[0, :2], torch.tensor([0.6 / 0.85, 0.25 / 0.85]), atol=1e-6)


def test_filtered_sampling_replays_with_same_seed():
    sampler = Sampler()
    logits = torch.randn(8, 64)
    args = (
        torch.full((8,), 0.7),
        torch.full((8,), 0.8),
        torch.full((8,), 20),
        torch.zeros(8),
    )
    torch.manual_seed(123)
    first = sampler(logits, *args)
    torch.manual_seed(123)
    second = sampler(logits, *args)
    assert torch.equal(first, second)
