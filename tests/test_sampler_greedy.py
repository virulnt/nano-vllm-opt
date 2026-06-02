import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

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
