"""KL 散度、top-1 一致率与保真度门禁的纯函数测试（不需模型）。

运行: pytest tests/test_fidelity_gate.py -v
"""
import os
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tests.benchmarks.metrics import kl_divergence, top1_agreement
from tests.benchmarks.fidelity_gate import compute_fidelity


def test_kl_same_distribution_is_zero():
    x = torch.randn(4, 8)
    assert torch.allclose(kl_divergence(x, x), torch.zeros(4), atol=1e-6)


def test_kl_known_two_class():
    # P≈[1,0]，Q 均匀 → KL≈log2
    p = torch.tensor([[20.0, -20.0]])
    q = torch.tensor([[0.0, 0.0]])
    kl = kl_divergence(p, q).item()
    assert abs(kl - torch.log(torch.tensor(2.0)).item()) < 1e-3


def test_kl_non_negative():
    p, q = torch.randn(16, 32), torch.randn(16, 32)
    assert (kl_divergence(p, q) >= -1e-6).all()


def test_top1_agreement_full_and_partial():
    p = torch.tensor([[3.0, 1.0], [1.0, 3.0]])
    assert top1_agreement(p, p) == 1.0
    q = torch.tensor([[3.0, 1.0], [3.0, 1.0]])  # 第 2 行翻转
    assert top1_agreement(p, q) == 0.5


def test_kl_chunked_equals_full():
    p, q = torch.randn(10, 5), torch.randn(10, 5)
    full = kl_divergence(p, q)
    chunked = torch.cat([kl_divergence(p[:4], q[:4]), kl_divergence(p[4:], q[4:])])
    assert torch.allclose(full, chunked, atol=1e-6)


def test_compute_fidelity_identical_logits():
    logits = torch.randn(6, 16, dtype=torch.float16)
    with tempfile.TemporaryDirectory() as d:
        pa, pb = os.path.join(d, "a.pt"), os.path.join(d, "b.pt")
        torch.save(logits, pa)
        torch.save(logits, pb)
        r = compute_fidelity(pa, pb)
    assert r["top1_agreement"] == 1.0
    assert r["mean_kl"] < 1e-4
    assert r["evaluated_positions"] == 6
    assert r["finite_ratio"] == 1.0


def test_compute_fidelity_all_nonfinite_reports_instead_of_crashing():
    import math

    a = torch.full((4, 8), float("nan"), dtype=torch.float16)
    b = torch.zeros(4, 8, dtype=torch.float16)
    with tempfile.TemporaryDirectory() as d:
        pa, pb = os.path.join(d, "a.pt"), os.path.join(d, "b.pt")
        torch.save(a, pa)
        torch.save(b, pb)
        r = compute_fidelity(pa, pb)
    # 全部位置非有限：不抛异常，如实报 finite_ratio=0、其余指标为 nan
    assert r["evaluated_positions"] == 0
    assert r["finite_ratio"] == 0.0
    for key in ("mean_kl", "median_kl", "p95_kl", "max_kl", "top1_agreement"):
        assert math.isnan(r[key])
