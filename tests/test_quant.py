"""激活/权重量化 round-trip 数值测试。运行: pytest tests/test_quant.py (需 CUDA)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from myvllm.layers.quant import quant_per_token, quant_per_channel


def test_per_token_roundtrip():
    torch.manual_seed(0)
    x = torch.randn(64, 1024, device="cuda", dtype=torch.float16) * 0.5
    x_q, x_scale = quant_per_token(x)
    assert x_q.dtype == torch.int8 and x_q.shape == (64, 1024)
    assert x_scale.shape == (64,)
    recon = x_q.float() * x_scale.float()[:, None]
    rel = (recon - x.float()).norm() / x.float().norm()
    assert rel < 0.02, f"rel {rel:.4f}"


def test_per_channel_roundtrip():
    torch.manual_seed(0)
    w = torch.randn(896, 2048, device="cuda", dtype=torch.float16) * 0.1
    w_q, w_scale = quant_per_channel(w)
    assert w_q.dtype == torch.int8 and w_q.shape == (896, 2048)
    assert w_scale.shape == (896,)
    recon = w_q.float() * w_scale.float()[:, None]
    rel = (recon - w.float()).norm() / w.float().norm()
    assert rel < 0.02, f"rel {rel:.4f}"


def test_no_host_sync():
    x = torch.randn(8, 256, device="cuda", dtype=torch.float16)
    x_q, x_scale = quant_per_token(x)
    assert x_q.is_cuda and x_scale.is_cuda
