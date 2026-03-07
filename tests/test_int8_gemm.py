"""自研 triton int8 gemm 数值正确性测试。

对照:
- reference_int8_gemm: 精确 int32 参考（a.int32 @ b.int32.T 再乘 scale）
- fp16 F.linear:       量化前 fp16 结果，设相对误差界
运行: pytest tests/test_int8_gemm.py  (需 CUDA)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F
import pytest

from myvllm.kernels.triton_int8_gemm import int8_gemm, reference_int8_gemm


def _quant_rows(x):
    absmax = x.abs().amax(dim=-1)
    scale = (absmax / 127.0).clamp(min=1e-8)
    x_q = (x / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
    return x_q, scale


@pytest.mark.parametrize("M,N,K", [(1, 128, 256), (17, 512, 1024), (128, 896, 4864)])
def test_matches_int_reference(M, N, K):
    torch.manual_seed(0)
    a = torch.randint(-127, 128, (M, K), dtype=torch.int8, device="cuda")
    b = torch.randint(-127, 128, (N, K), dtype=torch.int8, device="cuda")
    a_scale = torch.rand(M, device="cuda", dtype=torch.float32) * 0.02 + 1e-3
    b_scale = torch.rand(N, device="cuda", dtype=torch.float32) * 0.02 + 1e-3
    out = int8_gemm(a, b, a_scale, b_scale)
    ref = reference_int8_gemm(a, b, a_scale, b_scale)
    assert out.shape == (M, N)
    assert out.dtype == torch.float16
    torch.testing.assert_close(out, ref, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("M,N,K", [(4, 512, 1024), (128, 896, 2048)])
def test_matches_fp16_linear(M, N, K):
    torch.manual_seed(0)
    x = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.5
    w = torch.randn(N, K, device="cuda", dtype=torch.float16) * 0.1
    x_q, x_scale = _quant_rows(x.float())
    w_q, w_scale = _quant_rows(w.float())
    out = int8_gemm(x_q, w_q, x_scale, w_scale)
    ref = F.linear(x, w)  # fp16
    rel = (out.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-6)
    assert rel < 0.03, f"relative error {rel:.4f} too high"
