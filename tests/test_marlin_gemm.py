"""Marlin W4A16 GEMM 数值正确性测试（oracle 风格，参照 test_int8_gemm.py）。

流程：一组已知 fp16 权重 -> 对称 group 量化 + GPTQ 打包 -> marlin_gemm，
对照 x @ dequant(w).T 的 fp16 结果，断言相对误差 < 3e-2（g128 W4 量化误差量级）。

需 CUDA 且装好 GPTQModel（7.x 的 Marlin 内核首次使用时 JIT 编译，约 1~2 分钟，
之后缓存复用）；缺任一则跳过。运行: pytest tests/test_marlin_gemm.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import pytest

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")
pytest.importorskip("gptqmodel", reason="需要 GPTQModel 提供 Marlin 内核")

from myvllm.kernels.marlin_gemm import marlin_available, marlin_gemm

if torch.cuda.is_available() and not marlin_available(torch.float16):
    pytest.skip("Marlin torch.ops 扩展不可用（JIT 编译失败？）", allow_module_level=True)


def _sym_group_quant_pack(w: torch.Tensor, g_size: int):
    """把 fp16 权重 w (N, K) 做对称 group 量化，返回 GPTQ 原生 layout。

    返回:
      qweight: int32 (K//8, N) —— LSB-first 打包，零点恒为 8
      scales:  fp16  (K//g, N)
      dq:      fp16  (N, K)    —— 反量化权重（做 fp16 oracle 用）
    """
    n, k = w.shape
    assert k % g_size == 0 and k % 8 == 0
    wt = w.t().contiguous().float()                       # (K, N)，GPTQ 存转置
    wt_g = wt.reshape(k // g_size, g_size, n)             # (K//g, g, N)
    absmax = wt_g.abs().amax(dim=1)                       # (K//g, N)
    scales = (absmax / 7.0).clamp(min=1e-8)              # 对称 4bit：幅度 /7
    scales_exp = scales.repeat_interleave(g_size, dim=0)  # (K, N)
    q = (wt / scales_exp).round().to(torch.int64) + 8     # 零点 8
    q = q.clamp(0, 15)                                    # (K, N) in [0,15]

    # 沿 K 每 8 个 int4 LSB-first 打进一个 int32
    q_r = q.reshape(k // 8, 8, n)                         # (K//8, 8, N)
    qweight = torch.zeros(k // 8, n, dtype=torch.int64, device=q.device)
    for i in range(8):
        qweight |= (q_r[:, i, :] & 0xF) << (4 * i)
    qweight = qweight.to(torch.int32)

    dq = ((q - 8).float() * scales_exp).t().contiguous()  # (N, K)
    return (
        qweight.cuda(),
        scales.to(torch.float16).cuda(),
        dq.to(torch.float16).cuda(),
    )


@cuda
@pytest.mark.parametrize("M,N,K", [(1, 256, 512), (16, 512, 1024), (128, 896, 2048)])
def test_marlin_matches_fp16(M, N, K):
    torch.manual_seed(0)
    g_size = 128
    x = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.5
    w = torch.randn(N, K, device="cuda", dtype=torch.float16) * 0.1

    qweight, scales, dq = _sym_group_quant_pack(w, g_size)

    out = marlin_gemm(x, qweight, scales, g_size)
    ref = x @ dq.t()  # fp16 参考：用同一套 q/scale 反量化后的稠密 GEMM

    assert out.shape == (M, N)
    assert out.dtype == x.dtype
    rel = (out.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-6)
    assert rel < 0.03, f"relative error {rel:.4f} too high"
