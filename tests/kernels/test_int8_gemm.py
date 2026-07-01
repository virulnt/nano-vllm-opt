"""triton int8 gemm 数值正确性测试。

对照:
- reference_int8_gemm: 精确 int32 参考（a.int32 @ b.int32.T 再乘 scale）
- fp16 F.linear:       量化前 fp16 结果，设相对误差界
运行: pytest tests/test_int8_gemm.py  (需 CUDA)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn.functional as F
import pytest

from operators.gemm.cute import int8_gemm as int8_gemm_cute
from operators.gemm.pytorch import reference_int8_gemm
from operators.gemm.triton import M_BUCKET_CAP, int8_gemm, m_bucket
from operators.gemm.triton.kernel import _int8_gemm_kernel


def _quant_rows(x):
    absmax = x.abs().amax(dim=-1)
    scale = (absmax / 127.0).clamp(min=1e-8)
    x_q = (x / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
    return x_q, scale


@pytest.mark.gpu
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


@pytest.mark.gpu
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


@pytest.mark.parametrize("m, expected", [
    (1, 1), (2, 2), (3, 4), (4, 4), (5, 8), (16, 16), (17, 32),
    (128, 128), (129, 128), (8192, 128),
])
def test_m_bucket_is_power_of_two_capped(m, expected):
    """M 归到 2 的幂桶，超过最大 BLOCK_M 后并成一桶。"""
    assert m_bucket(m) == expected


def test_m_bucket_range_is_bounded():
    """全部可能的 M 只映射到 8 个桶——autotune 的扫描次数因此有界。

    这是这层分桶存在的唯一理由：autotune 直接按原始 M 分档时，M 取值连续，
    每来一个没见过的长度就跑一次约两秒的配置扫描，那两秒整个落在该请求的
    首字延迟里。分桶把「每个新长度一次扫描」变成「至多 8 次扫描」。
    """
    buckets = {m_bucket(m) for m in range(1, 20000)}
    assert buckets == {1, 2, 4, 8, 16, 32, 64, M_BUCKET_CAP}


@pytest.mark.gpu
def test_autotune_cache_bounded_across_many_m():
    """连续变化的 M 不得让 autotune 缓存无限增长（同一 N/K 下至多 8 条）。"""
    N, K = 256, 512
    b = torch.randint(-127, 128, (N, K), dtype=torch.int8, device="cuda")
    b_scale = torch.rand(N, device="cuda", dtype=torch.float32) * 0.02 + 1e-3
    _int8_gemm_kernel.cache.clear()
    for m in range(1, 200):
        a = torch.randint(-127, 128, (m, K), dtype=torch.int8, device="cuda")
        a_scale = torch.rand(m, device="cuda", dtype=torch.float32) * 0.02 + 1e-3
        int8_gemm(a, b, a_scale, b_scale)
    # 缓存键为 (M_BUCKET, N, K)；N/K 固定，故条目数就是命中的桶数。
    assert len(_int8_gemm_kernel.cache) <= 8, (
        f"autotune 缓存有 {len(_int8_gemm_kernel.cache)} 条，M 分桶没生效"
    )


@pytest.mark.gpu
@pytest.mark.parametrize("M", [1, 3, 17, 63, 129, 1024])
def test_bucketed_dispatch_keeps_numerics(M):
    """分桶只改配置选择，不得改数值：桶内任意 M 都要与精确参考一致。"""
    torch.manual_seed(0)
    N, K = 384, 512
    a = torch.randint(-127, 128, (M, K), dtype=torch.int8, device="cuda")
    b = torch.randint(-127, 128, (N, K), dtype=torch.int8, device="cuda")
    a_scale = torch.rand(M, device="cuda", dtype=torch.float32) * 0.02 + 1e-3
    b_scale = torch.rand(N, device="cuda", dtype=torch.float32) * 0.02 + 1e-3
    out = int8_gemm(a, b, a_scale, b_scale)
    torch.testing.assert_close(
        out, reference_int8_gemm(a, b, a_scale, b_scale), rtol=2e-3, atol=2e-3
    )


@pytest.mark.gpu
@pytest.mark.parametrize("out_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(("m", "n", "k"), [(64, 64, 64), (128, 128, 128), (64, 128, 256)])
def test_cute_imma_matches_independent_oracle(m, n, k, out_dtype):
    """CuTe INT8 backend 的 int32 MMA 累加与独立 PyTorch oracle 对拍。"""
    torch.manual_seed(7)
    a = torch.randint(-127, 128, (m, k), dtype=torch.int8, device="cuda")
    b = torch.randint(-127, 128, (n, k), dtype=torch.int8, device="cuda")
    a_scale = torch.rand(m, device="cuda", dtype=torch.float32) * 0.02 + 1e-3
    b_scale = torch.rand(n, device="cuda", dtype=torch.float32) * 0.02 + 1e-3
    out = int8_gemm_cute(a, b, a_scale, b_scale, out_dtype=out_dtype)
    ref = reference_int8_gemm(a, b, a_scale, b_scale, out_dtype=out_dtype)
    torch.testing.assert_close(out, ref, rtol=2e-3, atol=2e-3)


@pytest.mark.gpu
@pytest.mark.parametrize(("m", "n", "k"), [(65, 64, 64), (64, 65, 64), (64, 64, 65)])
def test_cute_imma_rejects_unaligned_fixed_tile_shapes(m, n, k):
    a = torch.zeros((m, k), dtype=torch.int8, device="cuda")
    b = torch.zeros((n, k), dtype=torch.int8, device="cuda")
    a_scale = torch.ones(m, dtype=torch.float32, device="cuda")
    b_scale = torch.ones(n, dtype=torch.float32, device="cuda")
    with pytest.raises(RuntimeError, match="divisible by 64"):
        int8_gemm_cute(a, b, a_scale, b_scale)


@pytest.mark.gpu
def test_cute_imma_is_cudagraph_capturable_after_build():
    a = torch.randint(-127, 128, (64, 64), dtype=torch.int8, device="cuda")
    b = torch.randint(-127, 128, (64, 64), dtype=torch.int8, device="cuda")
    a_scale = torch.rand(64, device="cuda", dtype=torch.float32) * 0.02 + 1e-3
    b_scale = torch.rand(64, device="cuda", dtype=torch.float32) * 0.02 + 1e-3
    int8_gemm_cute(a, b, a_scale, b_scale)  # extension 构建不进入 capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = int8_gemm_cute(a, b, a_scale, b_scale)
    graph.replay()
    ref = reference_int8_gemm(a, b, a_scale, b_scale)
    torch.testing.assert_close(captured, ref, rtol=2e-3, atol=2e-3)
