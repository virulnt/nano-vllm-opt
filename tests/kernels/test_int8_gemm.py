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

# Qwen3-4B 的四个线性层真实 (N, K)：hidden 2560、intermediate 9728、32 个 q head ×
# head_dim 128。三个生产候选 backend 必须在这些形状上与 oracle 对齐——尤其 cutlass 的
# EVT 要求 K 为 16 元素倍数，这四个形状全部满足，因此生产路径无需任何 fallback 分支。
QWEN3_4B_LINEAR_SHAPES = (
    (6144, 2560),  # qkv_proj
    (2560, 4096),  # o_proj
    (19456, 2560),  # gate_up_proj
    (2560, 9728),  # down_proj
)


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


@pytest.mark.parametrize(
    "m, expected",
    [
        (1, 1),
        (2, 2),
        (3, 4),
        (4, 4),
        (5, 8),
        (16, 16),
        (17, 32),
        (128, 128),
        (129, 128),
        (8192, 128),
    ],
)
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
    assert len(_int8_gemm_kernel.cache) <= 8, f"autotune 缓存有 {len(_int8_gemm_kernel.cache)} 条，M 分桶没生效"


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
    torch.testing.assert_close(out, reference_int8_gemm(a, b, a_scale, b_scale), rtol=2e-3, atol=2e-3)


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


# --- 生产候选 backend 的三方对拍 ---------------------------------------------
#
# triton / cuda / cutlass 是 `Config.w8a8_int8_gemm_backend` 的三个合法值，共享同一
# 数学契约。三者各自独立对齐 `reference_int8_gemm`（float64 精确整数），互相不当
# oracle——这是 `.claude/rules/kernels.md` 的硬要求。


def _int8_gemm_by_name(name: str):
    if name == "triton":
        return int8_gemm
    if name == "cuda":
        from operators.gemm.cuda import int8_gemm as fn

        return fn
    if name == "cutlass":
        from operators.gemm.cutlass import int8_gemm as fn

        return fn
    raise ValueError(name)


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["triton", "cuda", "cutlass"])
@pytest.mark.parametrize("M", [1, 8, 16, 17, 32, 33, 64, 65, 512])
@pytest.mark.parametrize(("N", "K"), QWEN3_4B_LINEAR_SHAPES)
def test_production_backends_match_oracle_on_real_shapes(backend, M, N, K):
    """三个生产候选在 Qwen3-4B 真实层形状上与 float64 oracle 对齐。

    M=1 是解码（每步 batch=1），M=512 覆盖预填充；两端都必须正确，性能不在本测试范围。
    """
    torch.manual_seed(11)
    a = torch.randint(-127, 128, (M, K), dtype=torch.int8, device="cuda")
    b = torch.randint(-127, 128, (N, K), dtype=torch.int8, device="cuda")
    a_scale = torch.rand(M, device="cuda", dtype=torch.float32) * 0.02 + 1e-3
    b_scale = torch.rand(N, device="cuda", dtype=torch.float32) * 0.02 + 1e-3

    out = _int8_gemm_by_name(backend)(a, b, a_scale, b_scale)
    ref = reference_int8_gemm(a, b, a_scale, b_scale)
    torch.testing.assert_close(out, ref, rtol=2e-3, atol=2e-3)


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["cuda", "cutlass"])
@pytest.mark.parametrize("out_dtype", [torch.float16, torch.bfloat16])
def test_production_backends_honour_output_dtype(backend, out_dtype):
    """输出 dtype 由调用方指定，backend 不得自行改写（引擎用 bf16，测试多用 fp16）。"""
    torch.manual_seed(12)
    M, N, K = 4, 128, 256
    a = torch.randint(-127, 128, (M, K), dtype=torch.int8, device="cuda")
    b = torch.randint(-127, 128, (N, K), dtype=torch.int8, device="cuda")
    a_scale = torch.rand(M, device="cuda", dtype=torch.float32) * 0.02 + 1e-3
    b_scale = torch.rand(N, device="cuda", dtype=torch.float32) * 0.02 + 1e-3

    out = _int8_gemm_by_name(backend)(a, b, a_scale, b_scale, out_dtype=out_dtype)
    assert out.dtype == out_dtype
    ref = reference_int8_gemm(a, b, a_scale, b_scale, out_dtype=out_dtype)
    torch.testing.assert_close(out, ref, rtol=2e-3, atol=2e-3)


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["cuda", "cutlass"])
def test_production_backends_are_cudagraph_capturable(backend):
    """切 backend 后引擎仍要能捕获 decode graph；extension 构建必须在 capture 之外。"""
    fn = _int8_gemm_by_name(backend)
    M, N, K = 1, 6144, 2560
    a = torch.randint(-127, 128, (M, K), dtype=torch.int8, device="cuda")
    b = torch.randint(-127, 128, (N, K), dtype=torch.int8, device="cuda")
    a_scale = torch.rand(M, device="cuda", dtype=torch.float32) * 0.02 + 1e-3
    b_scale = torch.rand(N, device="cuda", dtype=torch.float32) * 0.02 + 1e-3

    fn(a, b, a_scale, b_scale)  # 构建/预热不进入 capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = fn(a, b, a_scale, b_scale)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured, reference_int8_gemm(a, b, a_scale, b_scale), rtol=2e-3, atol=2e-3)


@pytest.mark.gpu
def test_cutlass_rejects_k_not_multiple_of_16():
    """CUTLASS EVT 走 128-bit 向量化访存，K 不对齐必须显式报错而不是静默改路径。"""
    from operators.gemm.cutlass import int8_gemm as int8_gemm_cutlass

    M, N, K = 4, 64, 40  # 40 % 16 != 0
    a = torch.zeros((M, K), dtype=torch.int8, device="cuda")
    b = torch.zeros((N, K), dtype=torch.int8, device="cuda")
    a_scale = torch.ones(M, dtype=torch.float32, device="cuda")
    b_scale = torch.ones(N, dtype=torch.float32, device="cuda")
    with pytest.raises(RuntimeError):
        int8_gemm_cutlass(a, b, a_scale, b_scale)


# --- CUTLASS tile 分档 -------------------------------------------------------
#
# 四个 tile 是同一 EVT kernel 的不同模板实例：int32 累加精确、与顺序无关，因此判据是
# 逐位相同而不是容差。分档函数只按 M 选形状，是纯 host 侧的确定性映射。

CUTLASS_TILE_IDS = ("m16", "m32", "m64", "wide")


@pytest.mark.gpu
@pytest.mark.parametrize("tile", CUTLASS_TILE_IDS)
@pytest.mark.parametrize(("N", "K"), QWEN3_4B_LINEAR_SHAPES)
@pytest.mark.parametrize("M", [1, 17, 33, 65, 512])
def test_cutlass_tiles_are_bit_identical(tile, N, K, M):
    """int32 累加精确，换 tile 形状不得改变任何一位输出。"""
    from operators.gemm.cutlass import int8_gemm as cutlass_gemm

    torch.manual_seed(0)
    a = torch.randint(-127, 128, (M, K), dtype=torch.int8, device="cuda")
    b = torch.randint(-127, 128, (N, K), dtype=torch.int8, device="cuda")
    a_scale = torch.rand(M, device="cuda", dtype=torch.float32) * 0.02 + 1e-3
    b_scale = torch.rand(N, device="cuda", dtype=torch.float32) * 0.02 + 1e-3

    reference = cutlass_gemm(a, b, a_scale, b_scale, torch.float16, tile="wide")
    actual = cutlass_gemm(a, b, a_scale, b_scale, torch.float16, tile=tile)
    assert torch.equal(actual, reference)


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("m", "expected"),
    [(1, "m64"), (16, "m64"), (17, "m64"), (33, "m64"), (64, "m64"), (128, "m64"), (129, "wide"), (512, "wide")],
)
def test_cutlass_m_ladder_boundaries(m, expected):
    """自动分档只有 m64/wide 两档，边界 128 由实测定（见 kTileTable 上方的表）。

    m16/m32 仍是合法的显式 tile id，但按 5% 合并判据不参与自动分档。
    """
    from operators.gemm.cutlass import select_tile

    assert select_tile(m) == expected


@pytest.mark.gpu
def test_cutlass_rejects_unknown_tile():
    from operators.gemm.cutlass import int8_gemm as cutlass_gemm

    a = torch.randint(-127, 128, (1, 256), dtype=torch.int8, device="cuda")
    b = torch.randint(-127, 128, (128, 256), dtype=torch.int8, device="cuda")
    a_scale = torch.rand(1, device="cuda", dtype=torch.float32) + 1e-3
    b_scale = torch.rand(128, device="cuda", dtype=torch.float32) + 1e-3
    with pytest.raises(RuntimeError, match="未知的 tile"):
        cutlass_gemm(a, b, a_scale, b_scale, torch.float16, tile="nope")


# --- 冷 L2 计时契约 -----------------------------------------------------------
#
# decode 的真实状态是 36 层权重连续流过、L2 留不住上一层，热 L2 口径会测出超过 DRAM
# 峰值的表观带宽。冷口径由 measure_cuda_us(flush_l2_bytes=...) 提供，这两条用例钉住
# 它的调用次数与参数校验契约。


@pytest.mark.gpu
def test_measure_cuda_us_flush_l2_preserves_call_count_and_stats():
    """冷 L2 口径只在计时窗口外插入刷写，不改变被测 operation 的调用次数与统计契约。"""
    from tests.benchmarks.timing import measure_cuda_us

    calls = 0

    def op():
        nonlocal calls
        calls += 1
        torch.empty(16, device="cuda").zero_()

    stats = measure_cuda_us(op, warmup=2, repeats=5, flush_l2_bytes=64 * 1024 * 1024)
    assert calls == 7
    assert len(stats.samples_us) == 5
    assert stats.median_us > 0.0
    assert stats.p90_us >= stats.median_us


@pytest.mark.gpu
def test_measure_cuda_us_rejects_negative_flush_bytes():
    from tests.benchmarks.timing import measure_cuda_us

    with pytest.raises(ValueError, match="flush_l2_bytes"):
        measure_cuda_us(lambda: None, warmup=0, repeats=1, flush_l2_bytes=-1)
