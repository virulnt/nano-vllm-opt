"""FP8 GEMM 两个后端（`operators/gemm_fp8/`）数值正确性测试。

对应 `.superpowers/specs/2026-08-18-w8a8-fp8-runtime-design.md` §6/Commit 4。oracle 是
`operators/gemm_fp8/pytorch/baseline.py`（float64 精确累加），不 import 任一后端。

与 INT8 版 `test_int8_gemm.py` 的关键差异：INT32 累加逐位精确，可以用 `rtol=2e-3` 之类
的小容差直接对拍；FP8 路径是 FP32 累加 + bf16/fp16 输出舍入，量级判据用 SQNR
（衡量整体信噪比）而不是逐元素小容差——见 kernel 模块 docstring 的溢出核算："这已经
超出 FP32 精确整数范围，正确性判据只能是数值接近，不是逐位相等"。
"""

import torch
import pytest

from operators.gemm_fp8.pytorch import reference_fp8_gemm
from operators.gemm_fp8.scaled_mm import fp8_gemm_scaled_mm
from operators.gemm_fp8.triton import fp8_gemm_triton_epilogue, m_bucket
from operators.gemm_fp8.triton.kernel import _fp8_gemm_kernel, M_BUCKET_CAP

pytestmark = pytest.mark.gpu

# Qwen3-4B 四类线性层：(projection, N 输出通道, K 输入通道)，与
# operators/gemm/benchmark.py 的 QWEN3_4B_SHAPES 同一事实源。
QWEN3_4B_SHAPES = (
    ("qkv_proj", 6144, 2560),
    ("o_proj", 2560, 4096),
    ("gate_up_proj", 19456, 2560),
    ("down_proj", 2560, 9728),
)
SQNR_MIN_DB = 20.0


def _make_operands(m, n, k, device="cuda"):
    torch.manual_seed(0)
    a = (torch.randn(m, k, device=device, dtype=torch.bfloat16) * 2.0).to(torch.float8_e4m3fn)
    b = (torch.randn(n, k, device=device, dtype=torch.bfloat16) * 2.0).to(torch.float8_e4m3fn)
    a_scale = (torch.rand(m, device=device, dtype=torch.float32) * 0.02 + 1e-3)
    b_scale = (torch.rand(n, device=device, dtype=torch.float32) * 0.02 + 1e-3)
    return a, b, a_scale, b_scale


def _sqnr_db(got: torch.Tensor, ref: torch.Tensor) -> float:
    signal = ref.double().pow(2).sum()
    noise = (got.double() - ref.double()).pow(2).sum()
    if noise == 0:
        return float("inf")
    return float(10.0 * torch.log10(signal / noise))


def _assert_matches_oracle(gemm_fn, m, n, k, out_dtype=torch.bfloat16):
    a, b, a_scale, b_scale = _make_operands(m, n, k)
    out = gemm_fn(a, b, a_scale, b_scale, out_dtype=out_dtype)
    ref = reference_fp8_gemm(a, b, a_scale, b_scale, out_dtype=out_dtype)

    assert tuple(out.shape) == (m, n)
    assert out.dtype == out_dtype
    if m == 0 or n == 0:
        return
    sqnr = _sqnr_db(out.float(), ref.float())
    assert sqnr >= SQNR_MIN_DB, f"SQNR {sqnr:.1f} dB 低于门限 {SQNR_MIN_DB} dB"
    # SQNR 是整体量级判据，另外加一条更严格的逐元素上界防止局部大偏差被平均掉。
    torch.testing.assert_close(out.float(), ref.float(), atol=0.5, rtol=0.15)


@pytest.mark.parametrize("backend_name", ["scaled_mm", "triton_epilogue"])
@pytest.mark.parametrize("m", [1, 8, 33, 512])
def test_matches_oracle_across_real_shapes(backend_name, m):
    gemm_fn = {"scaled_mm": fp8_gemm_scaled_mm, "triton_epilogue": fp8_gemm_triton_epilogue}[
        backend_name
    ]
    for _, n, k in QWEN3_4B_SHAPES:
        _assert_matches_oracle(gemm_fn, m, n, k)


def test_triton_epilogue_out_dtype_variants():
    """后端 B 两种输出 dtype 都已验证正确（不同于后端 A，见下）。"""
    for out_dtype in (torch.bfloat16, torch.float16):
        _assert_matches_oracle(fp8_gemm_triton_epilogue, 64, 256, 512, out_dtype=out_dtype)


def test_scaled_mm_matches_oracle_with_bf16_output():
    _assert_matches_oracle(fp8_gemm_scaled_mm, 64, 256, 512, out_dtype=torch.bfloat16)


def test_scaled_mm_rejects_fp16_output_instead_of_returning_wrong_numbers():
    """实测发现：逐行/逐列缩放 + fp16 输出在本环境下不报错但数值错误（幅值偏大
    60~90x，见 operators/gemm_fp8/scaled_mm/kernel.py 模块 docstring）。后端 A
    必须显式拒绝这个组合，不能让调用方拿到静默错误的结果。"""
    a, b, a_scale, b_scale = _make_operands(32, 64, 256)
    with pytest.raises(ValueError):
        fp8_gemm_scaled_mm(a, b, a_scale, b_scale, out_dtype=torch.float16)


@pytest.mark.parametrize("backend_name", ["scaled_mm", "triton_epilogue"])
def test_m_zero_returns_empty_without_kernel_launch(backend_name):
    gemm_fn = {"scaled_mm": fp8_gemm_scaled_mm, "triton_epilogue": fp8_gemm_triton_epilogue}[
        backend_name
    ]
    a = torch.empty(0, 256, dtype=torch.float8_e4m3fn, device="cuda")
    b = torch.empty(128, 256, dtype=torch.float8_e4m3fn, device="cuda")
    a_scale = torch.empty(0, dtype=torch.float32, device="cuda")
    b_scale = torch.rand(128, dtype=torch.float32, device="cuda") * 0.02 + 1e-3
    out = gemm_fn(a, b, a_scale, b_scale, out_dtype=torch.bfloat16)
    assert tuple(out.shape) == (0, 128)


def test_scaled_mm_rejects_wrong_dtype():
    a = torch.randn(4, 256, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(8, 256, dtype=torch.bfloat16, device="cuda").to(torch.float8_e4m3fn)
    a_scale = torch.ones(4, device="cuda")
    b_scale = torch.ones(8, device="cuda")
    with pytest.raises(TypeError):
        fp8_gemm_scaled_mm(a, b, a_scale, b_scale, out_dtype=torch.bfloat16)


def test_triton_epilogue_rejects_wrong_dtype():
    a = torch.randn(4, 256, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(8, 256, dtype=torch.bfloat16, device="cuda").to(torch.float8_e4m3fn)
    a_scale = torch.ones(4, device="cuda")
    b_scale = torch.ones(8, device="cuda")
    with pytest.raises(TypeError):
        fp8_gemm_triton_epilogue(a, b, a_scale, b_scale)


def test_scaled_mm_rejects_k_mismatch():
    a = torch.randn(4, 256, dtype=torch.bfloat16, device="cuda").to(torch.float8_e4m3fn)
    b = torch.randn(8, 128, dtype=torch.bfloat16, device="cuda").to(torch.float8_e4m3fn)
    a_scale = torch.ones(4, device="cuda")
    b_scale = torch.ones(8, device="cuda")
    with pytest.raises(ValueError):
        fp8_gemm_scaled_mm(a, b, a_scale, b_scale)


@pytest.mark.parametrize(
    ("n", "k"), [(192, 300), (190, 256)], ids=["k_not_div16", "n_not_div16"]
)
def test_scaled_mm_rejects_k_or_n_not_divisible_by_16(n, k):
    """Commit 6 实测发现：cuBLASLt 要求 K、N 都整除 16，否则本来会在
    `torch._scaled_mm` 内部抛一句难定位的 shape 错误——本函数必须提前给出可定位的
    `ValueError`，不整除 16 时不能让调用方直接吃 cuBLASLt 的原始报错。"""
    a, b, a_scale, b_scale = _make_operands(4, n, k)
    with pytest.raises(ValueError, match="整除 16"):
        fp8_gemm_scaled_mm(a, b, a_scale, b_scale, out_dtype=torch.bfloat16)


@pytest.mark.parametrize(
    "m, expected", [(1, 1), (2, 2), (3, 4), (16, 16), (17, 32), (128, 128), (129, 128)]
)
def test_m_bucket_matches_int8_policy(m, expected):
    """FP8 版复用与 INT8 版逐位相同的分桶策略——两处独立实现，值必须一致。"""
    assert m_bucket(m) == expected
    assert M_BUCKET_CAP == 128


@pytest.mark.gpu
def test_autotune_cache_bounded_across_many_m():
    """连续变化的 M 不得让 autotune 缓存无限增长（同一 N/K 下至多 8 条）。"""
    n, k = 256, 512
    b = torch.randn(n, k, dtype=torch.bfloat16, device="cuda").to(torch.float8_e4m3fn)
    b_scale = torch.rand(n, device="cuda", dtype=torch.float32) * 0.02 + 1e-3
    _fp8_gemm_kernel.cache.clear()
    for m in range(1, 200):
        a = torch.randn(m, k, dtype=torch.bfloat16, device="cuda").to(torch.float8_e4m3fn)
        a_scale = torch.rand(m, device="cuda", dtype=torch.float32) * 0.02 + 1e-3
        fp8_gemm_triton_epilogue(a, b, a_scale, b_scale)
    assert len(_fp8_gemm_kernel.cache) <= 8, (
        f"autotune 缓存有 {len(_fp8_gemm_kernel.cache)} 条，M 分桶没生效"
    )


def test_both_backends_agree_within_sqnr():
    """两个后端不共享实现（scaled_mm 是 cuBLASLt，triton_epilogue 是自研 kernel），
    对同一输入应给出信噪比一致的结果——这是交叉验证，不是互为 oracle。"""
    a, b, a_scale, b_scale = _make_operands(64, 2560, 6144)
    out_a = fp8_gemm_scaled_mm(a, b, a_scale, b_scale, out_dtype=torch.bfloat16)
    out_b = fp8_gemm_triton_epilogue(a, b, a_scale, b_scale, out_dtype=torch.bfloat16)
    sqnr = _sqnr_db(out_a.float(), out_b.float())
    assert sqnr >= SQNR_MIN_DB, f"两后端 SQNR {sqnr:.1f} dB 低于门限 {SQNR_MIN_DB} dB"
