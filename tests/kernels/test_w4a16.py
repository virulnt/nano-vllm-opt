"""W4A16 Triton contract and autotune-key regression tests."""

import pytest
import torch

from operators.w4a16.pytorch import w4a16_gemm_reference
from operators.w4a16.triton import M_BUCKET_CAP, m_bucket, w4a16_gemm
from operators.w4a16.triton.kernel import _w4a16_kernel


def test_w4a16_rejects_nonpositive_or_nondivisible_group_size_before_launch():
    x = torch.zeros(1, 128, dtype=torch.float16)
    qweight = torch.zeros(16, 64, dtype=torch.int32)
    scales = torch.ones(1, 64, dtype=torch.float16)

    with pytest.raises(ValueError, match="正整数"):
        w4a16_gemm(x, qweight, scales, 0)
    with pytest.raises(ValueError, match="整除 K"):
        w4a16_gemm(x, qweight, scales, 48)


@pytest.mark.parametrize(
    ("m", "expected"),
    [(0, 1), (1, 1), (2, 2), (3, 4), (127, 128), (128, 128), (129, M_BUCKET_CAP)],
)
def test_w4a16_m_bucket_is_power_of_two_capped(m, expected):
    assert m_bucket(m) == expected


@pytest.mark.gpu
def test_w4a16_m_bucket_bounds_autotune_cache_and_preserves_oracle():
    torch.manual_seed(17)
    k, n, group_size = 128, 64, 128
    qweight = torch.randint(-(2**31), 2**31 - 1, (k // 8, n), dtype=torch.int32, device="cuda")
    scales = torch.rand(1, n, dtype=torch.float16, device="cuda") + 1e-2

    _w4a16_kernel.cache.clear()
    for m in (1, 2, 3, 4, 7, 8, 15, 16, 33, 64, 127, 128, 129, 511):
        x = torch.randn(m, k, dtype=torch.float16, device="cuda")
        actual = w4a16_gemm(x, qweight, scales, group_size)
        expected = w4a16_gemm_reference(x, qweight, scales, group_size)
        relative_error = (actual.float() - expected.float()).abs().max() / expected.float().abs().max()
        assert relative_error.item() < 4e-3

    assert len(_w4a16_kernel.cache) <= 8, "连续 M 不得为每个值新增一个 autotune key"
