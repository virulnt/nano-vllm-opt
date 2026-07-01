"""W4A16 固定 Triton 生产 kernel 的契约与 autotune-key 回归测试。"""

import pytest
import torch

from myvllm.layers.w4a16_triton import (
    _M_BUCKET_CAP,
    _m_bucket,
    _w4a16_kernel,
    w4a16_gemm,
)


def _w4a16_reference(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """用显式 nibble 解包与 FP32 GEMM 构造独立数值 oracle。"""
    k, n = qweight.shape[0] * 8, qweight.shape[1]
    packed = qweight.to(torch.int64)                         # (K/8, N)
    nibbles = torch.stack([(packed >> (4 * i)) & 0xF for i in range(8)], dim=1)
    values = nibbles.reshape(k, n).float() - 8.0              # (K, N)
    weight = values * scales.float().repeat_interleave(group_size, dim=0)
    output = x.reshape(-1, k).float() @ weight                # (M, N)
    return output.to(x.dtype).reshape(*x.shape[:-1], n)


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
    [(0, 1), (1, 1), (2, 2), (3, 4), (127, 128), (128, 128), (129, _M_BUCKET_CAP)],
)
def test_w4a16_m_bucket_is_power_of_two_capped(m, expected):
    assert _m_bucket(m) == expected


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
        expected = _w4a16_reference(x, qweight, scales, group_size)
        relative_error = (actual.float() - expected.float()).abs().max() / expected.float().abs().max()
        assert relative_error.item() < 4e-3

    assert len(_w4a16_kernel.cache) <= 8, "连续 M 不得为每个值新增一个 autotune key"


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("k", "n", "group_size", "packed_value", "scale_value"),
    [
        (480, 100, 24, 0, 0.05),
        (256, 33, 128, -1, 5.0),
        (256, 33, 128, -1, 1e-4),
    ],
)
def test_w4a16_preserves_packing_and_non_aligned_boundaries(
    k, n, group_size, packed_value, scale_value
):
    qweight = torch.full((k // 8, n), packed_value, dtype=torch.int32, device="cuda")
    scales = torch.full((k // group_size, n), scale_value, dtype=torch.float16, device="cuda")
    x = torch.randn(3, k, dtype=torch.float16, device="cuda")

    actual = w4a16_gemm(x, qweight, scales, group_size)
    expected = _w4a16_reference(x, qweight, scales, group_size)
    torch.testing.assert_close(actual, expected, rtol=4e-3, atol=1e-3)

    zero_actual = w4a16_gemm(torch.zeros_like(x), qweight, scales, group_size)
    assert torch.count_nonzero(zero_actual) == 0


@pytest.mark.gpu
def test_w4a16_supports_cuda_graph_replay():
    torch.manual_seed(23)
    k, n, group_size = 128, 64, 128
    qweight = torch.randint(-(2**31), 2**31 - 1, (k // 8, n), dtype=torch.int32, device="cuda")
    scales = torch.rand(1, n, dtype=torch.float16, device="cuda") + 1e-2
    static_x = torch.randn(4, k, dtype=torch.float16, device="cuda")

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            w4a16_gemm(static_x, qweight, scales, group_size)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_out = w4a16_gemm(static_x, qweight, scales, group_size)

    next_x = torch.randn_like(static_x)
    static_x.copy_(next_x)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(graph_out, w4a16_gemm(next_x, qweight, scales, group_size))
