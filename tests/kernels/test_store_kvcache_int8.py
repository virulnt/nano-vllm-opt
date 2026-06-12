"""融合 quantize-and-scatter INT8 写核测试。"""

import pytest
import torch

from myvllm.kernels.int8_kv_reference import scatter_int8_reference
from myvllm.kernels.store_kvcache_int8 import quantize_and_scatter_int8

# 本文件每个用例都要真实 CUDA（Triton kernel / CUDA graph / 设备张量），
# 由根 conftest 的 gpu marker 钩子统一在无卡环境跳过。
pytestmark = pytest.mark.gpu


def _make_cache(dtype, num_blocks=4, block_size=256, heads=2, head_dim=64):
    k_cache = torch.full(
        (num_blocks, block_size, heads, head_dim),
        13,
        dtype=torch.uint8,
        device="cuda",
    )
    v_cache = torch.full_like(k_cache, 17)
    k_qparams = torch.full(
        (num_blocks, block_size, heads, 2),
        -2,
        dtype=dtype,
        device="cuda",
    )
    v_qparams = torch.full_like(k_qparams, 3)
    return k_cache, v_cache, k_qparams, v_qparams


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("head_dim", [64, 80, 128])
def test_quantize_and_scatter_int8_matches_reference_bitwise(dtype, head_dim):
    torch.manual_seed(head_dim)
    key = torch.randn(5, 2, head_dim, dtype=dtype, device="cuda")
    value = torch.randn_like(key)
    slots = torch.tensor([0, 257, -1, 511, 768], dtype=torch.int32, device="cuda")
    actual = _make_cache(dtype, head_dim=head_dim)
    expected = tuple(tensor.clone() for tensor in actual)

    scatter_int8_reference(key, value, slots, *expected)
    quantize_and_scatter_int8(key, value, slots, *actual)

    for got, want in zip(actual, expected):
        assert torch.equal(got, want)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_quantize_and_scatter_int8_supports_fused_qkv_strided_views(dtype):
    torch.manual_seed(7)
    num_tokens, heads, head_dim = 5, 2, 64
    fused = torch.randn(
        num_tokens,
        5 * heads * head_dim,
        dtype=dtype,
        device="cuda",
    )
    key = fused[:, heads * head_dim : 2 * heads * head_dim].view(
        num_tokens, heads, head_dim
    )
    value = fused[:, 3 * heads * head_dim : 4 * heads * head_dim].view(
        num_tokens, heads, head_dim
    )
    assert key.stride(0) != key.shape[1] * key.shape[2]
    slots = torch.tensor([0, 256, 512, 513, 769], dtype=torch.int32, device="cuda")
    actual = _make_cache(dtype)
    expected = tuple(tensor.clone() for tensor in actual)

    scatter_int8_reference(key, value, slots, *expected)
    quantize_and_scatter_int8(key, value, slots, *actual)

    for got, want in zip(actual, expected):
        assert torch.equal(got, want)


def test_quantize_and_scatter_int8_rejects_signed_payload():
    key = torch.randn(1, 2, 64, dtype=torch.float16, device="cuda")
    value = torch.randn_like(key)
    slots = torch.zeros(1, dtype=torch.int32, device="cuda")
    k_cache, v_cache, k_qparams, v_qparams = _make_cache(torch.float16)

    with pytest.raises(TypeError, match="payload"):
        quantize_and_scatter_int8(
            key,
            value,
            slots,
            k_cache.to(torch.int8),
            v_cache,
            k_qparams,
            v_qparams,
        )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_quantize_and_scatter_int8_masks_padding_and_keeps_kv_qparams_independent(
    dtype,
):
    key = torch.linspace(1, 9, 80, dtype=dtype, device="cuda").reshape(1, 1, 80)
    value = -torch.linspace(2, 6, 80, dtype=dtype, device="cuda").reshape(1, 1, 80)
    slots = torch.tensor([0], dtype=torch.int32, device="cuda")
    actual = _make_cache(dtype, heads=1, head_dim=80)
    expected = tuple(tensor.clone() for tensor in actual)

    scatter_int8_reference(key, value, slots, *expected)
    quantize_and_scatter_int8(key, value, slots, *actual)

    for got, want in zip(actual, expected):
        assert torch.equal(got, want)
    assert not torch.equal(actual[2][0, 0], actual[3][0, 0])


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_quantize_and_scatter_int8_matches_reference_fallbacks(dtype):
    key = torch.full((2, 1, 64), 3.5, dtype=dtype, device="cuda")
    value = torch.full((2, 1, 64), -7.0, dtype=dtype, device="cuda")
    if dtype == torch.float16:
        key[1, 0, 0] = 32768.0
        key[1, 0, 1:] = 32800.0
    slots = torch.tensor([0, 257], dtype=torch.int32, device="cuda")
    actual = _make_cache(dtype, heads=1)
    expected = tuple(tensor.clone() for tensor in actual)

    scatter_int8_reference(key, value, slots, *expected)
    quantize_and_scatter_int8(key, value, slots, *actual)

    for got, want in zip(actual, expected):
        assert torch.equal(got, want)


def test_quantize_and_scatter_int8_is_cuda_graph_capturable():
    dtype = torch.bfloat16
    key = torch.randn(4, 2, 64, dtype=dtype, device="cuda")
    value = torch.randn_like(key)
    slots = torch.tensor([0, 1, 256, 257], dtype=torch.int32, device="cuda")
    cache = _make_cache(dtype)
    quantize_and_scatter_int8(key, value, slots, *cache)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        quantize_and_scatter_int8(key, value, slots, *cache)

    for seed in range(3):
        torch.manual_seed(seed)
        new_key = torch.randn_like(key)
        new_value = torch.randn_like(value)
        key.copy_(new_key)
        value.copy_(new_value)
        graph.replay()
        expected = _make_cache(dtype)
        scatter_int8_reference(new_key, new_value, slots, *expected)
        for got, want in zip(cache, expected):
            assert torch.equal(got, want)
