"""融合 quantize-and-scatter INT8 写核测试（scale-only 对称契约）。

判据是**与 PyTorch oracle 逐位相等**，不是容差比对：写侧只有 absmax 归约、一次
`div.rn.f32`、`floor(x+0.5)` 与钳位，两侧的每一步都能对上，容差会把舍入模式的
分歧（截断 vs round-half-up）盖掉——那正是这条路径最容易写错的地方。
"""

import pytest
import torch

from operators.kv_cache.pytorch import scatter_int8_reference
from operators.kv_cache.triton import quantize_and_scatter_int8

# 本文件每个用例都要真实 CUDA（Triton kernel / CUDA graph / 设备张量），
# 由根 conftest 的 gpu marker 钩子统一在无卡环境跳过。
pytestmark = pytest.mark.gpu


def _make_cache(num_blocks=4, block_size=256, heads=2, head_dim=64):
    """预填非零毒值：未被 slot_mapping 命中的位置必须原样保留。"""
    k_cache = torch.full(
        (num_blocks, block_size, heads, head_dim),
        13,
        dtype=torch.int8,
        device="cuda",
    )
    v_cache = torch.full_like(k_cache, -17)
    k_scales = torch.full(
        (num_blocks, block_size, heads),
        -2.0,
        dtype=torch.float32,
        device="cuda",
    )
    v_scales = torch.full_like(k_scales, 3.0)
    return k_cache, v_cache, k_scales, v_scales


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("head_dim", [64, 80, 128])
def test_quantize_and_scatter_int8_matches_reference_bitwise(dtype, head_dim):
    torch.manual_seed(head_dim)
    key = torch.randn(5, 2, head_dim, dtype=dtype, device="cuda")
    value = torch.randn_like(key)
    slots = torch.tensor([0, 257, -1, 511, 768], dtype=torch.int32, device="cuda")
    actual = _make_cache(head_dim=head_dim)
    expected = tuple(tensor.clone() for tensor in actual)

    scatter_int8_reference(key, value, slots, *expected)
    quantize_and_scatter_int8(key, value, slots, *actual)

    for got, want in zip(actual, expected):
        assert torch.equal(got, want)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("head_dim", [17, 64, 80, 128, 192, 256, 384])
def test_cuda_store_int8_matches_reference_bitwise(dtype, head_dim):
    """原生 CUDA 写核是独立实现，INT8 payload 与 FP32 缩放页仍必须逐位相等。

    head_dim 同时锁两条访存路径：64/128/256 的 count 是 2 的幂，走 warp 向量核；
    17/80/192/384 的 count 不是 2 的幂或不能整除，落回 128-thread 标量核。192/384
    曾让 warp 核以 cudaErrorMisalignedAddress 失败（奇数 lane 只对齐到 4 字节）。
    """
    from operators.kv_cache.cuda import store_int8 as store_int8_cuda

    torch.manual_seed(70 + head_dim)
    key = torch.randn(5, 2, head_dim, dtype=dtype, device="cuda")
    value = torch.randn_like(key)
    slots = torch.tensor([0, 17, -1, 33, 48], dtype=torch.int32, device="cuda")
    actual = _make_cache(head_dim=head_dim)
    expected = tuple(tensor.clone() for tensor in actual)

    scatter_int8_reference(key, value, slots, *expected)
    store_int8_cuda(key, value, slots, *actual)

    for got, want in zip(actual, expected):
        assert torch.equal(got, want)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cuda_store_int8_matches_reference_on_misaligned_head_stride(dtype):
    """head stride 为奇数时行基址只对齐到 2 字节，warp 向量核的宽度前提不成立。

    分派按实际地址而不是形状判定，这一路必须落回标量核并保持逐位相等；判据用
    head_dim=128（形状本身满足 warp 路径）以确保失败原因只能是 stride。
    """
    from operators.kv_cache.cuda import store_int8 as store_int8_cuda

    head_dim = 128
    torch.manual_seed(1281)
    # 末维多留一列再切掉，得到 stride(1)=129（奇数）、stride(2)=1 的非连续视图
    padded = torch.randn(5, 2, head_dim + 1, dtype=dtype, device="cuda")
    key = padded[..., :head_dim]
    value = torch.randn_like(padded)[..., :head_dim]
    assert key.stride(1) % 2 == 1 and key.stride(2) == 1
    slots = torch.tensor([0, 17, -1, 33, 48], dtype=torch.int32, device="cuda")
    actual = _make_cache(head_dim=head_dim)
    expected = tuple(tensor.clone() for tensor in actual)

    scatter_int8_reference(key, value, slots, *expected)
    store_int8_cuda(key, value, slots, *actual)

    for got, want in zip(actual, expected):
        assert torch.equal(got, want)


@pytest.mark.parametrize(
    ("target", "invalid"),
    [("key", float("nan")), ("key", float("inf")), ("value", float("-inf"))],
)
def test_cuda_store_int8_nonfinite_input_matches_reference(target, invalid):
    """非有限输入不再由 wrapper 主机同步拒绝：该 (token, kv_head) 向量整体收敛到
    ``scale=1, payload=0``，原生 CUDA 与 PyTorch oracle 必须逐位一致（T7）。
    """
    from operators.kv_cache.cuda import store_int8 as store_int8_cuda

    key = torch.randn(1, 1, 64, dtype=torch.float16, device="cuda")
    value = torch.randn_like(key)
    (key if target == "key" else value)[0, 0, 0] = invalid
    slots = torch.zeros(1, dtype=torch.int32, device="cuda")
    actual = _make_cache(heads=1)
    expected = tuple(tensor.clone() for tensor in actual)

    scatter_int8_reference(key, value, slots, *expected)
    store_int8_cuda(key, value, slots, *actual)

    for got, want in zip(actual, expected):
        assert torch.equal(got, want)
    # 只有被污染的一侧（key 或 value）的向量应退化；另一侧是普通随机输入，
    # 按正常路径量化，不应被这条 NaN/Inf 波及。
    payload_idx, scale_idx = (0, 2) if target == "key" else (1, 3)
    assert torch.equal(
        actual[payload_idx][0, 0, 0], torch.zeros(64, dtype=torch.int8, device="cuda")
    )
    assert actual[scale_idx][0, 0, 0].item() == 1.0


@pytest.mark.parametrize(
    ("target", "invalid"),
    [("key", float("nan")), ("key", float("inf")), ("value", float("-inf"))],
)
def test_nonfinite_vector_contributes_zero_eviction_score(target, invalid):
    """三条 INT8 写入实现都不能把无效向量的 NaN/Inf 留在 PagedEviction 分数中。"""
    from operators.kv_cache.cuda import store_int8 as store_int8_cuda

    key = torch.randn(1, 1, 64, dtype=torch.float16, device="cuda")
    value = torch.randn_like(key)
    (key if target == "key" else value)[0, 0, 0] = invalid
    slots = torch.zeros(1, dtype=torch.int32, device="cuda")

    for store in (scatter_int8_reference, quantize_and_scatter_int8, store_int8_cuda):
        cache = _make_cache(heads=1)
        score_sum = torch.zeros(cache[0].shape[0], dtype=torch.float32, device="cuda")
        store(key, value, slots, *cache, score_sum=score_sum)
        assert torch.isfinite(score_sum).all()
        assert torch.equal(score_sum, torch.zeros_like(score_sum))


@pytest.mark.parametrize("backend", ["pytorch", "triton", "cuda"])
def test_int8_query_score_target_matches_independent_oracle(backend):
    from operators.kv_cache.cuda import store_int8 as store_int8_cuda

    torch.manual_seed(91)
    key = torch.randn(4, 2, 64, dtype=torch.float16, device="cuda")
    value = torch.randn_like(key)
    key[2, 0, 0] = float("nan")
    slots = torch.tensor([0, -1, 17, 2], dtype=torch.int32, device="cuda")
    cache = _make_cache(block_size=16)
    actual = torch.zeros(4, dtype=torch.float32, device="cuda")
    stores = {
        "pytorch": scatter_int8_reference,
        "triton": quantize_and_scatter_int8,
        "cuda": store_int8_cuda,
    }

    stores[backend](
        key, value, slots, *cache, score_target=actual, by_query=True
    )

    finite = torch.isfinite(key).all(-1) & torch.isfinite(value).all(-1)
    ratio = value.float().norm(dim=-1) / (key.float().norm(dim=-1) + 1e-6)
    expected = torch.where(finite, ratio, torch.zeros_like(ratio)).sum(-1)
    expected[slots == -1] = 0
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_cuda_store_int8_is_cuda_graph_capturable():
    """写核 wrapper 去掉主机同步后，原生 CUDA backend 必须能被 CUDA graph 捕获（T7）。"""
    from operators.kv_cache.cuda import store_int8 as store_int8_cuda

    dtype = torch.bfloat16
    key = torch.randn(4, 2, 64, dtype=dtype, device="cuda")
    value = torch.randn_like(key)
    slots = torch.tensor([0, 1, 256, 257], dtype=torch.int32, device="cuda")
    cache = _make_cache()
    store_int8_cuda(key, value, slots, *cache)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        store_int8_cuda(key, value, slots, *cache)

    for seed in range(3):
        torch.manual_seed(seed)
        new_key = torch.randn_like(key)
        new_value = torch.randn_like(value)
        key.copy_(new_key)
        value.copy_(new_value)
        graph.replay()
        expected = _make_cache()
        scatter_int8_reference(new_key, new_value, slots, *expected)
        for got, want in zip(cache, expected):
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
    actual = _make_cache()
    expected = tuple(tensor.clone() for tensor in actual)

    scatter_int8_reference(key, value, slots, *expected)
    quantize_and_scatter_int8(key, value, slots, *actual)

    for got, want in zip(actual, expected):
        assert torch.equal(got, want)


def test_quantize_and_scatter_int8_rejects_unsigned_payload_and_half_scales():
    """旧非对称契约的 uint8 payload 与模型 dtype 缩放页都必须被显式拒绝。"""
    key = torch.randn(1, 2, 64, dtype=torch.float16, device="cuda")
    value = torch.randn_like(key)
    slots = torch.zeros(1, dtype=torch.int32, device="cuda")
    k_cache, v_cache, k_scales, v_scales = _make_cache()

    with pytest.raises(TypeError, match="payload"):
        quantize_and_scatter_int8(
            key,
            value,
            slots,
            k_cache.view(torch.uint8),
            v_cache,
            k_scales,
            v_scales,
        )
    with pytest.raises(TypeError, match="缩放页"):
        quantize_and_scatter_int8(
            key,
            value,
            slots,
            k_cache,
            v_cache,
            k_scales.half(),
            v_scales,
        )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_quantize_and_scatter_int8_masks_padding_and_keeps_kv_scales_independent(
    dtype,
):
    key = torch.linspace(1, 9, 80, dtype=dtype, device="cuda").reshape(1, 1, 80)
    value = -torch.linspace(2, 6, 80, dtype=dtype, device="cuda").reshape(1, 1, 80)
    slots = torch.tensor([0], dtype=torch.int32, device="cuda")
    actual = _make_cache(heads=1, head_dim=80)
    expected = tuple(tensor.clone() for tensor in actual)

    scatter_int8_reference(key, value, slots, *expected)
    quantize_and_scatter_int8(key, value, slots, *actual)

    for got, want in zip(actual, expected):
        assert torch.equal(got, want)
    assert not torch.equal(actual[2][0, 0], actual[3][0, 0])


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_quantize_and_scatter_int8_matches_reference_at_quant_boundaries(dtype):
    """常量向量、模型 dtype 极值、全零向量三种边界仍须与 oracle 逐位相等。

    全零向量是 scale-only 契约唯一的退化情形：absmax=0 时缩放因子被
    `KV_SCALE_MIN` 钳住，payload 全 0；旧非对称契约里 `max == min` 那条
    退化分支在这里换成了这一条。"""
    key = torch.full((3, 1, 64), 3.5, dtype=dtype, device="cuda")
    value = torch.full((3, 1, 64), -7.0, dtype=dtype, device="cuda")
    if dtype == torch.float16:
        key[1, 0, 0] = 32768.0
        key[1, 0, 1:] = 32800.0
    key[2] = 0.0
    value[2] = 0.0
    slots = torch.tensor([0, 257, 513], dtype=torch.int32, device="cuda")
    actual = _make_cache(heads=1)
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
    cache = _make_cache()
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
        expected = _make_cache()
        scatter_int8_reference(new_key, new_value, slots, *expected)
        for got, want in zip(cache, expected):
            assert torch.equal(got, want)
