"""融合 FP8 E4M3FN KV 写入核测试。

FP8 的 Triton/PyTorch 中点舍入方向并不完全相同，不能照搬 INT8 的逐位判据。这里的
两级门禁是 spec §2.4 的契约：反量化值在 FP8 一 ULP 对应的相对容差内，payload 的
不同元素不超过 1%，且任何不同至多一 ULP。量化前的显式 ±finfo.max 钳位必须让 BF16
极值也不会写出 NaN。
"""

import pytest
import torch

from operators.kv_cache.cuda import store_fp8
from operators.kv_cache.pytorch import (
    dequantize_symmetric_fp8,
    scatter_fp8_reference,
)
from operators.kv_cache.triton import quantize_and_scatter_per_token_head

pytestmark = pytest.mark.gpu

FP8 = torch.float8_e4m3fn
FP8_MISMATCH_RATIO_LIMIT = 0.01
# E4M3FN 最高档相邻有限值的相对间距为 12.5%；再给 scale 的 FP32 舍入余量。
FP8_DEQUANT_RTOL = 0.13


def _make_cache(num_blocks=4, block_size=16, heads=2, head_dim=64):
    k_cache = torch.full(
        (num_blocks, block_size, heads, head_dim), 13.0, dtype=FP8, device="cuda"
    )
    v_cache = torch.full_like(k_cache, -17.0)
    k_scales = torch.full(
        (num_blocks, block_size, heads), -2.0, dtype=torch.float32, device="cuda"
    )
    v_scales = torch.full_like(k_scales, 3.0)
    return k_cache, v_cache, k_scales, v_scales


def _ordered_fp8_codes(payload: torch.Tensor) -> torch.Tensor:
    """把 E4M3FN sign-magnitude bit pattern 映射到单调数轴，供 ULP 距离计算。"""
    bits = payload.view(torch.uint8).to(torch.int16)
    magnitude = bits & 0x7F
    return torch.where((bits & 0x80) != 0, 0x80 - magnitude, 0x80 + magnitude)


def _assert_fp8_payload_contract(actual: torch.Tensor, expected: torch.Tensor) -> None:
    actual_bits = actual.view(torch.uint8)
    expected_bits = expected.view(torch.uint8)
    ulp = (_ordered_fp8_codes(actual) - _ordered_fp8_codes(expected)).abs()
    mismatch_ratio = (actual_bits != expected_bits).float().mean().item()
    assert ulp.max().item() <= 1, f"FP8 payload 最大 ULP 距离为 {ulp.max().item()}"
    assert mismatch_ratio <= FP8_MISMATCH_RATIO_LIMIT, (
        f"FP8 payload 不一致比例 {mismatch_ratio:.4%} 超过 "
        f"{FP8_MISMATCH_RATIO_LIMIT:.2%}"
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("head_dim", [64, 80, 128])
def test_quantize_and_scatter_fp8_has_bounded_payload_and_dequant_error(dtype, head_dim):
    torch.manual_seed(100 + head_dim)
    key = (torch.randn(5, 2, head_dim, dtype=dtype, device="cuda") * 100).to(dtype)
    value = (torch.randn_like(key) * 100).to(dtype)
    slots = torch.tensor([0, 17, -1, 33, 48], dtype=torch.int32, device="cuda")
    actual = _make_cache(head_dim=head_dim)
    expected = tuple(tensor.clone() for tensor in actual)

    scatter_fp8_reference(key, value, slots, *expected)
    quantize_and_scatter_per_token_head(key, value, slots, *actual)

    valid = slots[slots != -1].long()
    for actual_cache, expected_cache, actual_scales, expected_scales in (
        (actual[0], expected[0], actual[2], expected[2]),
        (actual[1], expected[1], actual[3], expected[3]),
    ):
        actual_payload = actual_cache.view(-1, 2, head_dim)[valid]
        expected_payload = expected_cache.view(-1, 2, head_dim)[valid]
        actual_scale = actual_scales.view(-1, 2)[valid]
        expected_scale = expected_scales.view(-1, 2)[valid]
        torch.testing.assert_close(actual_scale, expected_scale, rtol=1e-5, atol=0.0)
        actual_dequant = dequantize_symmetric_fp8(actual_payload, actual_scale, dtype)
        expected_dequant = dequantize_symmetric_fp8(expected_payload, expected_scale, dtype)
        torch.testing.assert_close(
            actual_dequant, expected_dequant, rtol=FP8_DEQUANT_RTOL, atol=1e-3
        )
        _assert_fp8_payload_contract(actual_payload, expected_payload)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("head_dim", [17, 64, 80, 128, 192, 256, 384])
def test_cuda_store_fp8_matches_independent_oracle(dtype, head_dim):
    """64/128/256 的 count 是 2 的幂，走 warp 向量核；17/80/192/384 落回标量核。"""
    torch.manual_seed(211 + head_dim)
    key = (torch.randn(5, 2, head_dim, dtype=dtype, device="cuda") * 100).to(dtype)
    value = (torch.randn_like(key) * 100).to(dtype)
    slots = torch.tensor([0, 17, -1, 33, 48], dtype=torch.int32, device="cuda")
    actual = _make_cache(head_dim=head_dim)
    expected = tuple(tensor.clone() for tensor in actual)
    scatter_fp8_reference(key, value, slots, *expected)
    store_fp8(key, value, slots, *actual)

    valid = slots[slots != -1].long()
    for actual_cache, expected_cache, actual_scales, expected_scales in (
        (actual[0], expected[0], actual[2], expected[2]),
        (actual[1], expected[1], actual[3], expected[3]),
    ):
        actual_payload = actual_cache.view(-1, 2, head_dim)[valid]
        expected_payload = expected_cache.view(-1, 2, head_dim)[valid]
        torch.testing.assert_close(
            actual_scales.view(-1, 2)[valid], expected_scales.view(-1, 2)[valid], rtol=1e-5, atol=0.0
        )
        _assert_fp8_payload_contract(actual_payload, expected_payload)


@pytest.mark.parametrize("backend", ["pytorch", "triton", "cuda"])
@pytest.mark.parametrize("layer_id", [0, 1])
def test_fp8_score_saturates_when_finite_ratio_exceeds_fp32(backend, layer_id):
    key = torch.zeros(1, 1, 128, dtype=torch.bfloat16, device="cuda")
    value = torch.full_like(key, torch.finfo(torch.bfloat16).max)
    slots = torch.tensor([3], dtype=torch.int32, device="cuda")
    cache = _make_cache(block_size=16, heads=1, head_dim=128)
    maximum = torch.finfo(torch.float32).max
    initial = maximum * 0.75 if layer_id else -3.0
    score = torch.full(cache[0].shape[:-1], initial, dtype=torch.float32, device="cuda")
    stores = {
        "pytorch": scatter_fp8_reference,
        "triton": quantize_and_scatter_per_token_head,
        "cuda": store_fp8,
    }

    stores[backend](key, value, slots, *cache, score_sum=score, layer_id=layer_id)

    assert torch.isfinite(score).all()
    assert score.view(-1, 1)[3, 0].item() == maximum


def test_cuda_store_fp8_handles_nonfinite_vectors_and_cudagraph_replay():
    """FP8 CUDA 写侧不得以主机同步拒绝 NaN/Inf，capture/replay 后仍遵守收敛契约。"""
    key = torch.randn(2, 1, 64, dtype=torch.float16, device="cuda")
    value = torch.randn_like(key)
    key[0, 0, 5] = float("nan")
    value[1, 0, 11] = float("inf")
    slots = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    k_cache, v_cache, k_scales, v_scales = _make_cache(num_blocks=1, heads=1)
    store_fp8(key, value, slots, k_cache, v_cache, k_scales, v_scales)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        store_fp8(key, value, slots, k_cache, v_cache, k_scales, v_scales)
    graph.replay()

    # scale/payload 按 K、V 向量分别绑定：NaN K 不会抹掉同 token 的有限 V，反之亦然。
    assert k_scales[0, 0, 0].item() == 1.0
    assert torch.count_nonzero(k_cache[0, 0]).item() == 0
    assert v_scales[0, 1, 0].item() == 1.0
    assert torch.count_nonzero(v_cache[0, 1]).item() == 0


def test_cuda_store_fp8_score_sum_matches_independent_oracle():
    torch.manual_seed(227)
    key = torch.randn(4, 2, 64, dtype=torch.float16, device="cuda")
    value = torch.randn_like(key)
    slots = torch.tensor([0, 1, 16, 17], dtype=torch.int32, device="cuda")
    actual = _make_cache()
    expected = tuple(tensor.clone() for tensor in actual)
    actual_score = torch.zeros(actual[0].shape[:-1], dtype=torch.float32, device="cuda")
    expected_score = torch.zeros_like(actual_score)
    scatter_fp8_reference(key, value, slots, *expected, score_sum=expected_score)
    store_fp8(key, value, slots, *actual, score_sum=actual_score)
    torch.testing.assert_close(actual_score, expected_score, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("backend", ["pytorch", "triton", "cuda"])
def test_fp8_token_head_score_overwrite_matches_independent_oracle(backend):
    torch.manual_seed(229)
    key = torch.randn(4, 2, 64, dtype=torch.bfloat16, device="cuda")
    value = torch.randn_like(key)
    value[2, 1, 0] = float("inf")
    slots = torch.tensor([0, -1, 16, 17], dtype=torch.int32, device="cuda")
    cache = _make_cache()
    actual = torch.full(cache[0].shape[:-1], -3.0, dtype=torch.float32, device="cuda")
    stores = {
        "pytorch": scatter_fp8_reference,
        "triton": quantize_and_scatter_per_token_head,
        "cuda": store_fp8,
    }

    stores[backend](key, value, slots, *cache, score_sum=actual, layer_id=0)

    finite = torch.isfinite(key).all(-1) & torch.isfinite(value).all(-1)
    ratio = value.float().norm(dim=-1) / (key.float().norm(dim=-1) + 1e-6)
    ratio = torch.where(finite, ratio, torch.zeros_like(ratio))
    expected = torch.full_like(actual, -3.0)
    valid = slots != -1
    expected.view(-1, 2)[slots[valid].long()] = ratio[valid]
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("backend", ["pytorch", "triton", "cuda"])
def test_fp8_different_layers_accumulate_against_float64_oracle(backend):
    torch.manual_seed(303)
    slots = torch.tensor([2, 19, 7], dtype=torch.int32, device="cuda")
    layers = [
        (
            torch.randn(3, 2, 64, dtype=torch.bfloat16, device="cuda"),
            torch.randn(3, 2, 64, dtype=torch.bfloat16, device="cuda"),
        )
        for _ in range(2)
    ]
    cache = _make_cache(block_size=16)
    actual = torch.full(cache[0].shape[:-1], -5.0, dtype=torch.float32, device="cuda")
    stores = {
        "pytorch": scatter_fp8_reference,
        "triton": quantize_and_scatter_per_token_head,
        "cuda": store_fp8,
    }
    for layer_id, (key, value) in enumerate(layers):
        stores[backend](
            key, value, slots, *cache, score_sum=actual, layer_id=layer_id
        )

    expected = torch.full_like(actual, -5.0)
    contribution = sum(
        value.double().norm(dim=-1) / (key.double().norm(dim=-1) + 1e-6)
        for key, value in layers
    ).float()
    expected.view(-1, 2)[slots.long()] = contribution
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("backend", ["pytorch", "triton", "cuda"])
@pytest.mark.parametrize("layer_id", [0, 1])
def test_fp8_finite_bf16_extrema_produce_finite_stable_score(backend, layer_id):
    limit = torch.finfo(torch.bfloat16).max
    key = torch.full((1, 1, 128), limit, dtype=torch.bfloat16, device="cuda")
    value = key.clone()
    slots = torch.tensor([3], dtype=torch.int32, device="cuda")
    cache = _make_cache(block_size=16, heads=1, head_dim=128)
    initial = 0.0 if layer_id == 0 else 2.0
    score = torch.full(cache[0].shape[:-1], initial, dtype=torch.float32, device="cuda")
    stores = {
        "pytorch": scatter_fp8_reference,
        "triton": quantize_and_scatter_per_token_head,
        "cuda": store_fp8,
    }

    stores[backend](key, value, slots, *cache, score_sum=score, layer_id=layer_id)

    assert torch.isfinite(score).all()
    assert score.view(-1, 1)[3, 0].item() == pytest.approx(initial + 1.0)


@pytest.mark.parametrize("backend", ["pytorch", "triton", "cuda"])
@pytest.mark.parametrize(
    ("key_val", "value_val"),
    [(1e-38, 1.0), (1e-20, 1e20), (0.0, 1.0)],
    ids=["tiny_key_normal_value", "tiny_key_huge_value", "zero_key"],
)
def test_fp8_small_key_absmax_produces_finite_stable_score(backend, key_val, value_val):
    """极小 key_absmax 不得让分数溢出成 inf（对照 test_int8 同名用例，见其 docstring）。

    分数计算发生在 FP8 量化之前的原精度 K/V 上，与 payload 精度无关，因此
    直接复用 float64 norm 比值作为独立 oracle，不牵涉 FP8 舍入容差。
    """
    key = torch.full((1, 1, 128), key_val, dtype=torch.bfloat16, device="cuda")
    value = torch.full((1, 1, 128), value_val, dtype=torch.bfloat16, device="cuda")
    slots = torch.tensor([3], dtype=torch.int32, device="cuda")
    cache = _make_cache(block_size=16, heads=1, head_dim=128)
    score = torch.zeros(cache[0].shape[:-1], dtype=torch.float32, device="cuda")
    stores = {
        "pytorch": scatter_fp8_reference,
        "triton": quantize_and_scatter_per_token_head,
        "cuda": store_fp8,
    }

    stores[backend](key, value, slots, *cache, score_sum=score, layer_id=0)

    expected = (
        value.double().norm(dim=-1) / (key.double().norm(dim=-1) + 1e-6)
    ).item()
    assert torch.isfinite(score).all()
    assert score.view(-1, 1)[3, 0].item() == pytest.approx(expected, rel=1e-4)


def test_quantize_and_scatter_fp8_supports_eviction_score_sidecar():
    torch.manual_seed(103)
    key = torch.randn(4, 2, 64, dtype=torch.float16, device="cuda")
    value = torch.randn_like(key)
    slots = torch.tensor([0, 1, 16, 17], dtype=torch.int32, device="cuda")
    actual = _make_cache()
    expected = tuple(tensor.clone() for tensor in actual)
    actual_score = torch.zeros(actual[0].shape[:-1], dtype=torch.float32, device="cuda")
    expected_score = torch.zeros_like(actual_score)

    scatter_fp8_reference(key, value, slots, *expected, score_sum=expected_score)
    quantize_and_scatter_per_token_head(
        key, value, slots, *actual, score_sum=actual_score
    )

    torch.testing.assert_close(actual_score, expected_score, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_quantize_and_scatter_fp8_clamps_extrema_before_conversion(dtype):
    limit = torch.finfo(dtype).max
    key = torch.full((2, 1, 64), limit, dtype=dtype, device="cuda")
    value = torch.full_like(key, -limit)
    slots = torch.tensor([0, 16], dtype=torch.int32, device="cuda")
    k_cache, v_cache, k_scales, v_scales = _make_cache(heads=1)

    quantize_and_scatter_per_token_head(
        key, value, slots, k_cache, v_cache, k_scales, v_scales
    )

    assert torch.isfinite(k_cache.float()).all()
    assert torch.isfinite(v_cache.float()).all()
    assert torch.isfinite(k_scales).all()
    assert torch.isfinite(v_scales).all()
    assert k_cache.view(-1, 1, 64)[slots.long()].float().abs().max().item() == (
        torch.finfo(FP8).max
    )
