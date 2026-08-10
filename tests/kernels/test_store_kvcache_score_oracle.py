"""INT8/FP8 驱逐分数核心数值不变式的 CPU 回归测试。

这些测试不依赖 CUDA，只验证 PyTorch oracle 里的安全 ratio 实现与 layer
覆盖/累加语义。生产 Triton/CUDA 写核通过 ``test_store_kvcache_int8.py`` 与
本 oracle 对拍来覆盖；本文件保证 ``pytest -m "not gpu"`` 也能直接验证
溢出修复和跨层累加不变式。
"""

import pytest
import torch

from operators.kv_cache.pytorch import scatter_int8_reference


def _make_cache(num_blocks=2, block_size=16, heads=1, head_dim=128):
    k_cache = torch.zeros(num_blocks, block_size, heads, head_dim, dtype=torch.int8)
    v_cache = torch.zeros_like(k_cache)
    k_scales = torch.zeros(num_blocks, block_size, heads, dtype=torch.float32)
    v_scales = torch.zeros_like(k_scales)
    return k_cache, v_cache, k_scales, v_scales


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_score_ratio_is_finite_for_dtype_extrema(dtype):
    """key/value 同时取 dtype 最大可表示值时，ratio 仍须有限。"""
    limit = torch.finfo(dtype).max
    key = torch.full((1, 1, 128), limit, dtype=dtype)
    value = key.clone()
    slots = torch.tensor([3], dtype=torch.int32)
    cache = _make_cache(head_dim=128)
    score = torch.zeros(cache[0].shape[:-1], dtype=torch.float32)

    scatter_int8_reference(key, value, slots, *cache, score_sum=score, layer_id=0)

    assert torch.isfinite(score).all()
    assert score.view(-1, 1)[3, 0].item() == pytest.approx(1.0, rel=1e-4)


@pytest.mark.parametrize(
    ("key_val", "value_val"),
    [(1e-38, 1.0), (1e-20, 1e20), (0.0, 1.0)],
    ids=["tiny_key_normal_value", "tiny_key_huge_value", "zero_key"],
)
def test_score_ratio_no_overflow_for_tiny_key(key_val, value_val):
    """极小 key_absmax 不得把真实有限 ratio 算成 inf（溢出回归）。"""
    key = torch.full((1, 1, 128), key_val, dtype=torch.bfloat16)
    value = torch.full((1, 1, 128), value_val, dtype=torch.bfloat16)
    slots = torch.tensor([3], dtype=torch.int32)
    cache = _make_cache(head_dim=128)
    score = torch.zeros(cache[0].shape[:-1], dtype=torch.float32)

    scatter_int8_reference(key, value, slots, *cache, score_sum=score, layer_id=0)

    expected = (
        value.double().norm(dim=-1) / (key.double().norm(dim=-1) + 1e-6)
    ).item()
    assert torch.isfinite(score).all()
    assert score.view(-1, 1)[3, 0].item() == pytest.approx(expected, rel=1e-4)


def test_layer_zero_overwrites_and_layer_one_accumulates():
    """幂等 token-head 分数表：layer 0 覆盖，后续层累加。"""
    slots = torch.tensor([2, 19, 7], dtype=torch.int32)
    layers = [
        (
            torch.randn(3, 1, 64, dtype=torch.bfloat16),
            torch.randn(3, 1, 64, dtype=torch.bfloat16),
        )
        for _ in range(2)
    ]
    cache = _make_cache(block_size=16, heads=1, head_dim=64)
    score = torch.full(cache[0].shape[:-1], -5.0, dtype=torch.float32)

    for layer_id, (key, value) in enumerate(layers):
        scatter_int8_reference(
            key, value, slots, *cache, score_sum=score, layer_id=layer_id
        )

    expected = torch.full_like(score, -5.0)
    contribution = sum(
        value.double().norm(dim=-1) / (key.double().norm(dim=-1) + 1e-6)
        for key, value in layers
    ).float()
    expected.view(-1, 1)[slots.long()] = contribution
    torch.testing.assert_close(score, expected, rtol=1e-4, atol=1e-4)
