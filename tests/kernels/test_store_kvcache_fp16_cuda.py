"""原生 CUDA FP16/BF16 分页 KV scatter 与 PagedEviction 分数测试。"""

import pytest
import torch

from operators.kv_cache.cuda import store_fp16
from operators.kv_cache.triton import store_kvcache

pytestmark = pytest.mark.gpu


def _score_oracle(key, value, slots, blocks, block_size, *, first_layer=True, prior=None):
    """直接以 FP32 范数计算 score，不复用生产 store 或量化 oracle。"""
    score = torch.zeros(blocks, block_size, key.shape[1], device=key.device, dtype=torch.float32)
    if prior is not None:
        score.copy_(prior)
    for token, slot in enumerate(slots.cpu().tolist()):
        if slot < 0:
            continue
        contribution = value[token].float().norm(dim=-1) / (key[token].float().norm(dim=-1) + 1e-6)
        contribution = torch.where(
            torch.isfinite(contribution), contribution, torch.zeros_like(contribution)
        )
        block, offset = divmod(slot, block_size)
        if first_layer:
            score[block, offset] = contribution
        else:
            score[block, offset] += contribution
    return score


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cuda_store_fp16_matches_slot_scatter_and_preserves_padding(dtype):
    """oracle 直接用 Python slot 索引，不复用待测 wrapper 或 kernel。"""
    torch.manual_seed(23)
    tokens, blocks, block_size, heads, dim = 5, 3, 4, 2, 17
    key = torch.randn(tokens, heads, dim, device="cuda", dtype=dtype)
    value = torch.randn_like(key)
    slots = torch.tensor([7, -1, 0, 4, 11], device="cuda", dtype=torch.int32)
    k_cache = torch.full((blocks, block_size, heads, dim), -3.0, device="cuda", dtype=dtype)
    v_cache = torch.full_like(k_cache, -5.0)
    expected_k, expected_v = k_cache.clone(), v_cache.clone()
    for token, slot in enumerate(slots.cpu().tolist()):
        if slot >= 0:
            block, offset = divmod(slot, block_size)
            expected_k[block, offset] = key[token]
            expected_v[block, offset] = value[token]

    store_fp16(key, value, slots, k_cache, v_cache)

    torch.testing.assert_close(k_cache, expected_k, rtol=0, atol=0)
    torch.testing.assert_close(v_cache, expected_v, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cuda_store_fp16_score_matches_independent_oracle(dtype):
    torch.manual_seed(24)
    tokens, blocks, block_size, heads, dim = 4, 3, 4, 2, 64
    slots = torch.tensor([0, -1, 7, 11], device="cuda", dtype=torch.int32)
    k_cache = torch.zeros(blocks, block_size, heads, dim, device="cuda", dtype=dtype)
    v_cache = torch.zeros_like(k_cache)
    score = torch.full((blocks, block_size, heads), -5.0, device="cuda", dtype=torch.float32)
    first_key = torch.randn(tokens, heads, dim, device="cuda", dtype=dtype)
    first_value = torch.randn_like(first_key)
    second_key = torch.randn_like(first_key)
    second_value = torch.randn_like(first_key)

    initial_score = score.clone()
    store_fp16(first_key, first_value, slots, k_cache, v_cache, score, layer_id=0)
    expected = _score_oracle(
        first_key, first_value, slots, blocks, block_size, prior=initial_score
    )
    store_fp16(second_key, second_value, slots, k_cache, v_cache, score, layer_id=1)
    expected = _score_oracle(
        second_key, second_value, slots, blocks, block_size, first_layer=False, prior=expected
    )

    torch.testing.assert_close(score, expected, rtol=2e-4, atol=2e-4)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_triton_store_fp16_score_matches_independent_oracle(dtype):
    torch.manual_seed(25)
    tokens, blocks, block_size, heads, dim = 4, 3, 4, 2, 64
    slots = torch.tensor([0, -1, 7, 11], device="cuda", dtype=torch.int32)
    key = torch.randn(tokens, heads, dim, device="cuda", dtype=dtype)
    value = torch.randn_like(key)
    k_cache = torch.zeros(blocks, block_size, heads, dim, device="cuda", dtype=dtype)
    v_cache = torch.zeros_like(k_cache)
    score = torch.full((blocks, block_size, heads), -5.0, device="cuda", dtype=torch.float32)

    initial_score = score.clone()
    store_kvcache(key, value, k_cache, v_cache, slots, score, layer_id=0)

    expected = _score_oracle(key, value, slots, blocks, block_size, prior=initial_score)
    torch.testing.assert_close(score, expected, rtol=2e-4, atol=2e-4)


def test_cuda_store_fp16_is_cudagraph_capturable():
    key = torch.randn(2, 2, 32, device="cuda", dtype=torch.bfloat16)
    value = torch.randn_like(key)
    slots = torch.tensor([0, 3], device="cuda", dtype=torch.int32)
    k_cache = torch.zeros(1, 4, 2, 32, device="cuda", dtype=torch.bfloat16)
    v_cache = torch.zeros_like(k_cache)
    score = torch.zeros(1, 4, 2, device="cuda", dtype=torch.float32)
    store_fp16(key, value, slots, k_cache, v_cache, score, layer_id=0)  # extension build is outside capture
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        store_fp16(key, value, slots, k_cache, v_cache, score, layer_id=0)
    graph.replay()
    torch.testing.assert_close(k_cache[0, 0], key[0], rtol=0, atol=0)
    torch.testing.assert_close(v_cache[0, 3], value[1], rtol=0, atol=0)
    assert torch.isfinite(score).all()
