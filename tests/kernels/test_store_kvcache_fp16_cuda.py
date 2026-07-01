"""原生 CUDA FP16/BF16 分页 KV scatter 的独立正确性测试。"""

import pytest
import torch

from operators.kv_cache.cuda import store_fp16

pytestmark = pytest.mark.gpu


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


def test_cuda_store_fp16_is_cudagraph_capturable():
    key = torch.randn(2, 2, 32, device="cuda", dtype=torch.bfloat16)
    value = torch.randn_like(key)
    slots = torch.tensor([0, 3], device="cuda", dtype=torch.int32)
    k_cache = torch.zeros(1, 4, 2, 32, device="cuda", dtype=torch.bfloat16)
    v_cache = torch.zeros_like(k_cache)
    store_fp16(key, value, slots, k_cache, v_cache)  # extension build is outside capture
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        store_fp16(key, value, slots, k_cache, v_cache)
    graph.replay()
    torch.testing.assert_close(k_cache[0, 0], key[0], rtol=0, atol=0)
    torch.testing.assert_close(v_cache[0, 3], value[1], rtol=0, atol=0)
