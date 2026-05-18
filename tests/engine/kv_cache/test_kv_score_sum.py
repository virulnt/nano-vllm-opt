"""块级驱逐分数（score_sum 旁挂统计）测试。

对拍口径：融合写入核在量化前按 (token, kv_head) 累加 ‖V‖₂/(‖K‖₂+ε)，
oracle 用 float64 独立计算同一公式；块分数为跨层跨头跨 token 总和。
"""

import pytest
import torch

from myvllm.engine.model_runner import first_write_blocks
from operators.kv_cache.pytorch import scatter_int8_reference
from operators.kv_cache.triton import quantize_and_scatter_int8
from operators.kv_cache.triton.store_int8 import SCORE_EPS

NUM_BLOCKS = 4
BLOCK_SIZE = 256


def _make_cache(dtype, heads=2, head_dim=64):
    """dtype 只决定 K/V 输入精度；缩放页固定 FP32（scale-only 对称契约）。"""
    k_cache = torch.zeros(
        (NUM_BLOCKS, BLOCK_SIZE, heads, head_dim), dtype=torch.int8, device="cuda"
    )
    v_cache = torch.zeros_like(k_cache)
    k_scales = torch.zeros(
        (NUM_BLOCKS, BLOCK_SIZE, heads), dtype=torch.float32, device="cuda"
    )
    v_scales = torch.zeros_like(k_scales)
    return k_cache, v_cache, k_scales, v_scales


def _oracle_score(key, value, slots):
    """float64 独立 oracle：逐 (token, head) 范数比按物理块求和。"""
    score = torch.zeros(NUM_BLOCKS, dtype=torch.float64, device=key.device)
    key_norm = key.double().norm(dim=-1)
    value_norm = value.double().norm(dim=-1)
    ratio = value_norm / (key_norm + SCORE_EPS)
    for token, slot in enumerate(slots.tolist()):
        if slot == -1:
            continue
        score[slot // BLOCK_SIZE] += ratio[token].sum()
    return score.float()


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("head_dim", [64, 80, 128])
def test_fused_score_matches_float64_oracle(dtype, head_dim):
    torch.manual_seed(head_dim)
    num_tokens = 300
    key = torch.randn(num_tokens, 2, head_dim, dtype=dtype, device="cuda")
    value = torch.randn_like(key)
    slots = torch.randperm(NUM_BLOCKS * BLOCK_SIZE, device="cuda")[:num_tokens].to(
        torch.int32
    )
    slots[7] = -1  # padding 槽位不得计分
    cache = _make_cache(dtype, head_dim=head_dim)
    score_sum = torch.zeros(NUM_BLOCKS, dtype=torch.float32, device="cuda")

    quantize_and_scatter_int8(key, value, slots, *cache, score_sum=score_sum)

    torch.testing.assert_close(
        score_sum, _oracle_score(key, value, slots), rtol=1e-4, atol=1e-4
    )


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fused_score_accumulates_across_layers(dtype):
    """多层写入向同一 score_sum 累加：L 次调用 = 单层的 L 倍。"""
    torch.manual_seed(0)
    num_layers = 3
    key = torch.randn(128, 2, 64, dtype=dtype, device="cuda")
    value = torch.randn_like(key)
    slots = torch.arange(512, 640, dtype=torch.int32, device="cuda")
    score_sum = torch.zeros(NUM_BLOCKS, dtype=torch.float32, device="cuda")

    for _ in range(num_layers):
        cache = _make_cache(dtype)
        quantize_and_scatter_int8(key, value, slots, *cache, score_sum=score_sum)

    torch.testing.assert_close(
        score_sum,
        _oracle_score(key, value, slots) * num_layers,
        rtol=1e-4,
        atol=1e-4,
    )


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_reference_scatter_score_matches_fused(dtype):
    torch.manual_seed(1)
    key = torch.randn(96, 2, 64, dtype=dtype, device="cuda")
    value = torch.randn_like(key)
    slots = torch.randperm(NUM_BLOCKS * BLOCK_SIZE, device="cuda")[:96].to(torch.int32)
    slots[3] = -1
    fused_score = torch.zeros(NUM_BLOCKS, dtype=torch.float32, device="cuda")
    reference_score = torch.zeros_like(fused_score)

    quantize_and_scatter_int8(
        key, value, slots, *_make_cache(dtype), score_sum=fused_score
    )
    scatter_int8_reference(
        key, value, slots, *_make_cache(dtype), score_sum=reference_score
    )

    torch.testing.assert_close(fused_score, reference_score, rtol=1e-4, atol=1e-4)


@pytest.mark.gpu
def test_score_sum_validation():
    key = torch.randn(1, 2, 64, dtype=torch.float16, device="cuda")
    value = torch.randn_like(key)
    slots = torch.zeros(1, dtype=torch.int32, device="cuda")
    cache = _make_cache(torch.float16)

    with pytest.raises(TypeError, match="float32"):
        quantize_and_scatter_int8(
            key,
            value,
            slots,
            *cache,
            score_sum=torch.zeros(NUM_BLOCKS, dtype=torch.float16, device="cuda"),
        )
    with pytest.raises(ValueError, match="物理块数"):
        quantize_and_scatter_int8(
            key,
            value,
            slots,
            *cache,
            score_sum=torch.zeros(NUM_BLOCKS + 1, dtype=torch.float32, device="cuda"),
        )


@pytest.mark.gpu
def test_fused_score_is_cuda_graph_capturable():
    dtype = torch.bfloat16
    key = torch.randn(4, 2, 64, dtype=dtype, device="cuda")
    value = torch.randn_like(key)
    slots = torch.tensor([0, 1, 256, 257], dtype=torch.int32, device="cuda")
    cache = _make_cache(dtype)
    score_sum = torch.zeros(NUM_BLOCKS, dtype=torch.float32, device="cuda")
    quantize_and_scatter_int8(key, value, slots, *cache, score_sum=score_sum)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        quantize_and_scatter_int8(key, value, slots, *cache, score_sum=score_sum)

    score_sum.zero_()
    graph.replay()
    graph.replay()
    torch.testing.assert_close(
        score_sum, _oracle_score(key, value, slots) * 2, rtol=1e-4, atol=1e-4
    )


def test_first_write_blocks_covers_allocation_semantics():
    table = [10, 11, 12, 13]
    bs = 256
    # 全新 prefill：全部块首写
    assert first_write_blocks(table, 0, 1000, bs) == [10, 11, 12, 13]
    # chunked 续写：起点在块中途，本块不清零，后续块首写
    assert first_write_blocks(table, 300, 700, bs) == [12]
    # 前缀命中：写入从整块边界续起
    assert first_write_blocks(table, 512, 800, bs) == [12, 13]
    # decode 旧块中途追加：无首写
    assert first_write_blocks(table, 700, 701, bs) == []
    # decode 跨入新块：仅新块首写
    assert first_write_blocks(table, 768, 769, bs) == [13]
