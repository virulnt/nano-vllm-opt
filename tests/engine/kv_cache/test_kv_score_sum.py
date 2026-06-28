"""幂等 token-head 驱逐分数旁挂测试。

生产布局为 ``[num_blocks, block_size, kv_heads]``：layer 0 覆盖最近写入，
后续层只累加本轮贡献。oracle 用 float64 独立计算量化前范数比，不复用生产索引 helper。
"""

import pytest
import torch

from operators.kv_cache.pytorch import scatter_int8_reference
from operators.kv_cache.triton import quantize_and_scatter_int8
from operators.kv_cache.triton.store_int8 import SCORE_EPS

NUM_BLOCKS = 4
BLOCK_SIZE = 16
HEADS = 2


def _make_cache(head_dim=64):
    k_cache = torch.zeros(
        (NUM_BLOCKS, BLOCK_SIZE, HEADS, head_dim), dtype=torch.int8, device="cuda"
    )
    v_cache = torch.zeros_like(k_cache)
    k_scales = torch.zeros(
        (NUM_BLOCKS, BLOCK_SIZE, HEADS), dtype=torch.float32, device="cuda"
    )
    v_scales = torch.zeros_like(k_scales)
    return k_cache, v_cache, k_scales, v_scales


def _score_table():
    return torch.zeros(
        NUM_BLOCKS, BLOCK_SIZE, HEADS, dtype=torch.float32, device="cuda"
    )


def _oracle_layer(key, value, slots):
    score = torch.zeros(
        NUM_BLOCKS, BLOCK_SIZE, HEADS, dtype=torch.float64, device=key.device
    )
    key_norm = key.double().norm(dim=-1)
    value_norm = value.double().norm(dim=-1)
    ratio = value_norm / (key_norm + SCORE_EPS)
    flat = score.view(-1, HEADS)
    for token, slot in enumerate(slots.tolist()):
        if slot != -1:
            flat[slot] = ratio[token]
    return score.float()


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("head_dim", [64, 80, 128])
def test_fused_token_head_score_matches_float64_oracle(dtype, head_dim):
    torch.manual_seed(head_dim)
    num_tokens = 40
    key = torch.randn(num_tokens, HEADS, head_dim, dtype=dtype, device="cuda")
    value = torch.randn_like(key)
    slots = torch.randperm(NUM_BLOCKS * BLOCK_SIZE, device="cuda")[:num_tokens].to(
        torch.int32
    )
    slots[7] = -1
    score_sum = _score_table()

    quantize_and_scatter_int8(
        key, value, slots, *_make_cache(head_dim), score_sum=score_sum, layer_id=0
    )

    torch.testing.assert_close(
        score_sum, _oracle_layer(key, value, slots), rtol=1e-4, atol=1e-4
    )


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fused_score_overwrites_then_accumulates_layers(dtype):
    torch.manual_seed(0)
    key = torch.randn(32, HEADS, 64, dtype=dtype, device="cuda")
    value = torch.randn_like(key)
    slots = torch.arange(16, 48, dtype=torch.int32, device="cuda")
    score_sum = torch.full_like(_score_table(), 999.0)

    for layer_id in range(3):
        quantize_and_scatter_int8(
            key,
            value,
            slots,
            *_make_cache(),
            score_sum=score_sum,
            layer_id=layer_id,
        )

    expected = torch.full_like(score_sum, 999.0)
    written = _oracle_layer(key, value, slots)
    valid = written != 0
    expected[valid] = written[valid] * 3
    torch.testing.assert_close(score_sum, expected, rtol=1e-4, atol=1e-4)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_reference_scatter_score_matches_fused(dtype):
    torch.manual_seed(1)
    key = torch.randn(40, HEADS, 64, dtype=dtype, device="cuda")
    value = torch.randn_like(key)
    slots = torch.randperm(NUM_BLOCKS * BLOCK_SIZE, device="cuda")[:40].to(torch.int32)
    slots[3] = -1
    fused_score = _score_table()
    reference_score = _score_table()

    quantize_and_scatter_int8(
        key, value, slots, *_make_cache(), score_sum=fused_score, layer_id=0
    )
    scatter_int8_reference(
        key, value, slots, *_make_cache(), score_sum=reference_score, layer_id=0
    )

    torch.testing.assert_close(fused_score, reference_score, rtol=1e-4, atol=1e-4)


@pytest.mark.gpu
def test_rewrite_is_idempotent_for_payload_scale_and_score():
    torch.manual_seed(4)
    slots = torch.tensor([5, 6, 7, 8], dtype=torch.int32, device="cuda")
    draft_key = torch.randn(4, HEADS, 64, dtype=torch.float16, device="cuda")
    draft_value = torch.randn_like(draft_key)
    real_key = torch.randn_like(draft_key)
    real_value = torch.randn_like(draft_key)
    rewritten_cache = _make_cache()
    direct_cache = _make_cache()
    rewritten_score = torch.full_like(_score_table(), -9.0)
    direct_score = rewritten_score.clone()

    quantize_and_scatter_int8(
        draft_key,
        draft_value,
        slots,
        *rewritten_cache,
        score_sum=rewritten_score,
        layer_id=0,
    )
    quantize_and_scatter_int8(
        real_key,
        real_value,
        slots,
        *rewritten_cache,
        score_sum=rewritten_score,
        layer_id=0,
    )
    quantize_and_scatter_int8(
        real_key,
        real_value,
        slots,
        *direct_cache,
        score_sum=direct_score,
        layer_id=0,
    )

    for rewritten, direct in zip(rewritten_cache, direct_cache):
        assert torch.equal(rewritten, direct)
    assert torch.equal(rewritten_score, direct_score)


@pytest.mark.gpu
def test_score_sum_validation():
    key = torch.randn(1, HEADS, 64, dtype=torch.float16, device="cuda")
    value = torch.randn_like(key)
    slots = torch.zeros(1, dtype=torch.int32, device="cuda")
    cache = _make_cache()

    with pytest.raises(TypeError, match="float32"):
        quantize_and_scatter_int8(
            key,
            value,
            slots,
            *cache,
            score_sum=torch.zeros(
                NUM_BLOCKS, BLOCK_SIZE, HEADS, dtype=torch.float16, device="cuda"
            ),
        )
    with pytest.raises(ValueError, match="num_blocks"):
        quantize_and_scatter_int8(
            key,
            value,
            slots,
            *cache,
            score_sum=torch.zeros(
                NUM_BLOCKS, BLOCK_SIZE, HEADS + 1, dtype=torch.float32, device="cuda"
            ),
        )
    with pytest.raises(ValueError, match="layer_id"):
        quantize_and_scatter_int8(
            key, value, slots, *cache, score_sum=_score_table(), layer_id=-1
        )


@pytest.mark.gpu
def test_fused_score_is_cuda_graph_capturable_and_idempotent():
    key = torch.randn(4, HEADS, 64, dtype=torch.bfloat16, device="cuda")
    value = torch.randn_like(key)
    slots = torch.tensor([0, 1, 16, 17], dtype=torch.int32, device="cuda")
    cache = _make_cache()
    score_sum = _score_table()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        quantize_and_scatter_int8(
            key, value, slots, *cache, score_sum=score_sum, layer_id=0
        )
        quantize_and_scatter_int8(
            key, value, slots, *cache, score_sum=score_sum, layer_id=1
        )

    score_sum.fill_(123.0)
    graph.replay()
    graph.replay()
    expected_layer = _oracle_layer(key, value, slots)
    valid = expected_layer != 0
    expected = torch.full_like(score_sum, 123.0)
    expected[valid] = expected_layer[valid] * 2
    torch.testing.assert_close(score_sum, expected, rtol=1e-4, atol=1e-4)
