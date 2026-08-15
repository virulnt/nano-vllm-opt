"""fused INT8 paged decode 与 PyTorch oracle 的数值测试。"""

import pytest
import torch

from operators.kv_cache.pytorch import (
    paged_attention_int8_reference,
    quantize_symmetric_int8,
)
from operators.mini_flash_attention.pytorch import decode_attention_ref
from operators.mini_flash_attention.triton.paged_decode_quantized import (
    auto_quantized_decode_num_splits,
    paged_decode_quantized,
)

# 本文件每个用例都要真实 CUDA（Triton kernel / CUDA graph / 设备张量），
# 由根 conftest 的 gpu marker 钩子统一在无卡环境跳过。
pytestmark = pytest.mark.gpu


def _make_case(lengths, num_q_heads, num_kv_heads, head_dim, dtype, block_size=256):
    max_blocks = max((length + block_size - 1) // block_size for length in lengths)
    total_blocks = len(lengths) * max_blocks + 5
    torch.manual_seed(sum(lengths) + head_dim)
    fp_k = torch.randn(
        total_blocks,
        block_size,
        num_kv_heads,
        head_dim,
        dtype=dtype,
        device="cuda",
    )
    fp_v = torch.randn_like(fp_k)
    k_cache, k_scales = quantize_symmetric_int8(fp_k)
    v_cache, v_scales = quantize_symmetric_int8(fp_v)
    permutation = torch.randperm(total_blocks, device="cuda", dtype=torch.int32)
    block_tables = permutation[: len(lengths) * max_blocks].reshape(len(lengths), max_blocks).contiguous()
    q = torch.randn(
        len(lengths),
        num_q_heads,
        head_dim,
        dtype=dtype,
        device="cuda",
    )
    context_lens = torch.tensor(lengths, dtype=torch.int32, device="cuda")
    return q, k_cache, v_cache, k_scales, v_scales, block_tables, context_lens


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    ("lengths", "num_q_heads", "num_kv_heads", "head_dim"),
    [
        ([1, 255, 256, 257], 8, 2, 64),
        ([513, 64], 16, 4, 128),
        ([257], 8, 8, 128),
    ],
)
def test_paged_decode_quantized_matches_reference(dtype, lengths, num_q_heads, num_kv_heads, head_dim):
    case = _make_case(lengths, num_q_heads, num_kv_heads, head_dim, dtype)
    q, kc, vc, ks, vs, block_tables, context_lens = case
    expected = paged_attention_int8_reference(q, kc, vc, ks, vs, block_tables, context_lens)

    actual = paged_decode_quantized(q, kc, vc, ks, vs, block_tables, context_lens)

    error = (actual.float() - expected.float()).abs()
    tolerance = 8e-3 if dtype == torch.float16 else 4e-2
    assert error.max().item() < tolerance
    assert torch.isfinite(actual).all()


@pytest.mark.parametrize("num_splits", [1, 2, 4])
def test_paged_decode_quantized_splitk_matches_reference_and_block16(num_splits):
    case = _make_case([1, 2049, 4097], 8, 2, 64, torch.float16, block_size=16)
    q, kc, vc, ks, vs, block_tables, context_lens = case
    expected = paged_attention_int8_reference(q, kc, vc, ks, vs, block_tables, context_lens)

    actual = paged_decode_quantized(
        q,
        kc,
        vc,
        ks,
        vs,
        block_tables,
        context_lens,
        max_context_len=4097,
        num_splits=num_splits,
    )

    error = (actual.float() - expected.float()).abs().max().item()
    assert error < 8e-3
    assert torch.isfinite(actual).all()


@pytest.mark.parametrize("num_splits", [1, 4])
def test_paged_decode_quantized_is_cuda_graph_capturable(num_splits):
    case = _make_case([257, 513], 8, 2, 64, torch.bfloat16)
    q, kc, vc, ks, vs, block_tables, context_lens = case
    kwargs = {"max_context_len": 513, "num_splits": num_splits}
    paged_decode_quantized(q, kc, vc, ks, vs, block_tables, context_lens, **kwargs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = paged_decode_quantized(q, kc, vc, ks, vs, block_tables, context_lens, **kwargs)

    for seed in range(3):
        torch.manual_seed(seed)
        q.copy_(torch.randn_like(q))
        graph.replay()
        expected = paged_attention_int8_reference(q, kc, vc, ks, vs, block_tables, context_lens)
        error = (output.float() - expected.float()).abs().max().item()
        assert error < 4e-2


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("num_splits", [1, 2])
def test_paged_decode_fp8_reuses_quantized_read_path(dtype, num_splits):
    """FP8 payload 由指针 dtype 进入既有 QUANT_KV 分支，不新增读侧模式分支。"""
    lengths, num_q_heads, num_kv_heads, head_dim, block_size = [17, 33], 8, 2, 64, 16
    max_blocks = max((length + block_size - 1) // block_size for length in lengths)
    total_blocks = len(lengths) * max_blocks + 3
    torch.manual_seed(91)
    fp_k = torch.randn(total_blocks, block_size, num_kv_heads, head_dim, dtype=dtype, device="cuda")
    fp_v = torch.randn_like(fp_k)
    from operators.kv_cache.pytorch import quantize_symmetric_fp8

    k_cache, k_scales = quantize_symmetric_fp8(fp_k)
    v_cache, v_scales = quantize_symmetric_fp8(fp_v)
    block_tables = (
        torch.randperm(total_blocks, device="cuda", dtype=torch.int32)[: len(lengths) * max_blocks]
        .reshape(len(lengths), max_blocks)
        .contiguous()
    )
    q = torch.randn(len(lengths), num_q_heads, head_dim, dtype=dtype, device="cuda")
    context_lens = torch.tensor(lengths, dtype=torch.int32, device="cuda")

    expected_rows = []
    for sequence, length in enumerate(lengths):
        blocks = block_tables[sequence, : (length + block_size - 1) // block_size].long()
        key = (
            k_cache[blocks].reshape(-1, num_kv_heads, head_dim)[:length].float()
            * k_scales[blocks].reshape(-1, num_kv_heads)[:length, :, None]
        ).to(dtype)
        value = (
            v_cache[blocks].reshape(-1, num_kv_heads, head_dim)[:length].float()
            * v_scales[blocks].reshape(-1, num_kv_heads)[:length, :, None]
        ).to(dtype)
        expected_rows.append(
            decode_attention_ref(
                q[sequence : sequence + 1].unsqueeze(1),
                key.unsqueeze(0),
                value.unsqueeze(0),
            ).squeeze(1)
        )
    expected = torch.cat(expected_rows)

    actual = paged_decode_quantized(
        q,
        k_cache,
        v_cache,
        k_scales,
        v_scales,
        block_tables,
        context_lens,
        max_context_len=max(lengths),
        num_splits=num_splits,
    )

    tolerance = 1e-2 if dtype == torch.float16 else 5e-2
    assert (actual.float() - expected.float()).abs().max().item() < tolerance
    assert torch.isfinite(actual).all()


def test_auto_quantized_decode_num_splits_is_bounded_and_context_aware():
    assert auto_quantized_decode_num_splits(1024, 32, 1, sm_count=56) == 1
    assert auto_quantized_decode_num_splits(8192, 32, 1, sm_count=56) == 2
    assert auto_quantized_decode_num_splits(8192, 32, 2, sm_count=56) == 1
    assert auto_quantized_decode_num_splits(1 << 20, 1, 1, sm_count=10_000) == 8


def test_paged_decode_quantized_rejects_mismatched_scale_layout():
    case = _make_case([1], 8, 2, 64, torch.float16)
    q, kc, vc, ks, vs, block_tables, context_lens = case

    with pytest.raises(ValueError, match="缩放页"):
        paged_decode_quantized(
            q,
            kc,
            vc,
            ks[..., :1],
            vs,
            block_tables,
            context_lens,
        )
    # 缩放页必须是 FP32：模型 dtype 的缩放页是旧契约的形状，不能被当成新契约收下
    with pytest.raises(TypeError, match="缩放页"):
        paged_decode_quantized(q, kc, vc, ks.half(), vs, block_tables, context_lens)


def test_paged_decode_quantized_rejects_invalid_split_contract():
    case = _make_case([1], 8, 2, 64, torch.float16)
    q, kc, vc, kq, vq, block_tables, context_lens = case

    with pytest.raises(ValueError, match="max_context_len"):
        paged_decode_quantized(q, kc, vc, kq, vq, block_tables, context_lens, num_splits=2)
    with pytest.raises(ValueError, match="num_splits"):
        paged_decode_quantized(
            q,
            kc,
            vc,
            kq,
            vq,
            block_tables,
            context_lens,
            max_context_len=1,
            num_splits=0,
        )


def test_paged_decode_quantized_rejects_unsigned_payload():
    """旧非对称契约的 uint8 payload 必须被拒绝，而不是按 int8 重新解释位模式。"""
    case = _make_case([1], 8, 2, 64, torch.float16)
    q, kc, vc, kq, vq, block_tables, context_lens = case

    with pytest.raises(TypeError, match="payload"):
        paged_decode_quantized(
            q,
            kc.view(torch.uint8),
            vc,
            kq,
            vq,
            block_tables,
            context_lens,
        )
