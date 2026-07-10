"""非连续 scale / metadata 必须在入口被拒绝，而不是按元素序读到别的元素。

这些 kernel 只接收张量指针、不接收 scale 或 metadata 的 stride，非连续视图不会越界、
不会报错，只会静默算错。逻辑值相同、底层 storage 带 stride 的视图是唯一能暴露它的输入。
"""

import pytest
import torch

from operators.fused_quant.triton import rmsnorm_quantized, rmsnorm_quantized_fp8
from operators.gemm.triton import int8_gemm
from operators.kv_cache.triton import quantize_and_scatter_int8, store_kvcache
from operators.mini_flash_attention.triton import paged_decode_quantized
from operators.quant_fp8.triton import fp8_gemm_triton_epilogue

pytestmark = pytest.mark.gpu


def _strided_like(values: list[float], dtype: torch.dtype) -> torch.Tensor:
    """返回逻辑值等于 ``values`` 但 stride=2 的视图，底层填入迥异的干扰值。"""
    interleaved: list[float] = []
    for value in values:
        interleaved += [value, value * 100.0 + 1.0]
    return torch.tensor(interleaved, device="cuda", dtype=dtype)[::2]


def test_int8_gemm_rejects_strided_scales() -> None:
    a = torch.ones(2, 64, device="cuda", dtype=torch.int8)
    b = torch.ones(2, 64, device="cuda", dtype=torch.int8)
    a_scale = _strided_like([1.0, 1.0], torch.float32)
    b_scale = torch.ones(2, device="cuda", dtype=torch.float32)
    assert not a_scale.is_contiguous()

    with pytest.raises(AssertionError, match="连续"):
        int8_gemm(a, b, a_scale, b_scale)
    with pytest.raises(AssertionError, match="连续"):
        int8_gemm(a, b, b_scale, a_scale)
    # 同逻辑值的连续版本必须仍然可用，且结果与 stride 无关。
    out = int8_gemm(a, b, a_scale.contiguous(), b_scale)
    assert out.shape == (2, 2)
    torch.testing.assert_close(out.float(), torch.full((2, 2), 64.0, device="cuda"))


def test_fp8_gemm_rejects_strided_scales() -> None:
    a = torch.ones(2, 64, device="cuda").to(torch.float8_e4m3fn)
    b = torch.ones(2, 64, device="cuda").to(torch.float8_e4m3fn)
    a_scale = _strided_like([1.0, 1.0], torch.float32)
    b_scale = torch.ones(2, device="cuda", dtype=torch.float32)

    with pytest.raises(ValueError, match="连续"):
        fp8_gemm_triton_epilogue(a, b, a_scale, b_scale)
    with pytest.raises(ValueError, match="连续"):
        fp8_gemm_triton_epilogue(a, b, b_scale, a_scale)


@pytest.mark.parametrize("fn", [rmsnorm_quantized, rmsnorm_quantized_fp8])
def test_rmsnorm_quant_rejects_strided_weight(fn) -> None:
    k = 8
    x = torch.randn(4, k, device="cuda", dtype=torch.bfloat16)
    weight = _strided_like([1.0] * k, torch.bfloat16)
    assert not weight.is_contiguous()

    with pytest.raises(ValueError, match="连续"):
        fn(x, weight, 1e-6)
    # 连续版本仍可用：逐 token scale 必须为正、payload 不含未初始化值。
    _, scale = fn(x, weight.contiguous(), 1e-6)
    assert torch.all(scale > 0), scale


def test_store_kvcache_rejects_strided_slot_mapping() -> None:
    tokens, heads, dim, blocks, block_size = 2, 2, 8, 2, 16
    key = torch.randn(tokens, heads, dim, device="cuda", dtype=torch.bfloat16)
    value = torch.randn_like(key)
    k_cache = torch.zeros(blocks, block_size, heads, dim, device="cuda", dtype=torch.bfloat16)
    v_cache = torch.zeros_like(k_cache)
    # 逻辑 slot 为 [0, 1]，底层是 [0, -1, 1, -1]：漏掉校验时第二个 token 会被当成 padding。
    slots = torch.tensor([0, -1, 1, -1], device="cuda", dtype=torch.int32)[::2]
    assert slots.tolist() == [0, 1] and not slots.is_contiguous()

    with pytest.raises(AssertionError, match="连续"):
        store_kvcache(key, value, k_cache, v_cache, slots)

    int8_cache = torch.zeros(blocks, block_size, heads, dim, device="cuda", dtype=torch.int8)
    scales = torch.zeros(blocks, block_size, heads, device="cuda", dtype=torch.float32)
    with pytest.raises(ValueError, match="连续"):
        quantize_and_scatter_int8(
            key, value, slots, int8_cache, int8_cache.clone(), scales, scales.clone()
        )


def test_paged_decode_quantized_rejects_strided_context_lens() -> None:
    batch, q_heads, kv_heads, dim, blocks, block_size = 2, 2, 1, 16, 4, 16
    q = torch.randn(batch, q_heads, dim, device="cuda", dtype=torch.bfloat16)
    k_cache = torch.zeros(blocks, block_size, kv_heads, dim, device="cuda", dtype=torch.int8)
    v_cache = torch.zeros_like(k_cache)
    scales = torch.ones(blocks, block_size, kv_heads, device="cuda", dtype=torch.float32)
    block_tables = torch.zeros(batch, 1, device="cuda", dtype=torch.int32)
    # 逻辑 context_len 为 [1, 1]，底层第二个元素是 16：漏掉校验时第二条序列会多扫 15 个 token。
    context_lens = torch.tensor([1, 16, 1, 16], device="cuda", dtype=torch.int32)[::2]
    assert context_lens.tolist() == [1, 1] and not context_lens.is_contiguous()

    with pytest.raises(ValueError, match="连续"):
        paged_decode_quantized(
            q, k_cache, v_cache, scales, scales.clone(), block_tables, context_lens
        )
