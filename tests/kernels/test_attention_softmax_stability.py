"""Attention softmax 的数值稳定性回归：整行负 logit 与跨 split LSE 归并。

两条都是「输出恒为 0」型缺陷，随机输入的对拍测不出来，必须用能解析出期望值的
常量输入：V 恒为 c 时 attention 输出必然是 c，与 Q/K 的取值无关。
"""

import pytest
import torch

from operators.mini_flash_attention.cuda import (
    flash_attn_func_cuda,
    flash_attn_with_kvcache_cuda,
    paged_prefill_quantized_cuda,
)

pytestmark = pytest.mark.gpu

# Qwen3-4B 的 attention 几何，以及一组最小 shape。
_GEOMETRIES = [(1, 1, 64), (32, 8, 128)]
_DTYPES = [torch.float16, torch.bfloat16]


def _tol(dtype: torch.dtype) -> dict[str, float]:
    return {"rtol": 1e-3, "atol": 1e-3} if dtype == torch.float16 else {"rtol": 8e-3, "atol": 8e-3}


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("num_q_heads,num_kv_heads,head_dim", _GEOMETRIES)
@pytest.mark.parametrize("k_value", [-3.0, -30.0])
def test_prefill_all_negative_logits_keeps_constant_value(
    dtype: torch.dtype, num_q_heads: int, num_kv_heads: int, head_dim: int, k_value: float
) -> None:
    """整行 logit 都很负时 CUDA prefill 仍须还原常量 V。

    row_max 的归约初值若取 numeric_limits<float>::min()（最小正正规数）而不是 -inf，
    减最大值稳定化失效：exp 结果在转成 FP16/BF16 参与 PV 前就下溢成 0，输出恒为 0。
    k_value=-3 让 FP16 下溢，-30 让 BF16 也下溢。
    """
    q = torch.full((1, 8, num_q_heads, head_dim), 1.0, device="cuda", dtype=dtype)
    k = torch.full((1, 8, num_kv_heads, head_dim), k_value, device="cuda", dtype=dtype)
    v = torch.full((1, 8, num_kv_heads, head_dim), 1.0, device="cuda", dtype=dtype)

    out = flash_attn_func_cuda(q, k, v, causal=False).float()

    torch.testing.assert_close(out, torch.ones_like(out), **_tol(dtype))


def _dense_attention_fp32(q, k, v, causal: bool) -> torch.Tensor:
    """独立 FP32 oracle：直接按公式算，不复用被测 kernel 或其 helper。"""
    q32, k32, v32 = q.float(), k.float(), v.float()
    batch, seqlen_q, num_q_heads, head_dim = q32.shape
    seqlen_k, num_kv_heads = k32.shape[1], k32.shape[2]
    group = num_q_heads // num_kv_heads
    k32 = k32.repeat_interleave(group, dim=2)
    v32 = v32.repeat_interleave(group, dim=2)
    scores = torch.einsum("bqhd,bkhd->bhqk", q32, k32) * head_dim**-0.5
    if causal:
        offset = seqlen_k - seqlen_q
        rows = torch.arange(seqlen_q, device=q.device)[:, None] + offset
        cols = torch.arange(seqlen_k, device=q.device)[None, :]
        scores = scores.masked_fill(cols > rows, float("-inf"))
    return torch.einsum("bhqk,bkhd->bqhd", scores.softmax(dim=-1), v32)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("causal", [False, True])
def test_prefill_large_negative_logits_matches_fp32_oracle(dtype: torch.dtype, causal: bool) -> None:
    """全部 logit 都远小于 0、但彼此可分辨时，输出必须跟住 FP32 oracle。

    这是上一条常量用例的一般化：所有 K 行取不同的负常量，softmax 有真实的非均匀
    权重，减最大值失效时整行 exp 一起下溢，输出会塌成 0 而不是加权平均。
    """
    torch.manual_seed(0)
    num_q_heads, num_kv_heads, head_dim, seqlen = 32, 8, 128, 48
    q = torch.ones(1, seqlen, num_q_heads, head_dim, device="cuda", dtype=dtype)
    # 每个 KV 位置一个可精确表示的负常量：score = -head_dim * c / sqrt(head_dim)，
    # 量级 -226 ~ -283，exp 在 FP16/BF16 下都必然下溢。
    levels = -(20.0 + 0.5 * torch.arange(seqlen, device="cuda", dtype=torch.float32))
    k = levels.view(1, seqlen, 1, 1).expand(1, seqlen, num_kv_heads, head_dim).to(dtype).contiguous()
    v = torch.randn(1, seqlen, num_kv_heads, head_dim, device="cuda", dtype=dtype)

    out = flash_attn_func_cuda(q, k, v, causal=causal).float()
    expected = _dense_attention_fp32(q, k, v, causal)

    torch.testing.assert_close(out, expected, **_tol(dtype))


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("context_len", [128, 1024])
def test_decode_split_merge_matches_single_split(dtype: torch.dtype, context_len: int) -> None:
    """split-K 归并必须先减 max_lse 再指数化，否则大 LSE 让权重整体归零。

    直接算 log(sum(exp(lse))) 时，任一 split 的 LSE 超过约 88 就让 expf 溢出成 inf，
    global_lse=inf，全部 split 权重 exp(lse-inf)=0，输出恒为 0；num_splits=1 不走
    归并，所以同一输入只在 split 路径上出错。
    """
    page, num_q_heads, num_kv_heads, head_dim = 16, 32, 8, 128
    num_blocks = context_len // page
    q = torch.full((1, 1, num_q_heads, head_dim), 3.0, device="cuda", dtype=dtype)
    k_cache = torch.full((num_blocks, page, num_kv_heads, head_dim), 3.0, device="cuda", dtype=dtype)
    v_cache = torch.full((num_blocks, page, num_kv_heads, head_dim), 1.0, device="cuda", dtype=dtype)
    block_table = torch.arange(num_blocks, device="cuda", dtype=torch.int32).view(1, num_blocks)
    seqlens_k = torch.tensor([context_len], device="cuda", dtype=torch.int32)

    single = flash_attn_with_kvcache_cuda(
        q, k_cache, v_cache, seqlens_k=seqlens_k, block_table=block_table, num_splits=1
    ).float()
    torch.testing.assert_close(single, torch.ones_like(single), **_tol(dtype))

    for num_splits in (2, 4, 0):  # 0 = 按占用率自动选择
        merged = flash_attn_with_kvcache_cuda(
            q, k_cache, v_cache, seqlens_k=seqlens_k, block_table=block_table, num_splits=num_splits
        ).float()
        torch.testing.assert_close(
            merged, single, **_tol(dtype), msg=f"num_splits={num_splits} 与非 split 路径不一致"
        )


@pytest.mark.parametrize("payload_dtype", [torch.int8, torch.float8_e4m3fn])
@pytest.mark.parametrize("dtype", _DTYPES)
def test_quantized_paged_prefill_all_negative_logits(dtype: torch.dtype, payload_dtype) -> None:
    """量化 paged prefill 复用同一套 Score/Softmax 模板，须一并覆盖。

    K/V 页填成常量并配 scale=1，反量化后 K 是负常量、V 是正常量，输出必须等于 V。
    """
    page, num_q_heads, num_kv_heads, head_dim, seqlen = 16, 32, 8, 128, 32
    num_blocks = seqlen // page
    k_level, v_level = -100, 1  # payload 直接是量化值，scale=1

    q = torch.full((seqlen, num_q_heads, head_dim), 1.0, device="cuda", dtype=dtype)
    k_cache = torch.full(
        (num_blocks, page, num_kv_heads, head_dim), k_level, device="cuda", dtype=torch.int8
    ).to(payload_dtype)
    v_cache = torch.full(
        (num_blocks, page, num_kv_heads, head_dim), v_level, device="cuda", dtype=torch.int8
    ).to(payload_dtype)
    scales = torch.ones(num_blocks, page, num_kv_heads, device="cuda", dtype=torch.float32)
    block_table = torch.arange(num_blocks, device="cuda", dtype=torch.int32).view(1, num_blocks)
    cu_seqlens = torch.tensor([0, seqlen], device="cuda", dtype=torch.int32)

    out = paged_prefill_quantized_cuda(
        q, k_cache, v_cache, scales, scales.clone(), block_table, cu_seqlens, cu_seqlens
    ).float()

    torch.testing.assert_close(out, torch.full_like(out, float(v_level)), **_tol(dtype))
