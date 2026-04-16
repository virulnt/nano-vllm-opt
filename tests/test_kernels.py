"""自研 Triton attention kernel 数值正确性测试。

运行方式: python tests/test_kernels.py  (或 pytest tests/test_kernels.py)

对照基准:
- dense 版:   PyTorch 参考实现
- 分页版:     flash_attn_with_kvcache（引擎现用后端,乱序块表 + 不等长 batch）
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from flash_attn import flash_attn_with_kvcache

from myvllm.kernels.triton_attn import (
    paged_decode_triton,
    reference_decode_attention,
    triton_decode_attention,
)
from myvllm.kernels.triton_flash_decode import (
    flash_decode_triton,
    paged_flash_decode_triton,
)

torch.manual_seed(0)
BLOCK_SIZE = 256  # 与引擎 kvcache_block_size 一致（flash_attn 分页也要求 256 的倍数）


def _check(name, out, ref, tol):
    diff = (out.float() - ref.float()).abs().max().item()
    status = "PASS" if diff < tol else "FAIL"
    print(f"  {name}: max_diff={diff:.2e} {status}")
    return diff < tol


def _make_paged_case(context_lens_list, num_q_heads, num_kv_heads, head_dim, dtype):
    """构造分页 KV cache 测试数据,块表为乱序映射(非恒等)。"""
    batch = len(context_lens_list)
    max_len = max(context_lens_list)
    max_blocks = (max_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    total_blocks = batch * max_blocks + 3  # 多留几块,让映射有空隙

    k_cache = torch.randn(total_blocks, BLOCK_SIZE, num_kv_heads, head_dim,
                          dtype=dtype, device="cuda")
    v_cache = torch.randn_like(k_cache)

    perm = torch.randperm(total_blocks, device="cuda", dtype=torch.int32)
    block_tables = perm[: batch * max_blocks].reshape(batch, max_blocks).contiguous()

    q = torch.randn(batch, num_q_heads, head_dim, dtype=dtype, device="cuda")
    context_lens = torch.tensor(context_lens_list, dtype=torch.int32, device="cuda")
    return q, k_cache, v_cache, block_tables, context_lens


def test_dense_kernels():
    print("== dense decode kernels vs PyTorch 参考 ==")
    ok = True
    for dtype in (torch.float16, torch.bfloat16):
        for head_dim in (64, 128):
            q = torch.randn(2, 1, 32, head_dim, dtype=dtype, device="cuda")
            k = torch.randn(2, 1000, 8, head_dim, dtype=dtype, device="cuda")
            v = torch.randn_like(k)
            ref = reference_decode_attention(q, k, v)
            tag = f"{str(dtype).split('.')[-1]}/hd{head_dim}"
            tol = 8e-3 if dtype == torch.float16 else 4e-2
            ok &= _check(f"triton_decode [{tag}]", triton_decode_attention(q, k, v), ref, tol)
            ok &= _check(f"flash_decode  [{tag}]", flash_decode_triton(q, k, v), ref, tol)
    assert ok


def test_paged_kernels():
    print("== 分页 decode kernels vs flash_attn_with_kvcache ==")
    ok = True
    cases = [
        # (context_lens, nq, nkv, head_dim) — 覆盖跨块边界 255/256/257、GQA、不等长 batch
        ([1, 255, 256, 257], 32, 8, 128),
        ([100, 1000], 28, 4, 128),
        ([513, 64, 4096], 32, 8, 64),
        ([2048], 16, 16, 128),   # MHA、单序列长上下文
    ]
    for dtype in (torch.float16, torch.bfloat16):
        for lens, nq, nkv, hd in cases:
            q, k_cache, v_cache, bt, ctx_lens = _make_paged_case(lens, nq, nkv, hd, dtype)
            ref = flash_attn_with_kvcache(
                q.unsqueeze(1), k_cache, v_cache,
                cache_seqlens=ctx_lens, block_table=bt, causal=True,
            ).squeeze(1)
            tag = f"{str(dtype).split('.')[-1]}/lens={lens}/hd{hd}"
            tol = 8e-3 if dtype == torch.float16 else 4e-2
            ok &= _check(f"paged_decode       [{tag}]",
                         paged_decode_triton(q, k_cache, v_cache, bt, ctx_lens), ref, tol)
            ok &= _check(f"paged_flash_decode [{tag}]",
                         paged_flash_decode_triton(q, k_cache, v_cache, bt, ctx_lens), ref, tol)
            # 强制多 split,触发短序列的空 split 归约路径
            ok &= _check(f"paged_flash(s=8)   [{tag}]",
                         paged_flash_decode_triton(q, k_cache, v_cache, bt, ctx_lens,
                                                   num_splits=8), ref, tol)
    assert ok


if __name__ == "__main__":
    test_dense_kernels()
    test_paged_kernels()
    print("\nALL PASS")
