"""Triton attention kernel 数值正确性测试。

运行方式: python tests/test_kernels.py  (或 pytest tests/test_kernels.py)

对照基准:
- dense 版:   PyTorch 参考实现
- 分页版:     PyTorch gather 参考（flash_attn 可用时追加对照;乱序块表 + 不等长 batch）

flash-attn 仅作对照组:未安装时对照断言自动跳过,PyTorch 参考断言始终执行。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest
import torch

try:
    from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
    HAS_FLASH_ATTN = True
except ImportError:
    HAS_FLASH_ATTN = False

from operators.mini_flash_attention.pytorch import decode_attention_ref
from operators.mini_flash_attention.triton.decode import (
    paged_decode_triton,
    triton_decode_attention,
)
from operators.mini_flash_attention.triton.flash_decode import (
    flash_decode_triton,
    paged_flash_decode_triton,
)

# 本文件每个用例都要真实 CUDA（Triton kernel / CUDA graph / 设备张量），
# 由根 conftest 的 gpu marker 钩子统一在无卡环境跳过。
pytestmark = pytest.mark.gpu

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
            ref = decode_attention_ref(q, k, v)
            tag = f"{str(dtype).split('.')[-1]}/hd{head_dim}"
            tol = 8e-3 if dtype == torch.float16 else 4e-2
            ok &= _check(f"triton_decode [{tag}]", triton_decode_attention(q, k, v), ref, tol)
            ok &= _check(f"flash_decode  [{tag}]", flash_decode_triton(q, k, v), ref, tol)
    assert ok


def _gather_paged_kv(k_cache, v_cache, block_tables, context_lens_list):
    """按块表把分页 K/V 收集回逐序列连续张量（PyTorch 参考路径用）。"""
    out = []
    for i, ctx_len in enumerate(context_lens_list):
        nb = (ctx_len + BLOCK_SIZE - 1) // BLOCK_SIZE
        ids = block_tables[i, :nb].long()
        k = k_cache[ids].reshape(-1, *k_cache.shape[2:])[:ctx_len]
        v = v_cache[ids].reshape(-1, *v_cache.shape[2:])[:ctx_len]
        out.append((k, v))
    return out


def test_paged_kernels():
    print("== 分页 decode kernels vs PyTorch gather 参考 ==")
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
            tag = f"{str(dtype).split('.')[-1]}/lens={lens}/hd{hd}"
            tol = 8e-3 if dtype == torch.float16 else 4e-2
            # PyTorch 主参考：逐序列 gather 后跑 dense 参考实现
            ref_rows = []
            for i, (k_seq, v_seq) in enumerate(
                    _gather_paged_kv(k_cache, v_cache, bt, lens)):
                ref_rows.append(decode_attention_ref(
                    q[i:i + 1].unsqueeze(1), k_seq[None], v_seq[None]).squeeze(1))
            ref = torch.cat(ref_rows)
            if HAS_FLASH_ATTN:
                fa_ref = flash_attn_with_kvcache(
                    q.unsqueeze(1), k_cache, v_cache,
                    cache_seqlens=ctx_lens, block_table=bt, causal=True,
                ).squeeze(1)
                ok &= _check(f"flash 自身 vs torch [{tag}]", fa_ref, ref, tol)
            ok &= _check(f"paged_decode       [{tag}]",
                         paged_decode_triton(q, k_cache, v_cache, bt, ctx_lens), ref, tol)
            ok &= _check(f"paged_flash_decode [{tag}]",
                         paged_flash_decode_triton(q, k_cache, v_cache, bt, ctx_lens), ref, tol)
            # 强制多 split,触发短序列的空 split 归约路径
            ok &= _check(f"paged_flash(s=8)   [{tag}]",
                         paged_flash_decode_triton(q, k_cache, v_cache, bt, ctx_lens,
                                                   num_splits=8), ref, tol)
    assert ok


def test_reference_prefill():
    """参考实现自检：无缓存时与 SDPA causal 等价；带 cached prefix 时与显式 mask 等价。"""
    import torch.nn.functional as F
    from operators.mini_flash_attention.pytorch import varlen_attention_ref

    print("== varlen_attention_ref vs SDPA ==")
    ok = True
    nq, nkv, hd = 16, 8, 128
    groups = nq // nkv

    # 无缓存：两条不等长序列，cu_q == cu_k
    lens = [5, 33]
    total = sum(lens)
    q = torch.randn(total, nq, hd, dtype=torch.float16, device="cuda")
    k = torch.randn(total, nkv, hd, dtype=torch.float16, device="cuda")
    v = torch.randn_like(k)
    cu = torch.tensor([0, 5, 38], dtype=torch.int32, device="cuda")
    out = varlen_attention_ref(q, k, v, cu, cu)
    for s, e in ((0, 5), (5, 38)):
        q_i = q[s:e].permute(1, 0, 2)[None].float()                                # (1, nq, sq, hd)
        k_i = k[s:e].repeat_interleave(groups, dim=1).permute(1, 0, 2)[None].float()
        v_i = v[s:e].repeat_interleave(groups, dim=1).permute(1, 0, 2)[None].float()
        ref = F.scaled_dot_product_attention(q_i, k_i, v_i, is_causal=True)
        ok &= _check(f"ref/no-cache[{s}:{e}]",
                     out[s:e], ref[0].permute(1, 0, 2), 1e-3)

    # 带 cached prefix：cached=256，新 token 7 个（is_causal 不适用，需显式 mask）
    cached, new = 256, 7
    q1 = torch.randn(new, nq, hd, dtype=torch.float16, device="cuda")
    k1 = torch.randn(cached + new, nkv, hd, dtype=torch.float16, device="cuda")
    v1 = torch.randn_like(k1)
    cu_q1 = torch.tensor([0, new], dtype=torch.int32, device="cuda")
    cu_k1 = torch.tensor([0, cached + new], dtype=torch.int32, device="cuda")
    out1 = varlen_attention_ref(q1, k1, v1, cu_q1, cu_k1)
    pos_q = torch.arange(new, device="cuda")[:, None] + cached
    pos_k = torch.arange(cached + new, device="cuda")[None, :]
    attn_mask = pos_k <= pos_q                                                     # (new, cached+new) bool
    q_i = q1.permute(1, 0, 2)[None].float()
    k_i = k1.repeat_interleave(groups, dim=1).permute(1, 0, 2)[None].float()
    v_i = v1.repeat_interleave(groups, dim=1).permute(1, 0, 2)[None].float()
    ref1 = F.scaled_dot_product_attention(q_i, k_i, v_i, attn_mask=attn_mask)
    ok &= _check("ref/cached=256", out1, ref1[0].permute(1, 0, 2), 1e-3)
    assert ok


def _make_varlen_case(lens, num_q_heads, num_kv_heads, head_dim, dtype):
    """打包 varlen 测试数据（无缓存：cu_q == cu_k）。"""
    total = sum(lens)
    q = torch.randn(total, num_q_heads, head_dim, dtype=dtype, device="cuda")
    k = torch.randn(total, num_kv_heads, head_dim, dtype=dtype, device="cuda")
    v = torch.randn_like(k)
    cu = torch.tensor([0] + torch.tensor(lens).cumsum(0).tolist(),
                      dtype=torch.int32, device="cuda")
    return q, k, v, cu


def test_prefill_varlen():
    print("== varlen prefill kernel vs PyTorch 参考 ==")
    from operators.mini_flash_attention.pytorch import varlen_attention_ref
    from operators.mini_flash_attention.triton.prefill import varlen_prefill_triton
    ok = True
    cases = [
        # (lens, nq, nkv, head_dim) — 覆盖 len=1、跨 BLOCK_M(64) 边界、GQA、MHA、长序列
        ([1, 17, 64, 65, 500], 16, 8, 128),
        ([100, 1000], 28, 4, 128),
        ([64], 32, 8, 64),
        ([2048, 3], 16, 16, 128),
    ]
    for dtype in (torch.float16, torch.bfloat16):
        for lens, nq, nkv, hd in cases:
            q, k, v, cu = _make_varlen_case(lens, nq, nkv, hd, dtype)
            ref = varlen_attention_ref(q, k, v, cu, cu)
            out = varlen_prefill_triton(q, k, v, cu, cu, max(lens))
            tag = f"{str(dtype).split('.')[-1]}/lens={lens}/hd{hd}"
            tol = 1e-2 if dtype == torch.float16 else 5e-2
            ok &= _check(f"varlen_prefill [{tag}]", out, ref, tol)
            if HAS_FLASH_ATTN:
                fa = flash_attn_varlen_func(
                    q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu,
                    max_seqlen_q=max(lens), max_seqlen_k=max(lens), causal=True)
                ok &= _check(f"varlen vs flash [{tag}]", out, fa,
                             8e-3 if dtype == torch.float16 else 4e-2)
    assert ok


def _make_prefill_paged_case(specs, num_q_heads, num_kv_heads, head_dim, dtype):
    """构造 prefix-cache prefill 测试数据。

    specs: [(cached_len, new_len)]，cached_len 必须是 256 的倍数（引擎按整块命中）。
    返回分页 cache（乱序块表）+ 与之内容一致的 varlen 打包 K/V（参考实现用）。
    """
    full_lens = [c + n for c, n in specs]
    new_lens = [n for _, n in specs]
    blocks_per_seq = [(l + BLOCK_SIZE - 1) // BLOCK_SIZE for l in full_lens]
    total_blocks = sum(blocks_per_seq) + 3
    max_blocks = max(blocks_per_seq)

    k_cache = torch.zeros(total_blocks, BLOCK_SIZE, num_kv_heads, head_dim,
                          dtype=dtype, device="cuda")
    v_cache = torch.zeros_like(k_cache)
    perm = torch.randperm(total_blocks).tolist()

    q_parts, k_parts, v_parts, bt_rows = [], [], [], []
    cursor = 0
    for (cached, new), full, nb in zip(specs, full_lens, blocks_per_seq):
        assert cached % BLOCK_SIZE == 0
        blocks = perm[cursor:cursor + nb]
        cursor += nb
        k_full = torch.randn(full, num_kv_heads, head_dim, dtype=dtype, device="cuda")
        v_full = torch.randn_like(k_full)
        for j, b in enumerate(blocks):
            rows = k_full[j * BLOCK_SIZE:(j + 1) * BLOCK_SIZE]
            k_cache[b, :rows.shape[0]] = rows
            v_cache[b, :rows.shape[0]] = v_full[j * BLOCK_SIZE:(j + 1) * BLOCK_SIZE]
        q_parts.append(torch.randn(new, num_q_heads, head_dim, dtype=dtype, device="cuda"))
        k_parts.append(k_full)
        v_parts.append(v_full)
        bt_rows.append(blocks + [-1] * (max_blocks - nb))    # 引擎同款 -1 padding

    q = torch.cat(q_parts)
    k_packed, v_packed = torch.cat(k_parts), torch.cat(v_parts)
    bt = torch.tensor(bt_rows, dtype=torch.int32, device="cuda")
    cu_q = torch.tensor([0] + torch.tensor(new_lens).cumsum(0).tolist(),
                        dtype=torch.int32, device="cuda")
    cu_k = torch.tensor([0] + torch.tensor(full_lens).cumsum(0).tolist(),
                        dtype=torch.int32, device="cuda")
    return q, k_packed, v_packed, k_cache, v_cache, bt, cu_q, cu_k


def test_prefill_varlen_fused_qkv():
    """回归测试：k/v 为 fused qkv 切片视图、token stride 各不相同（引擎真实条件）。

    曾有 bug：kernel 用 K 的 token stride 同时寻址 V。同 stride 的构造数据
    测不出来，引擎里 v.stride(0) = qkv 总宽导致 V 读错内存、输出乱码。
    """
    from operators.mini_flash_attention.pytorch import varlen_attention_ref
    from operators.mini_flash_attention.triton.prefill import varlen_prefill_triton
    print("== varlen prefill（fused qkv 切片，k/v stride 不同）==")
    ok = True
    nq, nkv, hd = 16, 8, 128
    lens = [33, 4096]
    total = sum(lens)
    for dtype in (torch.float16, torch.bfloat16):
        fused = torch.randn(total, (nq + 2 * nkv) * hd, dtype=dtype, device="cuda")
        # 精确还原引擎条件：q/k 过 RMSNorm+RoPE 后是连续新张量，
        # v 是 fused qkv 的列切片视图 → k.stride(0)=1024 与 v.stride(0)=4096 不同
        q = fused[:, : nq * hd].view(total, nq, hd).contiguous()
        k = fused[:, nq * hd : (nq + nkv) * hd].view(total, nkv, hd).contiguous()
        v = fused[:, (nq + nkv) * hd :].view(total, nkv, hd)
        assert k.stride(0) != v.stride(0), "测试前提：k/v token stride 必须不同"
        cu = torch.tensor([0, lens[0], total], dtype=torch.int32, device="cuda")
        ref = varlen_attention_ref(
            q.contiguous(), k.contiguous(), v.contiguous(), cu, cu)
        out = varlen_prefill_triton(q, k, v, cu, cu, max(lens))
        tag = str(dtype).split(".")[-1]
        tol = 1e-2 if dtype == torch.float16 else 5e-2
        ok &= _check(f"fused_qkv [{tag}]", out, ref, tol)
    assert ok


def test_prefill_paged():
    print("== paged prefill kernel vs PyTorch 参考 ==")
    from operators.mini_flash_attention.pytorch import varlen_attention_ref
    from operators.mini_flash_attention.triton.prefill import paged_prefill_triton
    ok = True
    cases = [
        # [(cached, new)] — 覆盖无缓存序列混入、单 token 增量、跨块边界、长上下文
        ([(0, 100), (256, 30), (512, 511)], 16, 8, 128),
        ([(256, 1)], 32, 8, 128),
        ([(0, 64), (0, 65)], 28, 4, 64),
        ([(1024, 257), (256, 256)], 16, 16, 128),
    ]
    for dtype in (torch.float16, torch.bfloat16):
        for specs, nq, nkv, hd in cases:
            q, kp, vp, kc, vc, bt, cu_q, cu_k = _make_prefill_paged_case(
                specs, nq, nkv, hd, dtype)
            max_q = max(n for _, n in specs)
            ref = varlen_attention_ref(q, kp, vp, cu_q, cu_k)
            out = paged_prefill_triton(q, kc, vc, bt, cu_q, cu_k, max_q)
            tag = f"{str(dtype).split('.')[-1]}/specs={specs}/hd{hd}"
            tol = 1e-2 if dtype == torch.float16 else 5e-2
            ok &= _check(f"paged_prefill [{tag}]", out, ref, tol)
            if HAS_FLASH_ATTN:
                max_k = max(c + n for c, n in specs)
                fa = flash_attn_varlen_func(
                    q, kc, vc, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
                    max_seqlen_q=max_q, max_seqlen_k=max_k,
                    causal=True, block_table=bt)
                ok &= _check(f"paged vs flash [{tag}]", out, fa,
                             8e-3 if dtype == torch.float16 else 4e-2)
    assert ok


def test_prefill_paged_block_size_16():
    """FP16 paged prefill 在 block_size=16（新默认值）下的 BN=16 tile 路径正确性。

    与 test_prefill_paged 的 BLOCK_SIZE=256 用例互补：本用例独立构造 block_size=16
    的分页 cache，不复用模块级 BLOCK_SIZE 常量，避免牵动其余按 256 假设写的用例。
    覆盖非整除边界：context_len 相对 16 分别是不满一块 / 恰好一块 / 跨块。
    """
    from operators.mini_flash_attention.pytorch import varlen_attention_ref
    from operators.mini_flash_attention.triton.prefill import paged_prefill_triton
    print("== paged prefill kernel（block_size=16）vs PyTorch 参考 ==")
    block_size = 16
    ok = True
    # [(cached, new)]：cached 必须整除 block_size
    cases = [
        ([(0, 1)], 8, 2, 64),      # 单 token，不满一块
        ([(0, 16)], 8, 2, 64),     # 恰好一块
        ([(16, 17)], 8, 2, 64),    # prefix 命中一块 + 跨入下一块
        ([(0, 5), (32, 3)], 16, 4, 128),  # 多序列混合
    ]
    for dtype in (torch.float16, torch.bfloat16):
        for specs, nq, nkv, hd in cases:
            full_lens = [c + n for c, n in specs]
            new_lens = [n for _, n in specs]
            blocks_per_seq = [(l + block_size - 1) // block_size for l in full_lens]
            total_blocks = sum(blocks_per_seq) + 3
            max_blocks = max(blocks_per_seq)

            k_cache = torch.zeros(total_blocks, block_size, nkv, hd, dtype=dtype, device="cuda")
            v_cache = torch.zeros_like(k_cache)
            perm = torch.randperm(total_blocks).tolist()

            q_parts, k_parts, v_parts, bt_rows = [], [], [], []
            cursor = 0
            for (cached, new), full, nb in zip(specs, full_lens, blocks_per_seq):
                assert cached % block_size == 0
                blocks = perm[cursor:cursor + nb]
                cursor += nb
                k_full = torch.randn(full, nkv, hd, dtype=dtype, device="cuda")
                v_full = torch.randn_like(k_full)
                for j, b in enumerate(blocks):
                    rows = k_full[j * block_size:(j + 1) * block_size]
                    k_cache[b, :rows.shape[0]] = rows
                    v_cache[b, :rows.shape[0]] = v_full[j * block_size:(j + 1) * block_size]
                q_parts.append(torch.randn(new, nq, hd, dtype=dtype, device="cuda"))
                k_parts.append(k_full)
                v_parts.append(v_full)
                bt_rows.append(blocks + [-1] * (max_blocks - nb))

            q = torch.cat(q_parts)
            k_packed, v_packed = torch.cat(k_parts), torch.cat(v_parts)
            bt = torch.tensor(bt_rows, dtype=torch.int32, device="cuda")
            cu_q = torch.tensor([0] + torch.tensor(new_lens).cumsum(0).tolist(),
                                dtype=torch.int32, device="cuda")
            cu_k = torch.tensor([0] + torch.tensor(full_lens).cumsum(0).tolist(),
                                dtype=torch.int32, device="cuda")
            max_q = max(new_lens)

            ref = varlen_attention_ref(q, k_packed, v_packed, cu_q, cu_k)
            out = paged_prefill_triton(q, k_cache, v_cache, bt, cu_q, cu_k, max_q)
            tag = f"{str(dtype).split('.')[-1]}/specs={specs}/hd{hd}"
            tol = 1e-2 if dtype == torch.float16 else 5e-2
            ok &= _check(f"paged_prefill block16 [{tag}]", out, ref, tol)
    assert ok


if __name__ == "__main__":
    test_dense_kernels()
    test_paged_kernels()
    test_reference_prefill()
    test_prefill_varlen()
    test_prefill_varlen_fused_qkv()
    test_prefill_paged()
    test_prefill_paged_block_size_16()
    print("\nALL PASS")
