"""Prefill attention kernel 级 benchmark

对比（需安装 flash-attn 作对照）：
  1. flash_attn_varlen_func —— 库实现（性能上限参照）
  2. varlen_prefill_triton  —— 连续 K/V 版（普通 prefill）
  3. paged_prefill_triton   —— 分页版（prefix cache 命中路径）

用途：量化prefill kernel 与 flash_attn 的差距（prefill 为算力瓶颈，
报告等效 TFLOPS）。
"""
import torch
from flash_attn import flash_attn_varlen_func

from operators.mini_flash_attention.triton.prefill import paged_prefill_triton, varlen_prefill_triton

BLOCK_SIZE = 256
# Qwen3-0.6B 的注意力形状。主线是 Qwen3-4B（nq=32/nkv=8），此处保留 0.6B 形状是为了
# 与 docs/attention-triton-integration.md §6 的历史对照表同口径，换形状会让那张表失参照。
NUM_Q_HEADS, NUM_KV_HEADS, HEAD_DIM = 16, 8, 128
DTYPE = torch.float16


def bench_op(fn, warmup=10, iters=50) -> float:
    """返回单次调用耗时（ms），CUDA event 计时。"""
    for _ in range(warmup):
        fn()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def attn_tflops(specs, ms):
    """causal attention 等效算力：QK^T 与 PV 各 2*pairs*nq*hd FLOPs。"""
    pairs = sum(sq * cached + sq * (sq + 1) / 2 for cached, sq in specs)
    flops = 4 * pairs * NUM_Q_HEADS * HEAD_DIM
    return flops / (ms * 1e-3) / 1e12


def setup_varlen(batch, seqlen):
    total = batch * seqlen
    q = torch.randn(total, NUM_Q_HEADS, HEAD_DIM, dtype=DTYPE, device="cuda")
    k = torch.randn(total, NUM_KV_HEADS, HEAD_DIM, dtype=DTYPE, device="cuda")
    v = torch.randn_like(k)
    cu = torch.arange(0, total + 1, seqlen, dtype=torch.int32, device="cuda")
    return q, k, v, cu


def setup_paged(batch, cached, new):
    full = cached + new
    nb = (full + BLOCK_SIZE - 1) // BLOCK_SIZE
    total_blocks = batch * nb
    k_cache = torch.randn(total_blocks, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM,
                          dtype=DTYPE, device="cuda")
    v_cache = torch.randn_like(k_cache)
    bt = torch.randperm(total_blocks, device="cuda", dtype=torch.int32) \
              .reshape(batch, nb).contiguous()
    q = torch.randn(batch * new, NUM_Q_HEADS, HEAD_DIM, dtype=DTYPE, device="cuda")
    cu_q = torch.arange(0, batch * new + 1, new, dtype=torch.int32, device="cuda")
    cu_k = torch.arange(0, batch * full + 1, full, dtype=torch.int32, device="cuda")
    return q, k_cache, v_cache, bt, cu_q, cu_k


def main():
    print(f"Prefill attention benchmark  "
          f"(nq={NUM_Q_HEADS}, nkv={NUM_KV_HEADS}, hd={HEAD_DIM}, {DTYPE})")

    print("\n-- 普通 varlen prefill（无缓存） --")
    header = f"{'batch':>5} {'seq':>6} | {'flash_attn':>10} {'triton':>10} | {'tr/fa':>6} {'best-TF':>8}"
    print(header)
    print("-" * len(header))
    for batch, seqlen in [(1, 512), (1, 2048), (1, 4096),
                          (4, 1024), (8, 512), (16, 1024), (32, 512)]:
        q, k, v, cu = setup_varlen(batch, seqlen)
        t_fa = bench_op(lambda: flash_attn_varlen_func(
            q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu,
            max_seqlen_q=seqlen, max_seqlen_k=seqlen, causal=True))
        t_tr = bench_op(lambda: varlen_prefill_triton(q, k, v, cu, cu, seqlen))
        specs = [(0, seqlen)] * batch
        print(f"{batch:>5} {seqlen:>6} | {t_fa:>9.3f}ms {t_tr:>9.3f}ms"
              f" | {t_fa / t_tr:>5.2f}x {attn_tflops(specs, min(t_fa, t_tr)):>6.1f}TF")
        del q, k, v, cu
        torch.cuda.empty_cache()

    print("\n-- prefix-cache 命中（分页读取） --")
    header = f"{'batch':>5} {'cached':>6} {'new':>5} | {'flash_attn':>10} {'triton':>10} | {'tr/fa':>6} {'best-TF':>8}"
    print(header)
    print("-" * len(header))
    for batch, cached, new in [(1, 1024, 512), (1, 3584, 512),
                               (4, 512, 512), (8, 1024, 256), (16, 2048, 128)]:
        q, kc, vc, bt, cu_q, cu_k = setup_paged(batch, cached, new)
        t_fa = bench_op(lambda: flash_attn_varlen_func(
            q, kc, vc, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
            max_seqlen_q=new, max_seqlen_k=cached + new,
            causal=True, block_table=bt))
        t_tr = bench_op(lambda: paged_prefill_triton(q, kc, vc, bt, cu_q, cu_k, new))
        specs = [(cached, new)] * batch
        print(f"{batch:>5} {cached:>6} {new:>5} | {t_fa:>9.3f}ms {t_tr:>9.3f}ms"
              f" | {t_fa / t_tr:>5.2f}x {attn_tflops(specs, min(t_fa, t_tr)):>6.1f}TF")
        del q, kc, vc, bt
        torch.cuda.empty_cache()

    print("\n(tr/fa 为相对 flash_attn 的速度，>1 表示更快；best-TF 为最快实现的等效算力)")


if __name__ == "__main__":
    main()
