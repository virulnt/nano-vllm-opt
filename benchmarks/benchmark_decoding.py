"""Decode attention kernel 级 benchmark

在真实的分页 KV cache 布局上对比：
  1. flash_attn_with_kvcache   —— 引擎默认后端（手写 CUDA，性能上限参照）
  2. paged_decode_triton       —— 自研单 kernel 分页版（引擎 triton 后端）
  3. paged_flash_decode_triton —— 自研分页 split-K 版（Flash Decoding）

用途：
  - 量化自研 kernel 与 flash_attn 的差距
  - 找出 split-K 相对单 kernel 版的收益区间，校准引擎的 SPLIT_THRESHOLD
"""
import torch
from flash_attn import flash_attn_with_kvcache

from myvllm.kernels.triton_attn import paged_decode_triton
from myvllm.kernels.triton_flash_decode import auto_num_splits, paged_flash_decode_triton

BLOCK_SIZE = 256
# Qwen3-0.6B 的注意力形状，与 benchmark_tps.py 用的模型一致
NUM_Q_HEADS, NUM_KV_HEADS, HEAD_DIM = 16, 8, 128
DTYPE = torch.float16

def setup_paged_case(batch: int, seq_len: int):
    """构造分页 KV cache 测试数据（乱序块表）。"""
    max_blocks = (seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    total_blocks = batch * max_blocks

    k_cache = torch.randn(total_blocks, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM,
                          dtype=DTYPE, device="cuda")
    v_cache = torch.randn_like(k_cache)
    block_tables = torch.randperm(total_blocks, device="cuda", dtype=torch.int32) \
                        .reshape(batch, max_blocks).contiguous()
    q = torch.randn(batch, NUM_Q_HEADS, HEAD_DIM, dtype=DTYPE, device="cuda")
    context_lens = torch.full((batch,), seq_len, dtype=torch.int32, device="cuda")
    return q, k_cache, v_cache, block_tables, context_lens


def bench_op(fn, warmup=10, iters=100) -> float:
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


def kv_bandwidth_gb(batch, seq_len, ms):
    """decode 是带宽瓶颈：主要流量 = 读整段 K + V。"""
    nbytes = 2 * batch * seq_len * NUM_KV_HEADS * HEAD_DIM * DTYPE.itemsize
    return nbytes / (ms * 1e-3) / 1e9


def main():
    print(f"Decode attention benchmark  "
          f"(nq={NUM_Q_HEADS}, nkv={NUM_KV_HEADS}, hd={HEAD_DIM}, "
          f"block={BLOCK_SIZE}, {DTYPE})")
    header = (f"{'batch':>5} {'seq':>6} | {'flash_attn':>10} {'paged':>10} "
              f"{'split-K':>10} | {'paged/fa':>8} {'splitK/fa':>9} "
              f"{'splits':>6} {'best-BW':>8}")
    print(header)
    print("-" * len(header))

    configs = [
        (1, 1024), (1, 4096), (1, 16384),
        (4, 1024), (4, 4096),
        (16, 1024), (16, 4096),
        (64, 512), (64, 2048),
        (256, 512),
    ]

    for batch, seq_len in configs:
        q, kc, vc, bt, lens = setup_paged_case(batch, seq_len)
        iters = 100 if batch * seq_len <= 262144 else 30
        splits = auto_num_splits(seq_len, NUM_Q_HEADS, batch)

        t_fa = bench_op(lambda: flash_attn_with_kvcache(
            q.unsqueeze(1), kc, vc, cache_seqlens=lens, block_table=bt, causal=True),
            iters=iters)
        t_pg = bench_op(lambda: paged_decode_triton(q, kc, vc, bt, lens), iters=iters)
        t_sk = bench_op(lambda: paged_flash_decode_triton(
            q, kc, vc, bt, lens, max_context_len=seq_len), iters=iters)

        best = min(t_fa, t_pg, t_sk)
        print(f"{batch:>5} {seq_len:>6} | {t_fa:>9.3f}ms {t_pg:>9.3f}ms {t_sk:>9.3f}ms"
              f" | {t_fa / t_pg:>7.2f}x {t_fa / t_sk:>8.2f}x {splits:>6}"
              f" {kv_bandwidth_gb(batch, seq_len, best):>6.0f}GB/s")

        del q, kc, vc, bt, lens
        torch.cuda.empty_cache()

    print("\n(paged/fa、splitK/fa 为相对 flash_attn 的速度，>1 表示自研更快；"
          "best-BW 为最快实现的等效 KV 读带宽)")


if __name__ == "__main__":
    main()
