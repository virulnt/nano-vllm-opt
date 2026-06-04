"""融合 INT8 paged prefill 的最小 kernel microbench（评审 §3 性能门禁）。

回答三个风险：
1. 寄存器溢出——INT8 反量化临时值增加寄存器压力，spill 会抵消带宽收益；
2. 相对 FP16/reference 的延迟——融合是否真的比「gather+反量化出完整 FP16 KV」快；
3. 临时显存——reference 物化完整 FP16 KV，融合不应有等量峰值。

运行：python -m benchmarks.kv_cache_kernel_bench  （需 CUDA）
不是 pytest 用例；spill 硬门禁另见 tests/test_paged_prefill_int8.py。
"""

import torch

from myvllm.kernels.int8_kv_reference import (
    paged_prefill_attention_int8_reference,
    quantize_asymmetric_uint8,
)
from myvllm.kernels.triton_prefill import (
    _varlen_prefill_kernel,
    paged_prefill_int8_triton,
    paged_prefill_triton,
)


def _bench_ms(fn, warmup: int = 5, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def _peak_mib(fn) -> float:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - before
    return peak / (1024 * 1024)


def int8_kernel_regs(head_dim: int, num_kv_heads: int) -> tuple[int, int]:
    """清空编译缓存后只编译 INT8 变体，返回该变体的 (n_regs, n_spills)。"""
    _varlen_prefill_kernel.device_caches.clear()
    block_size = 256
    fp_k = torch.randn(4, block_size, num_kv_heads, head_dim, dtype=torch.float16, device="cuda")
    fp_v = torch.randn_like(fp_k)
    kc, kq = quantize_asymmetric_uint8(fp_k)
    vc, vq = quantize_asymmetric_uint8(fp_v)
    bt = torch.arange(4, dtype=torch.int32, device="cuda").reshape(1, 4)
    q = torch.randn(8, num_kv_heads, head_dim, dtype=torch.float16, device="cuda")
    cu_q = torch.tensor([0, 8], dtype=torch.int32, device="cuda")
    cu_k = torch.tensor([0, 8], dtype=torch.int32, device="cuda")
    paged_prefill_int8_triton(q, kc, vc, kq, vq, bt, cu_q, cu_k, 8)
    regs, spills = 0, 0
    for entry in _varlen_prefill_kernel.device_caches.values():
        cache = entry[0] if isinstance(entry, tuple) else entry
        for compiled in cache.values():
            regs = max(regs, compiled.n_regs)
            spills = max(spills, compiled.n_spills)
    return regs, spills


def _make_paged_case(context_len, query_len, num_q_heads, num_kv_heads, head_dim, dtype):
    block_size = 256
    num_blocks = (context_len + block_size - 1) // block_size
    total_blocks = num_blocks + 2
    fp_k = torch.randn(total_blocks, block_size, num_kv_heads, head_dim, dtype=dtype, device="cuda")
    fp_v = torch.randn_like(fp_k)
    kc, kq = quantize_asymmetric_uint8(fp_k)
    vc, vq = quantize_asymmetric_uint8(fp_v)
    bt = torch.arange(num_blocks, dtype=torch.int32, device="cuda").reshape(1, num_blocks)
    q = torch.randn(query_len, num_q_heads, head_dim, dtype=dtype, device="cuda")
    cu_q = torch.tensor([0, query_len], dtype=torch.int32, device="cuda")
    cu_k = torch.tensor([0, context_len], dtype=torch.int32, device="cuda")
    return kc, vc, kq, vq, bt, q, cu_q, cu_k, fp_k[:num_blocks], fp_v[:num_blocks]


def main():
    dtype = torch.float16
    num_q_heads, num_kv_heads, head_dim = 16, 8, 128
    print(f"# GQA nq={num_q_heads} nkv={num_kv_heads} head_dim={head_dim} dtype={dtype}")
    for hd in (64, 128):
        regs, spills = int8_kernel_regs(hd, num_kv_heads)
        print(f"# INT8 kernel head_dim={hd}: n_regs={regs} n_spills={spills}")
    print(f"{'ctx':>6} {'q':>4} | {'fused_ms':>9} {'fp16_ms':>9} {'ref_ms':>9} "
          f"| {'fused_MiB':>9} {'ref_MiB':>9}")
    for context_len in (1024, 4096, 16384):
        for query_len in (1, 128, 512):
            if query_len > context_len:
                continue
            case = _make_paged_case(
                context_len, query_len, num_q_heads, num_kv_heads, head_dim, dtype
            )
            kc, vc, kq, vq, bt, q, cu_q, cu_k, fp_k, fp_v = case
            fused = lambda: paged_prefill_int8_triton(q, kc, vc, kq, vq, bt, cu_q, cu_k, query_len)
            fp16 = lambda: paged_prefill_triton(q, fp_k, fp_v, bt, cu_q, cu_k, query_len)
            ref = lambda: paged_prefill_attention_int8_reference(q, kc, vc, kq, vq, bt, cu_q, cu_k)
            row = (
                f"{context_len:>6} {query_len:>4} | "
                f"{_bench_ms(fused):>9.4f} {_bench_ms(fp16):>9.4f} {_bench_ms(ref):>9.4f} | "
                f"{_peak_mib(fused):>9.3f} {_peak_mib(ref):>9.3f}"
            )
            print(row)


if __name__ == "__main__":
    main()
