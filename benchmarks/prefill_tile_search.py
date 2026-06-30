"""paged prefill tile 配置网格搜索（block_size=16 专用）。

block_size 从 256 降到 16 后，BN 从固定 64 变为 16，tile 形状变化，原先为 BN=64
搜索的 warps/stages 组合不能沿用（见 operators/mini_flash_attention/triton/prefill.py 顶部注释）。
本脚本在 BN=16 固定的前提下扫 BM×num_warps×num_stages，用 Qwen3-4B 的
nq=32/nkv=8/hd=128 形状，分别对 FP16 与 INT8 两条 paged prefill 路径选优。

用法：.venv/bin/python -m benchmarks.prefill_tile_search
"""
import itertools
import time

import torch
import triton

from operators.mini_flash_attention.triton.prefill import _varlen_prefill_kernel

NUM_Q_HEADS = 32
NUM_KV_HEADS = 8
HEAD_DIM = 128
BLOCK_SIZE = 16
BN = 16  # 固定：等于 block_size，保证一个 tile 不跨物理页
BM_GRID = (32, 64, 128)
WARPS_GRID = (2, 4, 8)
STAGES_GRID = (2, 3, 4)
REPEATS = 30
WARMUP = 10

# (num_seqs, ctx_len, query_len) —— chunked prefill 命中场景，query_len 为本轮新 token 数
SHAPES = [
    (1, 512, 512),
    (1, 4096, 512),
    (4, 2048, 256),
    (8, 1024, 128),
]


def _make_inputs(num_seqs, ctx_len, query_len, dtype, int8):
    device = "cuda"
    total_q = num_seqs * query_len
    total_k = num_seqs * ctx_len
    num_blocks = num_seqs * (ctx_len // BLOCK_SIZE) + 2
    max_blocks = ctx_len // BLOCK_SIZE + 1

    q = torch.randn(total_q, NUM_Q_HEADS, HEAD_DIM, dtype=dtype, device=device)
    cu_q = torch.arange(0, total_q + 1, query_len, dtype=torch.int32, device=device)
    cu_k = torch.arange(0, total_k + 1, ctx_len, dtype=torch.int32, device=device)

    block_tables = torch.zeros(num_seqs, max_blocks, dtype=torch.int32, device=device)
    for s in range(num_seqs):
        blocks = torch.randperm(ctx_len // BLOCK_SIZE, device=device)[: ctx_len // BLOCK_SIZE]
        block_tables[s, : ctx_len // BLOCK_SIZE] = s * (ctx_len // BLOCK_SIZE) + blocks

    if int8:
        k_cache = torch.randint(-128, 128, (num_blocks, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM),
                                 dtype=torch.int8, device=device)
        v_cache = torch.randint(-128, 128, (num_blocks, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM),
                                 dtype=torch.int8, device=device)
        k_scales = torch.rand(num_blocks, BLOCK_SIZE, NUM_KV_HEADS, dtype=torch.float32, device=device) + 0.1
        v_scales = torch.rand(num_blocks, BLOCK_SIZE, NUM_KV_HEADS, dtype=torch.float32, device=device) + 0.1
    else:
        k_cache = torch.randn(num_blocks, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM, dtype=dtype, device=device)
        v_cache = torch.randn(num_blocks, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM, dtype=dtype, device=device)
        k_scales = v_scales = q  # 占位，QUANT_KV=False 分支不读取

    return q, k_cache, v_cache, k_scales, v_scales, block_tables, cu_q, cu_k, query_len


def _launch(bm, num_warps, num_stages, int8, args):
    q, k_cache, v_cache, k_scales, v_scales, block_tables, cu_q, cu_k, max_seqlen_q = args
    total_q, num_q_heads, head_dim = q.shape
    num_seqs = cu_q.numel() - 1
    scale = head_dim ** -0.5
    out = torch.empty_like(q)
    grid = (triton.cdiv(max_seqlen_q, bm), num_seqs, num_q_heads)

    ks = k_scales if int8 else block_tables
    vs = v_scales if int8 else block_tables
    ks_strides = k_scales.stride() if int8 else (0, 0, 0)
    vs_strides = v_scales.stride() if int8 else (0, 0, 0)

    _varlen_prefill_kernel[grid](
        q, k_cache, v_cache, out,
        cu_q, cu_k,
        block_tables,
        ks, vs,
        q.stride(0), q.stride(1), q.stride(2),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
        out.stride(0), out.stride(1), out.stride(2),
        block_tables.stride(0),
        *ks_strides, *vs_strides,
        NUM_KV_HEADS, NUM_Q_HEADS, scale,
        BLOCK_SIZE=BLOCK_SIZE,
        BM=bm, BN=BN,
        HEAD_DIM=HEAD_DIM,
        PAGED=True,
        QUANT_KV=int8,
        num_warps=num_warps, num_stages=num_stages,
    )
    return out


def _time_config(bm, num_warps, num_stages, int8, dtype):
    try:
        torch.cuda.synchronize()
        latencies = []
        for shape in SHAPES:
            args = _make_inputs(*shape, dtype=dtype, int8=int8)
            for _ in range(WARMUP):
                _launch(bm, num_warps, num_stages, int8, args)
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(REPEATS):
                _launch(bm, num_warps, num_stages, int8, args)
            torch.cuda.synchronize()
            latencies.append((time.perf_counter() - start) / REPEATS * 1e3)
        return latencies
    except triton.runtime.errors.OutOfResources:
        return None
    except Exception as e:  # noqa: BLE001 -- 记录并跳过非法/超限配置，不让搜索中断
        return f"error: {type(e).__name__}: {e}"


def main():
    assert torch.cuda.is_available()
    dtype = torch.float16
    for label, int8 in (("FP16", False), ("INT8", True)):
        print(f"\n=== {label} paged prefill, BN={BN}, block_size={BLOCK_SIZE} ===")
        results = []
        for bm, num_warps, num_stages in itertools.product(BM_GRID, WARPS_GRID, STAGES_GRID):
            if bm < num_warps * 16:  # 每 warp 至少 16 行，过小组合必然 illegal
                continue
            lat = _time_config(bm, num_warps, num_stages, int8, dtype)
            if lat is None:
                print(f"  BM={bm:3d} w={num_warps} s={num_stages}: OOR (out of resources)")
                continue
            if isinstance(lat, str):
                print(f"  BM={bm:3d} w={num_warps} s={num_stages}: {lat}")
                continue
            worst_ratio_placeholder = max(lat)
            print(f"  BM={bm:3d} w={num_warps} s={num_stages}: "
                  + " ".join(f"{v:.3f}ms" for v in lat)
                  + f"  sum={sum(lat):.3f}ms")
            results.append((sum(lat), bm, num_warps, num_stages, lat))
        results.sort(key=lambda r: r[0])
        print(f"  --- best by sum-of-shape latency ---")
        for sum_lat, bm, num_warps, num_stages, lat in results[:5]:
            print(f"  BM={bm:3d} w={num_warps} s={num_stages}  sum={sum_lat:.3f}ms  {lat}")


if __name__ == "__main__":
    main()
