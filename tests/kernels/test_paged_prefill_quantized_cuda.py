"""Native CUDA INT8/FP8 scale-only paged-prefill correctness tests."""

import os
import subprocess
import sys
import textwrap

import pytest
import torch

from operators.kv_cache.pytorch import quantize_symmetric_fp8, quantize_symmetric_int8
from operators.mini_flash_attention.pytorch import varlen_attention_ref

pytestmark = pytest.mark.gpu

# 页大小固定 16：Config.kvcache_block_size 的默认值，且 CUDA 执行路径的 gate 要求等于 16。
_CASES = [
    (16, [1, 15, 16, 17], [1, 2, 3, 4], 64, 8, 2),
    (16, [31, 32, 33], [3, 4, 5], 64, 2, 2),
    (16, [63, 64, 65], [4, 5, 6], 128, 8, 2),
    (16, [255, 256, 257], [5, 6, 7], 128, 2, 2),
]


def _tolerance(dtype: torch.dtype) -> dict[str, float]:
    """相对独立 FP32 oracle 的判据。

    反量化后的 K/V 在进入 MMA 前被舍入到模型 dtype——这是 tensor core 操作数精度决定的，
    Triton backend 的 consumer-fused read 也是同一口径——所以判据是数值容差而不是 bit-exact。
    atol 沿用原值，管住量级 O(1) 的普通输出行；rtol 管住用例里刻意注入的 ±2048 outlier：
    那些行输出量级在 1e3，绝对误差被量级放大。同一批输入上 Triton 相对同一个 FP32 oracle 的
    最大绝对偏差与 CUDA 同量级（bf16 下同为 4~8），因此这不是某一条 backend 独有的误差。
    """
    if dtype == torch.float16:
        return {"rtol": 5e-3, "atol": 1e-2}
    return {"rtol": 2e-2, "atol": 5e-2}


def _cu(lengths: list[int]) -> torch.Tensor:
    values = [0]
    for length in lengths:
        values.append(values[-1] + length)
    return torch.tensor(values, dtype=torch.int32, device="cuda")


def _case(
    payload_dtype: torch.dtype,
    dtype: torch.dtype,
    block_size: int,
    context_lens: list[int],
    query_lens: list[int],
    head_dim: int,
    q_heads: int,
    kv_heads: int,
    *,
    table_offset: int = 0,
):
    """Make a scrambled paged prefix/chunked case with FP32-dequantized oracle KV."""
    num_blocks = 8
    assert len(context_lens) == len(query_lens)
    assert q_heads % kv_heads == 0
    assert all(context >= query > 0 for context, query in zip(context_lens, query_lens))
    max_blocks = max((length + block_size - 1) // block_size for length in context_lens)
    table_rows: list[list[int]] = []
    for row, length in enumerate(context_lens):
        used_blocks = (length + block_size - 1) // block_size
        physical = [(row * 3 + logical * 2 + 1 + table_offset) % num_blocks for logical in range(used_blocks)]
        table_rows.append(physical + [-1] * (max_blocks - used_blocks))

    torch.manual_seed(521)
    fp_k = torch.randn(num_blocks, block_size, kv_heads, head_dim, device="cuda", dtype=dtype)
    fp_v = torch.randn_like(fp_k)
    fp_k[table_rows[0][0], 0, 0].zero_()
    fp_v[table_rows[0][0], 0, 0].zero_()
    fp_k[table_rows[1][0], 0, 1].fill_(0.03125)
    fp_v[table_rows[1][0], 0, 1].fill_(-0.03125)
    fp_k[table_rows[-1][1], 0, 0, 0] = 2048
    fp_v[table_rows[-1][1], 0, 0, 0] = -2048

    quantize = quantize_symmetric_int8 if payload_dtype == torch.int8 else quantize_symmetric_fp8
    k_cache, k_scales = quantize(fp_k)
    v_cache, v_scales = quantize(fp_v)
    block_table = torch.tensor(table_rows, dtype=torch.int32, device="cuda")
    cu_q, cu_k = _cu(query_lens), _cu(context_lens)
    q = torch.randn(sum(query_lens), q_heads, head_dim, dtype=dtype, device="cuda")

    packed_k, packed_v = [], []
    for row, length in enumerate(context_lens):
        physical = block_table[row, : (length + block_size - 1) // block_size].long()
        packed_k.append(
            k_cache[physical].reshape(-1, kv_heads, head_dim)[:length].float()
            * k_scales[physical].reshape(-1, kv_heads)[:length, :, None]
        )
        packed_v.append(
            v_cache[physical].reshape(-1, kv_heads, head_dim)[:length].float()
            * v_scales[physical].reshape(-1, kv_heads)[:length, :, None]
        )
    expected = varlen_attention_ref(q, torch.cat(packed_k), torch.cat(packed_v), cu_q, cu_k)
    return q, k_cache, v_cache, k_scales, v_scales, block_table, cu_q, cu_k, expected


@pytest.mark.parametrize("payload_dtype", [torch.int8, torch.float8_e4m3fn])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("case", _CASES)
def test_cuda_paged_prefill_quantized_matches_independent_oracle(payload_dtype, dtype, case):
    from operators.mini_flash_attention.cuda import paged_prefill_quantized_cuda

    q, kc, vc, ks, vs, table, cu_q, cu_k, expected = _case(payload_dtype, dtype, *case)
    actual = paged_prefill_quantized_cuda(q, kc, vc, ks, vs, table, cu_q, cu_k)
    torch.testing.assert_close(actual, expected, **_tolerance(dtype))
    assert torch.isfinite(actual).all()


@pytest.mark.parametrize(
    ("payload_dtype", "dtype"),
    [(torch.int8, torch.float16), (torch.float8_e4m3fn, torch.bfloat16)],
)
def test_cuda_paged_prefill_quantized_is_cuda_graph_capturable(payload_dtype, dtype):
    from operators.mini_flash_attention.cuda import paged_prefill_quantized_cuda

    primary = _case(payload_dtype, dtype, *_CASES[0], table_offset=0)
    alternate = _case(payload_dtype, dtype, *_CASES[0], table_offset=1)
    q, kc, vc, ks, vs, table, cu_q, cu_k, _ = primary
    q_alt, kc_alt, vc_alt, ks_alt, vs_alt, table_alt, cu_q_alt, cu_k_alt, expected_alt = alternate
    assert all(a.shape == b.shape for a, b in zip(primary[:8], alternate[:8]))

    paged_prefill_quantized_cuda(q, kc, vc, ks, vs, table, cu_q, cu_k)  # build outside capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = paged_prefill_quantized_cuda(q, kc, vc, ks, vs, table, cu_q, cu_k)

    q.copy_(q_alt)
    kc.copy_(kc_alt)
    vc.copy_(vc_alt)
    ks.copy_(ks_alt)
    vs.copy_(vs_alt)
    table.copy_(table_alt)
    cu_q.copy_(cu_q_alt)
    cu_k.copy_(cu_k_alt)
    graph.replay()
    torch.testing.assert_close(output, expected_alt, **_tolerance(dtype))


def test_cuda_paged_prefill_quantized_rejects_invalid_physical_block():
    """Invalid device-resident page IDs must fail, not issue an unchecked OOB load.

    The metadata guard traps asynchronously to keep graph capture free of host
    readback. Run it in a child process because a CUDA device trap poisons the
    process context by design.
    """
    script = textwrap.dedent(
        """
        import torch
        from operators.mini_flash_attention.cuda import paged_prefill_quantized_cuda

        q = torch.zeros(1, 2, 64, device="cuda", dtype=torch.float16)
        payload = torch.zeros(1, 16, 1, 64, device="cuda", dtype=torch.int8)
        scales = torch.ones(1, 16, 1, device="cuda", dtype=torch.float32)
        paged_prefill_quantized_cuda(
            q, payload, payload, scales, scales,
            torch.tensor([[1]], device="cuda", dtype=torch.int32),
            torch.tensor([0, 1], device="cuda", dtype=torch.int32),
            torch.tensor([0, 1], device="cuda", dtype=torch.int32),
        )
        torch.cuda.synchronize()
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=os.getcwd(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode != 0
    assert "CUDA error" in completed.stderr


def _median_us(fn, *, iters: int = 20, warmup: int = 5) -> float:
    """同进程内测中位数耗时；只用于同一次运行内两个 kernel 的比值判定。"""
    import statistics
    import time

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1e6)
    return statistics.median(samples)


def test_cuda_paged_prefill_quantized_decode_rows_beat_triton():
    """q_len=1 的行（混批里的 decode 序列）必须不劣于同路径的 Triton 实现。

    这个 kernel 的映射是 tiled 的：一个 CTA 负责 64 行 query，不管本序列 q_len 多少都要把
    可见 KV 完整串一遍。实测 q_len=1 与 q_len=64 只差 17%（247us vs 289us），也就是说代价
    是每 CTA 固定的 KV 流式开销，不是 tile 空转；ncu 显示 DRAM/L1/L2/SM 都没打满，瓶颈是
    48KB shared memory 把占用率压到 2 block/SM 之后延迟盖不住。因此旧的「< 4x decode
    kernel」阈值（按 decode 形状的逐行 SIMT 映射标定）对 tiled 映射不再成立。

    混批 decode 行的实际成本保证移到了引擎侧：ModelRunner 把 cache-backed 且 q_len=1 的
    连续 run 单独成组并带上 context_lens，QuantizedKVBackend 据此改走 decode kernel，
    由 tests/engine/kv_cache/ 的路由测试守。这里保留的判据是「不劣于 Triton」——那是这条
    代码路径唯一的替代实现，也是能挡住映射级退化的判据（曾经的逐行映射比 decode kernel
    慢 40 倍以上，同样会远远劣于 Triton）。
    """
    from operators.mini_flash_attention.cuda import paged_prefill_quantized_cuda
    from operators.mini_flash_attention.triton import paged_prefill_quantized_triton

    rows, context, block_size = 16, 512, 16
    q_heads, kv_heads, head_dim = 32, 8, 128
    max_blocks = context // block_size
    num_blocks = rows * max_blocks + 8
    torch.manual_seed(4021)
    fp_k = torch.randn(num_blocks, block_size, kv_heads, head_dim, device="cuda", dtype=torch.float16)
    fp_v = torch.randn_like(fp_k)
    k_cache, k_scales = quantize_symmetric_int8(fp_k)
    v_cache, v_scales = quantize_symmetric_int8(fp_v)
    block_table = (
        torch.randperm(num_blocks, device="cuda", dtype=torch.int32)[: rows * max_blocks]
        .reshape(rows, max_blocks)
        .contiguous()
    )
    q = torch.randn(rows, q_heads, head_dim, device="cuda", dtype=torch.float16)
    cu_q = _cu([1] * rows)
    cu_k = _cu([context] * rows)
    scale = head_dim**-0.5

    cuda_us = _median_us(
        lambda: paged_prefill_quantized_cuda(q, k_cache, v_cache, k_scales, v_scales, block_table, cu_q, cu_k, scale)
    )
    triton_us = _median_us(
        lambda: paged_prefill_quantized_triton(
            q, k_cache, v_cache, k_scales, v_scales, block_table, cu_q, cu_k, 1, scale
        )
    )
    assert cuda_us < triton_us, f"CUDA paged prefill {cuda_us:.1f}us vs Triton {triton_us:.1f}us"
