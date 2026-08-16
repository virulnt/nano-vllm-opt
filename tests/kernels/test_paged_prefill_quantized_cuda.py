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

_CASES = [
    (16, [1, 15, 16, 17], [1, 2, 3, 4], 64, 8, 2),
    (32, [31, 32, 33], [3, 4, 5], 64, 2, 2),
    (64, [63, 64, 65], [4, 5, 6], 128, 8, 2),
    (256, [255, 256, 257], [5, 6, 7], 128, 2, 2),
]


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
    tolerance = 1e-2 if dtype == torch.float16 else 5e-2
    error = (actual.float() - expected.float()).abs().max().item()
    assert error < tolerance, f"{payload_dtype} CUDA paged prefill error: {error}"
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
    torch.testing.assert_close(output, expected_alt, rtol=0, atol=1e-2 if dtype == torch.float16 else 5e-2)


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


def test_cuda_paged_prefill_quantized_decode_rows_track_decode_kernel():
    """q_len=1 的行（mixed batch 里的 decode 序列）必须和 decode kernel 同量级。

    这两个 kernel 在这组输入上做的是同一件事：读同一批分页 payload/scale，对每行做一次
    完整的 online softmax。曾经的「每线程一个输出维度」映射让 CTA 内 128 个线程各自重算
    整条 QK 点积，同一工作量比 decode kernel 慢 40 倍以上，混批步的 attention 因此涨到
    每层毫秒级。比值判据取同一次运行内的两个中位数，不依赖绝对耗时，阈值留足余量。
    """
    from operators.mini_flash_attention.cuda import paged_prefill_quantized_cuda
    from operators.mini_flash_attention.cuda.kernel import paged_decode_quantized_cuda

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
    context_lens = torch.full((rows,), context, dtype=torch.int32, device="cuda")
    scale = head_dim**-0.5

    prefill_us = _median_us(
        lambda: paged_prefill_quantized_cuda(q, k_cache, v_cache, k_scales, v_scales, block_table, cu_q, cu_k, scale)
    )
    decode_us = _median_us(
        lambda: paged_decode_quantized_cuda(q, k_cache, v_cache, k_scales, v_scales, block_table, context_lens, scale)
    )
    assert prefill_us < 4.0 * decode_us, f"paged prefill {prefill_us:.1f}us vs decode {decode_us:.1f}us"
