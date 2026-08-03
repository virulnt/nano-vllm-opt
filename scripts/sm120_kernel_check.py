"""RTX PRO 6000（sm_120）上逐个算子对拍 PyTorch oracle 的独立正确性脚本，覆盖 Qwen3.5-27B 几何。

不走 pytest、不加载模型；每项检查独立捕获异常，最后汇总并以非零退出码报告失败项。判据沿用本地
tests/kernels 中同一算子的冻结门限，但不导入 tests/（该目录不入库、未必同步到服务器）。

27B 几何：hidden 5120、intermediate 17408；full attention Q/KV heads 24/4、head_dim 256；
GDN H/HV/K/V/conv = 16/48/128/128/4（conv_dim 10240）；KV block 16、FP8 KV。

sm_120 上第一次执行的代码路径：
- ``operators/attention/cuda/prefill.cuh`` 的 ``__CUDA_ARCH__ >= 900`` STSM 写回分支，dense / varlen /
  paged prefill 与 FP8 paged prefill 共用（check ``attn_*prefill*``）；
- CUTLASS Sm89 FP8 tensor-op GEMM 的全部 tile（check ``gemm_fp8_cutlass``）；
- FLA 0.5.2 与本仓库 chunk export 在 Blackwell 上的 num_warps=2 autotune 空间（check ``gdn_chunk_export``）。

用法（先 ``source /root/autodl-tmp/env.sh``）::

    uv run --with ninja python scripts/sm120_kernel_check.py            # 全部
    uv run --with ninja python scripts/sm120_kernel_check.py --list
    uv run --with ninja python scripts/sm120_kernel_check.py --only attn_paged_prefill_fp8 gdn_decode_core
"""

from __future__ import annotations

import argparse
import math
import sys
import time
import traceback
from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# ---------------------------------------------------------------- 27B 几何

HIDDEN, INTERMEDIATE = 5120, 17408
ATTN_Q_HEADS, ATTN_KV_HEADS, ATTN_HEAD_DIM = 24, 4, 256
GDN_H, GDN_HV, GDN_K, GDN_V, GDN_CONV = 16, 48, 128, 128, 4
GDN_KEY_DIM = GDN_H * GDN_K
GDN_CONV_DIM = 2 * GDN_KEY_DIM + GDN_HV * GDN_V  # 10240
BLOCK_SIZE = 16
FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0
DTYPES = (torch.bfloat16, torch.float16)

# (名字, N, K)：27B 的 merged 投影形状，与 tests/kernels/test_fp8_gemm.py 同源。
GEMM_SHAPES_27B = (
    ("attn_q_proj", 12288, 5120),
    ("attn_o_proj", 5120, 6144),
    ("gdn_in_proj_qkvz", 16384, 5120),
    ("gdn_in_proj_ba", 96, 5120),
    ("gate_up_proj", 34816, 5120),
    ("down_proj", 5120, 17408),
    ("gdn_out_proj", 5120, 6144),
)
CUTLASS_TILES = ("m16", "m32", "wide", "vllm_n4k", "vllm_big", "vllm_n8k", "vllm_n4k_streamk")

# 9B（RTX 5090）几何：hidden 4096、intermediate 12288；full attention Q/KV heads 16/4、head_dim 256；
# GDN H/HV/K/V/conv = 16/32/128/128/4（conv_dim 8192）。q_proj 带输出门所以 N 翻倍，k/v 各 1024。
GEOMETRIES = {
    "27b": dict(HIDDEN=5120, INTERMEDIATE=17408, ATTN_Q_HEADS=24, ATTN_KV_HEADS=4, GDN_HV=48,
                GEMM_SHAPES_27B=GEMM_SHAPES_27B),
    "9b": dict(HIDDEN=4096, INTERMEDIATE=12288, ATTN_Q_HEADS=16, ATTN_KV_HEADS=4, GDN_HV=32,
               GEMM_SHAPES_27B=(
                   ("attn_q_proj", 8192, 4096),
                   ("attn_kv_proj", 1024, 4096),
                   ("attn_o_proj", 4096, 4096),
                   ("gdn_in_proj_qkvz", 12288, 4096),
                   ("gdn_in_proj_ba", 64, 4096),
                   ("gate_up_proj", 24576, 4096),
                   ("down_proj", 4096, 12288),
                   ("gdn_out_proj", 4096, 4096),
               )),
}


def use_geometry(name: str) -> None:
    """改写模块级几何常量；各检查在调用时才读这些名字，因此必须在跑检查前调用。"""
    globals().update(GEOMETRIES[name])
    global GDN_KEY_DIM, GDN_CONV_DIM
    GDN_KEY_DIM = GDN_H * GDN_K
    GDN_CONV_DIM = 2 * GDN_KEY_DIM + GDN_HV * GDN_V


class CheckFailure(AssertionError):
    pass


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise CheckFailure(message)


def max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.float() - b.float()).abs().max().item()


def sqnr_db(got: torch.Tensor, ref: torch.Tensor) -> float:
    signal = ref.double().pow(2).sum()
    noise = (got.double() - ref.double()).pow(2).sum()
    return float("inf") if noise == 0 else float(10.0 * torch.log10(signal / noise))


def fp8_grid_steps(got: torch.Tensor, exp: torch.Tensor) -> torch.Tensor:
    """两组有限 FP8 值在 E4M3 网格上的步数差，0 表示逐位相等。"""
    codes = torch.arange(256, dtype=torch.uint8)
    values = codes.view(FP8).double()
    grid = torch.unique(values[torch.isfinite(values)]).to(got.device)
    got_rank = torch.searchsorted(grid, got.reshape(-1).double().contiguous())
    exp_rank = torch.searchsorted(grid, exp.reshape(-1).double().contiguous())
    return (got_rank - exp_rank).abs().reshape(got.shape)


def assert_fp8_quant(q, scale, q_ref, scale_ref, *, scale_rtol: float, tag: str) -> str:
    """per-token FP8 producer 的三层判据：scale 相对误差、payload 网格步数、NaN 位置。"""
    expect(q.shape == q_ref.shape and q.dtype == FP8, f"{tag} q shape/dtype {tuple(q.shape)} {q.dtype}")
    expect(scale.shape == scale_ref.shape and scale.dtype == torch.float32, f"{tag} scale shape/dtype")
    denom = scale_ref.abs().clamp_min(torch.finfo(torch.float32).tiny)
    scale_rel = ((scale - scale_ref).abs() / denom).max().item()
    expect(scale_rel <= scale_rtol, f"{tag} scale 相对误差 {scale_rel:.3e} > {scale_rtol:.1e}")
    qf, rf = q.float(), q_ref.float()
    expect(torch.equal(qf.isnan(), rf.isnan()), f"{tag} NaN 位置不一致")
    finite = ~rf.isnan()
    steps = int(fp8_grid_steps(qf[finite], rf[finite]).max()) if finite.any() else 0
    expect(steps <= 1, f"{tag} FP8 网格步数差 {steps} > 1")
    return f"scale_rel={scale_rel:.1e} steps={steps}"


def cu_seqlens(lengths: list[int]) -> torch.Tensor:
    values = [0]
    for length in lengths:
        values.append(values[-1] + length)
    return torch.tensor(values, dtype=torch.int32, device="cuda")


def attn_tol(dtype: torch.dtype) -> float:
    # 与 tests/kernels/test_mini_flash_attention_cuda_head_dim.py 同一判据。
    return 1e-2 if dtype == torch.float16 else 5e-2


# ---------------------------------------------------------------- attention


def check_attn_varlen_prefill() -> list[str]:
    """新鲜 prefill（dense varlen 与 paged）：CuTe MMA + STSM 写回，head_dim 256 的 96 KB smem 档。"""
    from operators.attention.cuda import flash_attn_func_cuda, flash_attn_varlen_func_cuda
    from operators.attention.pytorch import dense_attention_ref, paged_attention_ref, varlen_attention_ref

    notes = []
    for dtype in DTYPES:
        torch.manual_seed(1)
        q = torch.randn(2, 77, ATTN_Q_HEADS, ATTN_HEAD_DIM, dtype=dtype, device="cuda")
        k = torch.randn(2, 77, ATTN_KV_HEADS, ATTN_HEAD_DIM, dtype=dtype, device="cuda")
        v = torch.randn_like(k)
        for causal in (False, True):
            err = max_abs(flash_attn_func_cuda(q, k, v, causal=causal), dense_attention_ref(q, k, v, causal=causal))
            expect(err < attn_tol(dtype), f"dense {dtype} causal={causal} err={err:.3e}")

        lengths = [1, 17, 64, 65, 300, 1024]
        q = torch.randn(sum(lengths), ATTN_Q_HEADS, ATTN_HEAD_DIM, dtype=dtype, device="cuda")
        k = torch.randn(sum(lengths), ATTN_KV_HEADS, ATTN_HEAD_DIM, dtype=dtype, device="cuda")
        v = torch.randn_like(k)
        cu = cu_seqlens(lengths)
        actual = flash_attn_varlen_func_cuda(q, k, v, cu, cu, max(lengths), max(lengths), causal=True)
        expect(bool(torch.isfinite(actual).all()), f"varlen {dtype} 输出非有限")
        err = max_abs(actual, varlen_attention_ref(q, k, v, cu, cu))
        expect(err < attn_tol(dtype), f"varlen {dtype} err={err:.3e}")
        notes.append(f"{str(dtype)[6:]} varlen err={err:.1e}")

        specs = [(0, 5), (BLOCK_SIZE, 17), (4 * BLOCK_SIZE, 70), (32 * BLOCK_SIZE, 129)]  # (cached, new)
        context = [c + n for c, n in specs]
        query = [n for _, n in specs]
        num_blocks = 96
        k_cache = torch.randn(num_blocks, BLOCK_SIZE, ATTN_KV_HEADS, ATTN_HEAD_DIM, dtype=dtype, device="cuda")
        v_cache = torch.randn_like(k_cache)
        table = scrambled_table(context, num_blocks)
        q = torch.randn(sum(query), ATTN_Q_HEADS, ATTN_HEAD_DIM, dtype=dtype, device="cuda")
        cu_q, cu_k = cu_seqlens(query), cu_seqlens(context)
        actual = flash_attn_varlen_func_cuda(
            q, k_cache, v_cache, cu_q, cu_k, max(query), max(context), causal=True, block_table=table
        )
        err = max_abs(actual, paged_attention_ref(q, k_cache, v_cache, table, cu_q, cu_k))
        expect(err < attn_tol(dtype), f"paged prefill {dtype} err={err:.3e}")
        notes.append(f"{str(dtype)[6:]} paged err={err:.1e}")
    return notes


def scrambled_table(context_lens: list[int], num_blocks: int) -> torch.Tensor:
    per_row = [(n + BLOCK_SIZE - 1) // BLOCK_SIZE for n in context_lens]
    assert sum(per_row) <= num_blocks
    permutation = torch.randperm(num_blocks).tolist()
    rows, cursor = [], 0
    for used in per_row:
        rows.append(permutation[cursor : cursor + used] + [-1] * (max(per_row) - used))
        cursor += used
    return torch.tensor(rows, dtype=torch.int32, device="cuda")


def quantized_paged_case(payload_dtype, dtype, context_lens, query_lens, *, seed: int):
    """乱序块表 + 刻意注入的零 / 小常数 / ±2048 outlier；oracle 用 FP32 反量化后的 KV。"""
    from operators.attention.pytorch import varlen_attention_ref
    from operators.kv.pytorch import quantize_symmetric_fp8, quantize_symmetric_int8

    max_blocks = max((n + BLOCK_SIZE - 1) // BLOCK_SIZE for n in context_lens)
    num_blocks = len(context_lens) * max_blocks + 3
    torch.manual_seed(seed)
    table = torch.randperm(num_blocks, dtype=torch.int32)[: len(context_lens) * max_blocks]
    table = table.reshape(len(context_lens), max_blocks).cuda()
    for row, n in enumerate(context_lens):
        table[row, (n + BLOCK_SIZE - 1) // BLOCK_SIZE :] = -1
    fp_k = torch.randn(num_blocks, BLOCK_SIZE, ATTN_KV_HEADS, ATTN_HEAD_DIM, device="cuda", dtype=dtype)
    fp_v = torch.randn_like(fp_k)
    fp_k[table[0, 0], 0, 0].zero_()
    fp_v[table[0, 0], 0, 0].zero_()
    fp_k[table[-1, 1], 0, 0, 0] = 2048
    fp_v[table[-1, 1], 0, 0, 0] = -2048
    quantize = quantize_symmetric_int8 if payload_dtype == torch.int8 else quantize_symmetric_fp8
    kc, ks = quantize(fp_k)
    vc, vs = quantize(fp_v)
    q = torch.randn(sum(query_lens), ATTN_Q_HEADS, ATTN_HEAD_DIM, dtype=dtype, device="cuda")
    cu_q, cu_k = cu_seqlens(query_lens), cu_seqlens(context_lens)
    keys, values = [], []
    for row, n in enumerate(context_lens):
        physical = table[row, : (n + BLOCK_SIZE - 1) // BLOCK_SIZE].long()
        keys.append(
            kc[physical].reshape(-1, ATTN_KV_HEADS, ATTN_HEAD_DIM)[:n].float()
            * ks[physical].reshape(-1, ATTN_KV_HEADS)[:n, :, None]
        )
        values.append(
            vc[physical].reshape(-1, ATTN_KV_HEADS, ATTN_HEAD_DIM)[:n].float()
            * vs[physical].reshape(-1, ATTN_KV_HEADS)[:n, :, None]
        )
    expected = varlen_attention_ref(q, torch.cat(keys), torch.cat(values), cu_q, cu_k)
    return q, kc, vc, ks, vs, table, cu_q, cu_k, expected


def check_attn_paged_prefill_fp8() -> list[str]:
    """prefix hit / chunked prefill 读 8-bit KV：与 FP32 oracle 对拍，STSM 写回与新鲜 prefill 共用。"""
    from operators.attention.cuda import paged_prefill_quantized_cuda

    notes = []
    cases = [([1, 16, 17, 65], [1, 3, 4, 6]), ([255, 256, 257], [5, 6, 7]), ([2048, 700], [512, 64])]
    for payload in (FP8, torch.int8):
        for dtype in DTYPES:
            # 容差同 tests/kernels/test_paged_prefill_quantized_cuda.py：rtol 管 ±2048 outlier 行。
            tol = {"rtol": 5e-3, "atol": 1e-2} if dtype == torch.float16 else {"rtol": 2e-2, "atol": 5e-2}
            for i, (context, query) in enumerate(cases):
                q, kc, vc, ks, vs, table, cu_q, cu_k, expected = quantized_paged_case(
                    payload, dtype, context, query, seed=521 + i
                )
                actual = paged_prefill_quantized_cuda(q, kc, vc, ks, vs, table, cu_q, cu_k)
                expect(bool(torch.isfinite(actual).all()), f"{payload}/{dtype} case{i} 输出非有限")
                try:
                    torch.testing.assert_close(actual, expected, **tol)
                except AssertionError as error:
                    raise CheckFailure(f"{payload}/{dtype} case{i}: {error}") from None
        notes.append(f"{str(payload)[6:]} ok")
    return notes


def check_attn_paged_prefill_fp8_flash() -> list[str]:
    """quantized_prefill_backend='flash_attn'：8-bit 页反量化成 256-token 页后走 flash-attn，与 oracle 同容差。"""
    from types import SimpleNamespace

    from myvllm.engine.kv.backend import paged_prefill_quantized_flash

    notes = []
    # 第三组 block table 宽 128 列，其余不是 16 的倍数，覆盖补齐列。
    cases = [([1, 16, 17, 65], [1, 3, 4, 6]), ([255, 256, 257], [5, 6, 7]), ([2048, 700], [512, 64])]
    for payload in (FP8, torch.int8):
        dtype = torch.bfloat16
        tol = {"rtol": 2e-2, "atol": 5e-2}
        for i, (context, query) in enumerate(cases):
            q, kc, vc, ks, vs, table, cu_q, cu_k, expected = quantized_paged_case(
                payload, dtype, context, query, seed=521 + i
            )
            storage = SimpleNamespace(k_cache=kc, v_cache=vc, k_scale_cache=ks, v_scale_cache=vs)
            metadata = SimpleNamespace(
                block_tables=table,
                cu_seqlens_q=cu_q,
                cu_seqlens_k=cu_k,
                max_seqlen_q=max(query),
                max_seqlen_k=max(context),
            )
            actual = paged_prefill_quantized_flash(q, storage, metadata, ATTN_HEAD_DIM**-0.5)
            expect(bool(torch.isfinite(actual).all()), f"{payload} case{i} 输出非有限")
            try:
                torch.testing.assert_close(actual, expected.to(actual.dtype), **tol)
            except AssertionError as error:
                raise CheckFailure(f"{payload} case{i}: {error}") from None
        notes.append(f"{str(payload)[6:]} ok")
    return notes


def check_attn_paged_decode_fp8() -> list[str]:
    """FP8 paged decode：单核、显式 split-K 与 auto 启发式（sm_120 走通用 residency 路由）三条路径。"""
    from operators.attention.cuda import paged_decode_quantized_fp8_cuda, paged_decode_quantized_fp8_cuda_auto
    from operators.attention.pytorch import decode_attention_ref
    from operators.kv.pytorch import quantize_symmetric_fp8

    notes = []
    for dtype in DTYPES:
        tol = 1.2e-2 if dtype == torch.float16 else 5e-2
        for lengths in ([17, 33], [1, 512, 4097], [1, 15, 16, 17, 64, 65, 2048, 8192]):
            max_blocks = max((n + BLOCK_SIZE - 1) // BLOCK_SIZE for n in lengths)
            total = len(lengths) * max_blocks + 5
            torch.manual_seed(sum(lengths))
            fp_k = torch.randn(total, BLOCK_SIZE, ATTN_KV_HEADS, ATTN_HEAD_DIM, dtype=dtype, device="cuda")
            fp_v = torch.randn_like(fp_k)
            kc, ks = quantize_symmetric_fp8(fp_k)
            vc, vs = quantize_symmetric_fp8(fp_v)
            table = torch.randperm(total, device="cuda", dtype=torch.int32)[: len(lengths) * max_blocks]
            table = table.reshape(len(lengths), max_blocks).contiguous()
            q = torch.randn(len(lengths), ATTN_Q_HEADS, ATTN_HEAD_DIM, dtype=dtype, device="cuda")
            ctx = torch.tensor(lengths, dtype=torch.int32, device="cuda")
            rows = []
            for row, n in enumerate(lengths):
                physical = table[row, : (n + BLOCK_SIZE - 1) // BLOCK_SIZE].long()
                key = (
                    kc[physical].reshape(-1, ATTN_KV_HEADS, ATTN_HEAD_DIM)[:n].float()
                    * ks[physical].reshape(-1, ATTN_KV_HEADS)[:n, :, None]
                ).to(dtype)
                value = (
                    vc[physical].reshape(-1, ATTN_KV_HEADS, ATTN_HEAD_DIM)[:n].float()
                    * vs[physical].reshape(-1, ATTN_KV_HEADS)[:n, :, None]
                ).to(dtype)
                rows.append(decode_attention_ref(q[row : row + 1].unsqueeze(1), key[None], value[None]).squeeze(1))
            expected = torch.cat(rows)
            outputs = {
                "single": paged_decode_quantized_fp8_cuda(q, kc, vc, ks, vs, table, ctx),
                "split4": paged_decode_quantized_fp8_cuda_auto(
                    q, kc, vc, ks, vs, table, ctx, max_context_len=max(lengths), num_splits=4
                ),
                "auto": paged_decode_quantized_fp8_cuda_auto(
                    q, kc, vc, ks, vs, table, ctx, max_context_len=max(lengths)
                ),
            }
            for name, actual in outputs.items():
                expect(bool(torch.isfinite(actual).all()), f"{name} {dtype} {lengths} 输出非有限")
                err = max_abs(actual, expected)
                expect(err < tol, f"{name} {dtype} lens={lengths} err={err:.3e} >= {tol}")
        notes.append(f"{str(dtype)[6:]} ok")
    return notes


def check_kv_store_fp8() -> list[str]:
    """融合 FP8 KV 写入（head_dim 256 走 warp 向量核）：scale 相对 1e-5，payload 至多 1 ULP 且不一致率 ≤1%。"""
    from operators.kv.cuda import store_fp8
    from operators.kv.pytorch import scatter_fp8_reference

    def ordered(payload):
        bits = payload.view(torch.uint8).to(torch.int16)
        magnitude = bits & 0x7F
        return torch.where((bits & 0x80) != 0, 0x80 - magnitude, 0x80 + magnitude)

    notes = []
    for dtype in DTYPES:
        torch.manual_seed(211)
        tokens = 300
        key = (torch.randn(tokens, ATTN_KV_HEADS, ATTN_HEAD_DIM, dtype=dtype, device="cuda") * 100).to(dtype)
        value = (torch.randn_like(key) * 100).to(dtype)
        num_blocks = 32
        slots = torch.randperm(num_blocks * BLOCK_SIZE, device="cuda")[:tokens].to(torch.int32)
        slots[::37] = -1
        shape = (num_blocks, BLOCK_SIZE, ATTN_KV_HEADS, ATTN_HEAD_DIM)
        actual = (
            torch.full(shape, 13.0, device="cuda").to(FP8),
            torch.full(shape, -17.0, device="cuda").to(FP8),
            torch.full(shape[:3], -2.0, device="cuda"),
            torch.full(shape[:3], 3.0, device="cuda"),
        )
        expected = tuple(t.clone() for t in actual)
        scatter_fp8_reference(key, value, slots, *expected)
        store_fp8(key, value, slots, *actual)
        for cache, ref_cache, scales, ref_scales in (
            (actual[0], expected[0], actual[2], expected[2]),
            (actual[1], expected[1], actual[3], expected[3]),
        ):
            torch.testing.assert_close(scales, ref_scales, rtol=1e-5, atol=0.0)
            ulp = (ordered(cache) - ordered(ref_cache)).abs().max().item()
            mismatch = (cache.view(torch.uint8) != ref_cache.view(torch.uint8)).float().mean().item()
            expect(ulp <= 1 and mismatch <= 0.01, f"{dtype} FP8 payload ulp={ulp} mismatch={mismatch:.4%}")
        notes.append(f"{str(dtype)[6:]} ok")
    return notes


# ---------------------------------------------------------------- GEMM / producers


def check_gemm_fp8_cutlass() -> list[str]:
    """CUTLASS Sm89 FP8 GEMM：27B 全部投影形状 × 生产分档，外加每个显式 tile 一次（覆盖全部模板实例）。"""
    from operators.gemm.fp8.cutlass import fp8_gemm, select_tile
    from operators.gemm.fp8.pytorch import reference_fp8_gemm

    def operands(m, n, k):
        torch.manual_seed(0)
        a = (torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 2.0).to(FP8)
        b = (torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 2.0).to(FP8)
        a_scale = torch.rand(m, device="cuda") * 0.02 + 1e-3
        b_scale = torch.rand(n, device="cuda") * 0.02 + 1e-3
        return a, b, a_scale, b_scale

    def verify(out, ref, tag):
        sqnr = sqnr_db(out.float(), ref.float())
        expect(sqnr >= 20.0, f"{tag} SQNR {sqnr:.1f} dB < 20")
        try:
            torch.testing.assert_close(out.float(), ref.float(), atol=0.5, rtol=0.15)
        except AssertionError as error:
            raise CheckFailure(f"{tag}: {error}") from None
        return sqnr

    worst = float("inf")
    used = set()
    for m in (1, 8, 64, 512, 2048):
        for name, n, k in GEMM_SHAPES_27B:
            a, b, sa, sb = operands(m, n, k)
            ref = reference_fp8_gemm(a, b, sa, sb)
            used.add(select_tile(m, n, k))
            worst = min(worst, verify(fp8_gemm(a, b, sa, sb), ref, f"auto M={m} {name}"))
    for out_dtype in (torch.bfloat16, torch.float16):
        a, b, sa, sb = operands(256, 5120, 6144)
        ref = reference_fp8_gemm(a, b, sa, sb, out_dtype=out_dtype)
        for tile in CUTLASS_TILES:
            worst = min(worst, verify(fp8_gemm(a, b, sa, sb, out_dtype=out_dtype, tile=tile), ref, f"tile={tile}"))
    return [f"auto tiles={sorted(used)}", f"min SQNR={worst:.1f} dB"]


def check_quant_producers_fp8() -> list[str]:
    """RMSNorm(+residual, 1-centered)/SiLU·Mul/attention gate/per-token 的 CUDA FP8 producer。"""
    from operators.quant import cuda as qc
    from operators.quant.pytorch import (
        fp8_quant_per_token_reference,
        rmsnorm_quantized_fp8_ref,
        silu_and_mul_quantized_fp8_ref,
    )

    notes = []
    for dtype in DTYPES:
        for m in (1, 33, 512):
            torch.manual_seed(m)
            x = (torch.randn(m, HIDDEN, device="cuda") * 2.0).to(dtype)
            w = (torch.randn(HIDDEN, device="cuda") * 0.1).to(dtype)
            res = (torch.randn(m, HIDDEN, device="cuda") * 2.0).to(dtype)
            q, s, r = qc.rmsnorm_quantized_fp8(x, w, 1e-6, res, weight_offset=1.0)
            q_ref, s_ref, r_ref = rmsnorm_quantized_fp8_ref(x, w, 1e-6, res, weight_offset=1.0)
            torch.testing.assert_close(r, r_ref)
            # RMSNorm / SiLU·Mul 的输出在 kernel 内生成，与 oracle 的归约顺序独立，absmax 可差一个 BF16 ULP。
            assert_fp8_quant(q, s, q_ref, s_ref, scale_rtol=8e-3, tag=f"rmsnorm {dtype} M={m}")

            x = (torch.randn(m, 2 * INTERMEDIATE, device="cuda") * 2.0).to(dtype)
            q, s = qc.silu_and_mul_quantized_fp8(x)
            q_ref, s_ref = silu_and_mul_quantized_fp8_ref(x)
            assert_fp8_quant(q, s, q_ref, s_ref, scale_rtol=8e-3, tag=f"silu_mul {dtype} M={m}")

            x = (torch.randn(m, GDN_HV * GDN_V, device="cuda") * 2.0).to(dtype)
            q, s = qc.fp8_quant_per_token(x)
            q_ref, s_ref = fp8_quant_per_token_reference(x)
            assert_fp8_quant(q, s, q_ref, s_ref, scale_rtol=1e-6, tag=f"per_token {dtype} M={m}")

            # attention gate：x 与 gate 都是带 padding 的 strided 视图，与 Q/G split 的真实 stride 同构。
            x = torch.randn(m * 2, ATTN_Q_HEADS, ATTN_HEAD_DIM + 1, device="cuda", dtype=dtype)[::2, :, 1:]
            gate = torch.randn(m * 2, ATTN_Q_HEADS, ATTN_HEAD_DIM * 2, device="cuda", dtype=dtype)[
                ::2, :, ATTN_HEAD_DIM:
            ]
            q, s = qc.attention_gate_quantized_fp8(x, gate)
            y = (x * torch.sigmoid(gate)).float()
            amax = torch.where(y.isnan(), 0.0, y.abs()).flatten(1).amax(-1)
            s_ref = torch.where(amax == 0, 1.0, amax / FP8_MAX)
            q_ref = (y / s_ref[:, None, None]).clamp(-FP8_MAX, FP8_MAX).to(FP8)
            assert_fp8_quant(q, s, q_ref, s_ref, scale_rtol=1e-6, tag=f"attn_gate {dtype} M={m}")
        notes.append(f"{str(dtype)[6:]} ok")
    return notes


# ---------------------------------------------------------------- GDN


def check_gdn_gated_rmsnorm_fp8() -> list[str]:
    """GDN Gated RMSNorm + per-token FP8（prefill 路径的 producer），HV=48。"""
    from operators.recurrent.gdn.cuda import gated_rmsnorm_quantized_fp8
    from operators.recurrent.gdn.pytorch import gated_rmsnorm_quantized_fp8_ref

    for dtype in DTYPES:
        for m in (1, 17, 512):
            torch.manual_seed(m)
            shape = (m, GDN_HV, GDN_V)
            x = (torch.randn(shape, device="cuda") * 2).to(dtype)
            gate = (torch.randn(shape, device="cuda") * 2).to(dtype)
            weight = (torch.randn(GDN_V, device="cuda") * 0.5 + 1).to(dtype)
            q, s = gated_rmsnorm_quantized_fp8(x, gate, weight, 1e-6)
            q_ref, s_ref = gated_rmsnorm_quantized_fp8_ref(x, gate, weight, 1e-6)
            # CTA 归约与 PyTorch 归约顺序独立，absmax 可差一个 BF16 ULP（1/128）。
            assert_fp8_quant(q, s.reshape(-1), q_ref, s_ref.reshape(-1), scale_rtol=8e-3, tag=f"{dtype} M={m}")
    return ["ok"]


def check_gdn_conv_update() -> list[str]:
    """decode frontend 的 causal conv（packed 原地版与拆分版）：state 逐位、输出对照独立 FP32 oracle。"""
    from operators.recurrent.gdn.cuda import causal_conv_update_packed, causal_conv_update_qkv

    def bf16_steps(got, exp):
        def key(t):
            bits = t.contiguous().view(torch.int16).to(torch.int32)
            return torch.where(bits < 0, -(bits & 0x7FFF), bits)

        return (key(got) - key(exp)).abs()

    worst = 0
    for batch in (1, 3, 16, 64):
        g = torch.Generator(device="cuda").manual_seed(batch)
        projected = torch.randn(batch, GDN_CONV_DIM, generator=g, device="cuda").to(torch.bfloat16)
        pool = torch.randn(128, GDN_CONV_DIM, GDN_CONV, generator=g, device="cuda").to(torch.bfloat16)
        weight = (torch.randn(GDN_CONV_DIM, GDN_CONV, generator=g, device="cuda") * 0.5).to(torch.bfloat16)
        slots = torch.randperm(128, generator=g, device="cuda")[:batch].to(torch.int64)

        history = pool.index_select(0, slots).float()
        acc = torch.zeros(batch, GDN_CONV_DIM, device="cuda")
        for tap in range(GDN_CONV - 1):
            acc = acc + history[:, :, tap + 1] * weight[:, tap].float()
        acc = acc + projected.float() * weight[:, GDN_CONV - 1].float()
        out_ref = F.silu(acc.to(torch.bfloat16).float()).to(torch.bfloat16)
        state_ref = pool.clone()
        state_ref[slots] = torch.cat((pool[slots][:, :, 1:], projected.unsqueeze(-1)), dim=-1)

        pool_split = pool.clone()
        q, k, v = causal_conv_update_qkv(
            projected.clone(), pool_split, weight, slots, num_key_heads=GDN_H, head_dim=GDN_K
        )
        packed = projected.clone()
        causal_conv_update_packed(packed, pool, weight, slots)
        expect(torch.equal(pool, state_ref) and torch.equal(pool_split, state_ref), f"B={batch} conv state 不逐位一致")
        split = torch.cat((q.reshape(batch, -1), k.reshape(batch, -1), v.reshape(batch, -1)), dim=-1)
        expect(torch.equal(packed, split), f"B={batch} packed 与拆分版输出不逐位一致")
        steps = int(bf16_steps(packed, out_ref).max())
        worst = max(worst, steps)
        # SiLU 的 exp/rcp 与 PyTorch 实现独立，允许相邻一格 BF16。
        expect(steps <= 1, f"B={batch} conv 输出与 oracle 差 {steps} 个 BF16 网格")
    return [f"max bf16 steps={worst}"]


# 冻结容差来自 tests/helpers/gdn_decode_core_oracle.py（calibration 观测最大值 × 4）。
GDN_STATE_ABS, GDN_STATE_REL = 1.3113021850585938e-06, 0.0004953471943736076
GDN_OUT_ABS, GDN_OUT_REL, GDN_REL_FLOOR = 0.0009765625, 0.03125, 1e-3


def gdn_decode_inputs(batch: int, capacity: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    mixed = torch.randn(batch, GDN_CONV_DIM, generator=g, device="cuda")
    a = torch.randn(batch, GDN_HV, generator=g, device="cuda")
    b = torch.randn(batch, GDN_HV, generator=g, device="cuda")
    A_log = torch.randn(GDN_HV, generator=g, device="cuda")
    dt_bias = torch.randn(GDN_HV, generator=g, device="cuda")
    pool = torch.randn(capacity, GDN_HV, GDN_K, GDN_V, generator=g, device="cuda") * 0.1
    slots = torch.randperm(capacity, generator=g, device="cuda")[:batch].to(torch.int64)
    return (
        mixed.to(torch.bfloat16),
        a.to(torch.bfloat16),
        b.to(torch.bfloat16),
        A_log,
        dt_bias.to(torch.bfloat16),
        pool,
        slots,
    )


def check_gdn_decode_core() -> list[str]:
    """GDN decode core（Raw 与 GatedNorm epilogue）HV=48：FP64 oracle 冻结容差、未选 slot 不变、零 spill。"""
    from operators.recurrent.gdn.cuda import (
        gdn_decode_core_gated_norm_kernel_attributes,
        gdn_decode_core_gated_norm_packed,
        gdn_decode_core_kernel_attributes,
        gdn_decode_core_packed,
    )
    from operators.recurrent.gdn.pytorch import gdn_decode_core_ref

    notes = []
    for label, attributes in (
        ("raw", gdn_decode_core_kernel_attributes()),
        ("gated_norm", gdn_decode_core_gated_norm_kernel_attributes()),
    ):
        expect(attributes["local_size_bytes"] == 0, f"{label} kernel 在 sm_120 上出现 spill: {attributes}")
        notes.append(f"{label} regs={attributes['num_regs']}")
        if attributes["num_regs"] > 128:
            notes.append(f"WARN {label} regs>128，2 CTA/SM 的并发假设不成立（仅性能）")

    worst = dict.fromkeys(("state_abs", "state_rel", "out_abs", "out_rel"), 0.0)

    def compare(out, rows, out_ref, rows_ref, tag):
        sd = (rows.float() - rows_ref).abs()
        od = (out.float() - out_ref.float()).abs()
        metrics = {
            "state_abs": float(sd.max()),
            "state_rel": float((sd / rows_ref.abs().clamp_min(GDN_REL_FLOOR)).max()),
            "out_abs": float(od.max()),
            "out_rel": float((od / out_ref.float().abs().clamp_min(GDN_REL_FLOOR)).max()),
        }
        limits = {
            "state_abs": GDN_STATE_ABS,
            "state_rel": GDN_STATE_REL,
            "out_abs": GDN_OUT_ABS,
            "out_rel": GDN_OUT_REL,
        }
        for key, value in metrics.items():
            worst[key] = max(worst[key], value)
            expect(value <= limits[key], f"{tag} {key}={value:.3e} > {limits[key]:.3e}")

    for batch in (1, 8, 64, 128):
        mixed, a, b, A_log, dt_bias, pool, slots = gdn_decode_inputs(batch, 160, seed=batch)
        before = pool.clone()
        out_ref, rows_ref = gdn_decode_core_ref(mixed, a, b, A_log, dt_bias, pool, slots)
        out = gdn_decode_core_packed(mixed, torch.cat([b, a], -1).contiguous(), A_log, dt_bias, pool, slots)
        torch.cuda.synchronize()
        expect(out.shape == (batch, GDN_HV, GDN_V), f"输出形状 {tuple(out.shape)}")
        compare(out, pool.index_select(0, slots), out_ref, rows_ref, f"raw B={batch}")
        untouched = torch.ones(160, dtype=torch.bool, device="cuda")
        untouched[slots] = False
        expect(torch.equal(pool[untouched], before[untouched]), f"B={batch} 未选 slot 被改写")

    # 64 步连续解码 + 每步换 slot，检查状态误差不累积。
    mixed, a, b, A_log, dt_bias, pool, slots = gdn_decode_inputs(8, 32, seed=11)
    generator = torch.Generator(device="cuda").manual_seed(11)
    for step in range(64):
        out_ref, rows_ref = gdn_decode_core_ref(mixed, a, b, A_log, dt_bias, pool, slots)
        out = gdn_decode_core_packed(mixed, torch.cat([b, a], -1).contiguous(), A_log, dt_bias, pool, slots)
        compare(out, pool.index_select(0, slots), out_ref, rows_ref, f"step={step}")
        slots = torch.randperm(32, generator=generator, device="cuda")[:8].to(torch.int64)
        mixed = torch.randn(mixed.shape, generator=generator, device="cuda").to(torch.bfloat16)

    # GatedNorm epilogue：state 与 Raw 逐位一致，输出复现「Raw 落 BF16 → 模型 norm/gate」。
    # kernel 的 warp 归约与 torch mean 求和顺序不同，inv_rms 可差 1 个 FP32 ulp，偶尔把 normalized
    # 推过 BF16 舍入边界：PRO 6000 实测 B=64 下 10 组 gate/weight 种子有 9 组各有 1/393216 个元素
    # 差 1–2 ulp。本地门禁只到 B=16 故保持逐位；B=64 只限定 ≤2 ulp 且不一致率 ≤1e-5。
    generator = torch.Generator(device="cuda").manual_seed(900)
    for batch in (1, 16, 64):
        mixed, a, b, A_log, dt_bias, pool, slots = gdn_decode_inputs(batch, 96, seed=900 + batch)
        ba = torch.cat([b, a], -1).contiguous()
        gate_owner = torch.randn(batch, GDN_HV * GDN_V + 17, device="cuda", generator=generator).to(torch.bfloat16)
        output_gate = gate_owner[:, : GDN_HV * GDN_V].view(batch, GDN_HV, GDN_V)
        weight = torch.randn(GDN_V, device="cuda", generator=generator).to(torch.bfloat16)
        pool_raw = pool.clone()
        raw = gdn_decode_core_packed(mixed, ba, A_log, dt_bias, pool_raw, slots)
        normalized = raw.float() * torch.rsqrt(raw.float().pow(2).mean(-1, keepdim=True) + 1e-6)
        expected = ((weight * normalized.to(raw.dtype)) * F.silu(output_gate.float())).to(raw.dtype)
        fused = gdn_decode_core_gated_norm_packed(mixed, ba, output_gate, A_log, dt_bias, pool, slots, weight)
        torch.cuda.synchronize()
        expect(torch.equal(pool, pool_raw), f"GatedNorm B={batch} 改变了 recurrence state")
        if batch <= 16:
            expect(torch.equal(fused, expected), f"GatedNorm B={batch} 未逐位复现 BF16 数值边界")
        else:
            ulp = (fused.view(torch.int16).int() - expected.view(torch.int16).int()).abs()
            mismatched = int((ulp != 0).sum())
            expect(
                int(ulp.max()) <= 2 and mismatched <= 1e-5 * ulp.numel(),
                f"GatedNorm B={batch} {mismatched}/{ulp.numel()} 个元素不一致，最大 {int(ulp.max())} ulp",
            )
            notes.append(f"gated_norm B={batch} 不一致 {mismatched}/{ulp.numel()} 最大 {int(ulp.max())}ulp")
    notes.append(" ".join(f"{k}={v:.1e}" for k, v in worst.items()))
    return notes


def check_gdn_decode_core_int8() -> list[str]:
    """INT8 活动态 decode core：输出与新负载 / 缩放因子逐位等于「反量化 → FP32 core → 检查点量化」。

    两条路径的 FP32 运算序列相同（float(q)·scale 后乘衰减），列 absmax 与归约次序无关，所以判据是逐位
    相等而非容差；另查零 spill、未选 slot 不变、含非有限值的列收敛为 0 负载 / 1.0 缩放因子。
    """
    from operators.recurrent.gdn.cuda import (
        checkpoint_dequantize_state,
        checkpoint_quantize_state,
        gdn_decode_core_gated_norm_int8_kernel_attributes,
        gdn_decode_core_gated_norm_packed,
        gdn_decode_core_packed,
    )

    attributes = gdn_decode_core_gated_norm_int8_kernel_attributes()
    expect(attributes["local_size_bytes"] == 0, f"INT8 gated_norm kernel 在 sm_120 上出现 spill: {attributes}")
    notes = [f"int8 gated_norm regs={attributes['num_regs']}"]

    def quantize(fp32):
        q = torch.empty(fp32.shape, dtype=torch.int8, device="cuda")
        sc = torch.empty(fp32.shape[:-2] + fp32.shape[-1:], device="cuda")
        checkpoint_quantize_state(fp32.contiguous(), q, sc)
        return q, sc

    def dequantize(q, sc):
        out = torch.empty(q.shape, device="cuda")
        checkpoint_dequantize_state(q, sc, out)
        return out

    generator = torch.Generator(device="cuda").manual_seed(4242)
    for batch in (1, 8, 64):
        mixed, a, b, A_log, dt_bias, pool, slots = gdn_decode_inputs(batch, 96, seed=700 + batch)
        ba = torch.cat([b, a], -1).contiguous()
        q_pool, scale_pool = quantize(pool)
        if batch == 8:
            # int8 负载存不下 inf：把一列缩放因子置 inf，反量化得到 inf / NaN，本步重新量化后该列
            # 必须收敛为 0 负载、1.0 缩放因子。
            scale_pool[slots[0], 3, 7] = float("inf")
        gate = torch.randn(batch, GDN_HV, GDN_V, device="cuda", generator=generator).to(torch.bfloat16)
        weight = torch.randn(GDN_V, device="cuda", generator=generator).to(torch.bfloat16)

        fp32_pool = dequantize(q_pool, scale_pool)
        for gated in (False, True):
            ref_pool = fp32_pool.clone()
            q_run, scale_run = q_pool.clone(), scale_pool.clone()
            if gated:
                ref_out = gdn_decode_core_gated_norm_packed(mixed, ba, gate, A_log, dt_bias, ref_pool, slots, weight)
                out = gdn_decode_core_gated_norm_packed(
                    mixed, ba, gate, A_log, dt_bias, q_run, slots, weight, state_scale=scale_run
                )
            else:
                ref_out = gdn_decode_core_packed(mixed, ba, A_log, dt_bias, ref_pool, slots)
                out = gdn_decode_core_packed(mixed, ba, A_log, dt_bias, q_run, slots, state_scale=scale_run)
            torch.cuda.synchronize()
            tag = f"B={batch} {'gated' if gated else 'raw'}"
            try:
                torch.testing.assert_close(out, ref_out, rtol=0, atol=0, equal_nan=True)
            except AssertionError as error:
                raise CheckFailure(f"{tag} 输出与 FP32 core 不逐位一致: {error}") from None
            ref_q, ref_scale = quantize(ref_pool.index_select(0, slots))
            expect(torch.equal(q_run.index_select(0, slots), ref_q), f"{tag} 新负载不逐位一致")
            expect(torch.equal(scale_run.index_select(0, slots), ref_scale), f"{tag} 新缩放因子不逐位一致")
            untouched = torch.ones(96, dtype=torch.bool, device="cuda")
            untouched[slots] = False
            expect(torch.equal(q_run[untouched], q_pool[untouched]), f"{tag} 未选 slot 负载被改写")
            expect(torch.equal(scale_run[untouched], scale_pool[untouched]), f"{tag} 未选 slot 缩放因子被改写")
            if batch == 8:
                expect(bool((q_run[slots[0], 3, :, 7] == 0).all()), f"{tag} 非有限列负载未收敛为 0")
                expect(float(scale_run[slots[0], 3, 7]) == 1.0, f"{tag} 非有限列缩放因子未收敛为 1.0")
    notes.append("bitwise vs dequant→fp32 core→quantize")
    return notes


def check_gdn_checkpoint_quant() -> list[str]:
    """GDN 状态快照 INT8 量化 / 反量化：层维带步长的 ``[:, slot]`` 视图，与 oracle 逐位一致。"""
    from operators.recurrent.gdn.cuda import checkpoint_dequantize_state, checkpoint_quantize_state
    from operators.recurrent.gdn.pytorch import dequantize_state_ref, quantize_state_ref

    layers, slots = 6, 3
    torch.manual_seed(7)
    pool = torch.randn(layers, slots, GDN_HV, GDN_K, GDN_V, device="cuda") * torch.logspace(-4, 2, GDN_V, device="cuda")
    pool[0, 1, 0, :, 0] = 0.0  # 全 0 列：缩放因子取下限
    pool[1, 1, 2, 5, 3] = float("nan")  # 非有限列：负载 0、缩放因子 1.0
    src = pool[:, 1]
    q_ref, scale_ref = quantize_state_ref(src)
    q_pool = torch.zeros(layers, slots, GDN_HV, GDN_K, GDN_V, dtype=torch.int8, device="cuda")
    s_pool = torch.zeros(layers, slots, GDN_HV, GDN_V, device="cuda")
    checkpoint_quantize_state(src, q_pool[:, 2], s_pool[:, 2])
    torch.cuda.synchronize()
    expect(torch.equal(q_pool[:, 2], q_ref), "INT8 负载与 oracle 不逐位一致")
    expect(torch.equal(s_pool[:, 2], scale_ref), "缩放因子与 oracle 不逐位一致")
    expect(int(q_pool[:, [0, 1]].abs().sum()) == 0, "写到了目标 slot 以外")
    dst = torch.full_like(pool, -7.0)
    checkpoint_dequantize_state(q_pool[:, 2], s_pool[:, 2], dst[:, 0])
    torch.cuda.synchronize()
    expect(torch.equal(dst[:, 0], dequantize_state_ref(q_ref, scale_ref)), "反量化与 oracle 不逐位一致")
    expect(bool((dst[:, 1:] == -7.0).all()), "反量化写到了目标 slot 以外")
    return ["bitwise"]


def gdn_recurrence_fp64(q, k, v, g, beta, h0, cu, scale):
    """逐 token 的 FP64 gated delta rule（q/k 在内部做 L2 norm），返回输出、末态与每个 64 块起点的状态。"""
    repeats = GDN_HV // GDN_H
    outputs, finals, chunk_starts = [], [], []
    for n in range(len(cu) - 1):
        state = h0[n].double().clone()  # (HV, K, V)
        for t in range(int(cu[n]), int(cu[n + 1])):
            if (t - int(cu[n])) % 64 == 0:
                chunk_starts.append(state.float().clone())
            qt = q[0, t].double()
            kt = k[0, t].double()
            qt = qt / torch.sqrt((qt * qt).sum(-1, keepdim=True) + 1e-6) * scale
            kt = kt / torch.sqrt((kt * kt).sum(-1, keepdim=True) + 1e-6)
            qt = qt.repeat_interleave(repeats, 0)
            kt = kt.repeat_interleave(repeats, 0)
            state = state * torch.exp(g[0, t].double())[:, None, None]
            delta = beta[0, t].double()[:, None] * (v[0, t].double() - torch.einsum("hk,hkv->hv", kt, state))
            state = state + kt[:, :, None] * delta[:, None, :]
            outputs.append(torch.einsum("hk,hkv->hv", qt, state))
        finals.append(state)
    return torch.stack(outputs)[None], torch.stack(finals), chunk_starts


def check_gdn_chunk_export() -> list[str]:
    """prefill GDN：FLA chunk_gated_delta_rule 与本仓库 chunk export fork（Blackwell 下 num_warps=2 空间）对照 FP64 递推。"""
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    from operators.recurrent.gdn.triton.chunk_export import chunk_gated_delta_rule_with_exports

    lengths = [1, 63, 64, 65, 300]
    total = sum(lengths)
    torch.manual_seed(3)
    q = torch.randn(1, total, GDN_H, GDN_K, device="cuda").to(torch.bfloat16)
    k = torch.randn(1, total, GDN_H, GDN_K, device="cuda").to(torch.bfloat16)
    v = torch.randn(1, total, GDN_HV, GDN_V, device="cuda").to(torch.bfloat16)
    g = -F.softplus(torch.randn(1, total, GDN_HV, device="cuda")) * 0.3
    beta = torch.sigmoid(torch.randn(1, total, GDN_HV, device="cuda")).to(torch.bfloat16)
    h0 = torch.randn(len(lengths), GDN_HV, GDN_K, GDN_V, device="cuda") * 0.1
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.long, device="cuda")
    scale = GDN_K**-0.5
    o_ref, final_ref, starts_ref = gdn_recurrence_fp64(q, k, v, g, beta, h0, cu.tolist(), scale)

    def rel(a, b):
        return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-12))

    repeats = GDN_HV // GDN_H
    o_fla, final_fla = chunk_gated_delta_rule(
        q.repeat_interleave(repeats, 2),
        k.repeat_interleave(repeats, 2),
        v,
        g,
        beta,
        scale=scale,
        initial_state=h0,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu,
    )
    all_chunks = list(range(sum((n + 63) // 64 for n in lengths)))
    o_exp, final_exp, exported = chunk_gated_delta_rule_with_exports(
        q, k, v, g, beta, h0, cu, all_chunks, scale=scale, use_qk_l2norm_in_kernel=True
    )
    metrics = {
        "fla_o": rel(o_fla, o_ref),
        "fla_state": rel(final_fla, final_ref),
        "export_o": rel(o_exp, o_ref),
        "export_state": rel(final_exp, final_ref),
        "export_chunks": rel(exported, torch.stack(starts_ref)),
    }
    # BF16 输入 + 分块 FP32 累加对 FP64 逐 token 递推的整体相对误差；2e-2 足以区分 Blackwell tl.dot 竞态这类错误。
    for key, value in metrics.items():
        expect(math.isfinite(value) and value < 2e-2, f"{key} 相对误差 {value:.3e} >= 2e-2")
    expect(
        torch.equal(final_fla.float(), final_exp.float()) or rel(final_exp, final_fla) < 1e-3,
        f"export fork 末态偏离 FLA 公共入口 {rel(final_exp, final_fla):.3e}",
    )
    return [" ".join(f"{k}={v:.1e}" for k, v in metrics.items())]


# ---------------------------------------------------------------- CUDA graph


def check_decode_graph_replay() -> list[str]:
    """decode 热路径在 sm_120 上的 CUDA graph capture/replay：GDN core、FP8 paged decode、CUTLASS GEMM。"""
    from operators.attention.cuda import paged_decode_quantized_fp8_cuda_auto
    from operators.gemm.fp8.cutlass import fp8_gemm
    from operators.kv.pytorch import quantize_symmetric_fp8
    from operators.recurrent.gdn.cuda import gdn_decode_core_gated_norm_packed

    batch, context = 16, 1024
    mixed, a, b, A_log, dt_bias, pool, slots = gdn_decode_inputs(batch, 32, seed=5)
    ba = torch.cat([b, a], -1).contiguous()
    gate = torch.randn(batch, GDN_HV, GDN_V, device="cuda", dtype=torch.bfloat16)
    norm_w = torch.randn(GDN_V, device="cuda", dtype=torch.bfloat16)
    blocks = batch * context // BLOCK_SIZE
    kc, ks = quantize_symmetric_fp8(
        torch.randn(blocks, BLOCK_SIZE, ATTN_KV_HEADS, ATTN_HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    )
    vc, vs = quantize_symmetric_fp8(torch.randn_like(kc, dtype=torch.bfloat16))
    table = torch.randperm(blocks, device="cuda", dtype=torch.int32).reshape(batch, -1).contiguous()
    ctx = torch.full((batch,), context, dtype=torch.int32, device="cuda")
    q = torch.randn(batch, ATTN_Q_HEADS, ATTN_HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    wa = (torch.randn(batch, HIDDEN, device="cuda") * 2).to(FP8)
    wb = (torch.randn(2 * INTERMEDIATE, HIDDEN, device="cuda") * 2).to(FP8)
    sa, sb = torch.rand(batch, device="cuda") * 0.02, torch.rand(2 * INTERMEDIATE, device="cuda") * 0.02

    def step(state):
        core = gdn_decode_core_gated_norm_packed(mixed, ba, gate, A_log, dt_bias, state, slots, norm_w)
        attn = paged_decode_quantized_fp8_cuda_auto(q, kc, vc, ks, vs, table, ctx, max_context_len=context)
        gemm = fp8_gemm(wa, wb, sa, sb)
        return core, attn, gemm

    eager_pool = pool.clone()
    eager = step(eager_pool)
    graph_pool = pool.clone()
    step(graph_pool.clone())  # 构建 extension、跑一次 autotune/启发式，均在 capture 外
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = step(graph_pool)
    graph.replay()
    torch.cuda.synchronize()
    for name, x, y in zip(("gdn_core", "paged_decode", "gemm"), captured, eager):
        expect(torch.equal(x, y), f"{name} graph replay 与 eager 不逐位一致（max diff {max_abs(x, y):.3e}）")
    expect(torch.equal(graph_pool, eager_pool), "graph replay 后 GDN pool 与 eager 不逐位一致")
    return ["bitwise vs eager"]


CHECKS: dict[str, Callable[[], list[str]]] = {
    "attn_varlen_prefill": check_attn_varlen_prefill,
    "attn_paged_prefill_fp8": check_attn_paged_prefill_fp8,
    "attn_paged_prefill_fp8_flash": check_attn_paged_prefill_fp8_flash,
    "attn_paged_decode_fp8": check_attn_paged_decode_fp8,
    "kv_store_fp8": check_kv_store_fp8,
    "gemm_fp8_cutlass": check_gemm_fp8_cutlass,
    "quant_producers_fp8": check_quant_producers_fp8,
    "gdn_gated_rmsnorm_fp8": check_gdn_gated_rmsnorm_fp8,
    "gdn_conv_update": check_gdn_conv_update,
    "gdn_decode_core": check_gdn_decode_core,
    "gdn_decode_core_int8": check_gdn_decode_core_int8,
    "gdn_checkpoint_quant": check_gdn_checkpoint_quant,
    "gdn_chunk_export": check_gdn_chunk_export,
    "decode_graph_replay": check_decode_graph_replay,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--only", nargs="+", choices=sorted(CHECKS), help="只跑这些检查")
    parser.add_argument("--list", action="store_true", help="列出检查项后退出（不需要 GPU）")
    parser.add_argument("--any-arch", action="store_true", help="允许在 sm_120 以外的卡上运行")
    parser.add_argument("--geometry", choices=sorted(GEOMETRIES), default="27b", help="模型几何")
    args = parser.parse_args()
    use_geometry(args.geometry)
    if args.list:
        for name, fn in CHECKS.items():
            print(f"{name:24s} {(fn.__doc__ or '').strip().splitlines()[0]}")
        return 0

    if not torch.cuda.is_available():
        print("没有 CUDA 设备（AutoDL 无卡模式？）", file=sys.stderr)
        return 2
    props = torch.cuda.get_device_properties(0)
    capability = (props.major, props.minor)
    import triton

    smem_optin = getattr(props, "shared_memory_per_block_optin", "?")
    print(
        f"device={props.name} sm_{props.major}{props.minor} SMs={props.multi_processor_count} "
        f"smem_optin={smem_optin} torch={torch.__version__} cuda={torch.version.cuda} triton={triton.__version__}"
    )
    if capability != (12, 0) and not args.any_arch:
        print(f"当前是 sm_{props.major}{props.minor}，本脚本面向 sm_120；确需运行请加 --any-arch", file=sys.stderr)
        return 2

    results = []
    for name in args.only or list(CHECKS):
        start = time.perf_counter()
        try:
            notes = CHECKS[name]()
            torch.cuda.synchronize()
            status, detail = "PASS", "; ".join(notes)
        except CheckFailure as error:
            status, detail = "FAIL", str(error)
        except Exception as error:  # noqa: BLE001 — 编译失败、CUDA 错误等：记下后继续跑其余检查。
            status, detail = "ERROR", f"{type(error).__name__}: {error}"
            traceback.print_exc()
        elapsed = time.perf_counter() - start
        results.append((name, status, elapsed, detail))
        print(f"[{status:5s}] {name:24s} {elapsed:7.1f}s  {detail}", flush=True)
        if status == "ERROR" and "CUDA error" in detail:
            print("CUDA context 可能已损坏，后续检查不可信，停止。", file=sys.stderr)
            break

    failed = [r for r in results if r[1] != "PASS"]
    print(f"\n{len(results) - len(failed)}/{len(results)} PASS")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
