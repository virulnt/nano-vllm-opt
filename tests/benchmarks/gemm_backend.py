"""GEMM backend × tile 配置的冷/热 L2 微基准（INT8 与 FP8 两条 W8A8 血缘）。

decode 的真实状态是 36 层权重连续流过、L2 留不住上一层，因此默认口径是冷 L2；
`--hot-l2` 只用于与历史热 L2 数字对照，不作为验收依据。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from tests.benchmarks.timing import measure_cuda_us

# Qwen3-4B 的四个线性层真实 (N, K)。
QWEN3_4B_LINEAR_SHAPES = {
    "qkv_proj": (6144, 2560),
    "o_proj": (2560, 4096),
    "gate_up_proj": (19456, 2560),
    "down_proj": (2560, 9728),
}
# 覆盖分档边界两侧：16/32/64 是 tile 的 BM 边界。
DEFAULT_M_LADDER = (1, 8, 16, 17, 32, 33, 64, 65, 128, 512)
# 96 MB > 48 MB L2，一次刷写足以挤掉最大的 gate_up 权重（49.8 MB）。
FLUSH_BYTES = 96 * 1024 * 1024


def _make_int8_case(m: int, n: int, k: int):
    a = torch.randint(-127, 128, (m, k), dtype=torch.int8, device="cuda")
    b = torch.randint(-127, 128, (n, k), dtype=torch.int8, device="cuda")
    a_scale = torch.rand(m, dtype=torch.float32, device="cuda") * 0.02 + 1e-3
    b_scale = torch.rand(n, dtype=torch.float32, device="cuda") * 0.02 + 1e-3
    return a, b, a_scale, b_scale


def _make_fp8_case(m: int, n: int, k: int):
    a = (torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 2.0).to(torch.float8_e4m3fn)
    b = (torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 2.0).to(torch.float8_e4m3fn)
    a_scale = torch.rand(m, dtype=torch.float32, device="cuda") * 0.02 + 1e-3
    b_scale = torch.rand(n, dtype=torch.float32, device="cuda") * 0.02 + 1e-3
    return a, b, a_scale, b_scale


def _fp8_callables(tiles: tuple[str, ...]):
    from operators.quant_fp8.cutlass import fp8_gemm as cutlass_gemm
    from operators.quant_fp8.triton import fp8_gemm_triton_epilogue

    entries = {
        "triton": lambda *a: fp8_gemm_triton_epilogue(*a, out_dtype=torch.bfloat16),
        "cutlass": lambda *a: cutlass_gemm(*a, out_dtype=torch.bfloat16),
    }
    for tile in tiles:
        entries[f"cutlass:{tile}"] = lambda *a, _t=tile: cutlass_gemm(*a, out_dtype=torch.bfloat16, tile=_t)
    return entries


def _int8_callables(tiles: tuple[str, ...]):
    from operators.gemm.cutlass import int8_gemm as cutlass_gemm
    from operators.gemm.triton import int8_gemm as triton_gemm

    entries = {
        "triton": lambda *a: triton_gemm(*a, torch.float16),
        "cutlass": lambda *a: cutlass_gemm(*a, torch.float16),
    }
    for tile in tiles:
        entries[f"cutlass:{tile}"] = lambda *a, _t=tile: cutlass_gemm(*a, torch.float16, tile=_t)
    return entries


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", required=True, help="结果 JSON 输出路径")
    parser.add_argument("--hot-l2", action="store_true", help="改用热 L2 口径（仅对照历史数字）")
    parser.add_argument("--tiles", default="", help="逗号分隔的显式 tile id，空表示只测按 M 分档的默认路径")
    parser.add_argument(
        "--dtype", default="int8", choices=("int8", "fp8"), help="被测 W8A8 血缘；两条各有独立的 backend 与 tile 集合"
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=50)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("tests.benchmarks.gemm_backend 需要 CUDA 设备")

    tiles = tuple(t for t in args.tiles.split(",") if t)
    flush = 0 if args.hot_l2 else FLUSH_BYTES
    if args.dtype == "fp8":
        backends = _fp8_callables(tiles)
        make_case = _make_fp8_case
    else:
        backends = _int8_callables(tiles)
        make_case = _make_int8_case

    results = []
    for layer, (n, k) in QWEN3_4B_LINEAR_SHAPES.items():
        for m in DEFAULT_M_LADDER:
            a, b, a_scale, b_scale = make_case(m, n, k)
            for name, fn in backends.items():
                stats = measure_cuda_us(
                    lambda _f=fn: _f(a, b, a_scale, b_scale),
                    warmup=args.warmup,
                    repeats=args.repeats,
                    flush_l2_bytes=flush,
                )
                row = {
                    "layer": layer,
                    "n": n,
                    "k": k,
                    "m": m,
                    "backend": name,
                    "median_us": stats.median_us,
                    "p90_us": stats.p90_us,
                    "weight_gbps": n * k / (stats.median_us * 1e-6) / 1e9,
                }
                results.append(row)
                print(json.dumps(row, ensure_ascii=False), flush=True)

    payload = {
        "gpu": torch.cuda.get_device_name(),
        "dtype": args.dtype,
        "cold_l2": not args.hot_l2,
        "flush_bytes": flush,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "results": results,
    }
    Path(args.json).write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
