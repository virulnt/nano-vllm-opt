#!/usr/bin/env python3
"""gemm operator 的独立微基准（可直接运行）。

    ./operators/gemm/cuda/build.sh                 # 先预编译，避免把 nvcc 计入首次迭代
    ./operators/gemm/cutlass/build.sh
    uv run python operators/gemm/benchmark.py
    uv run python operators/gemm/benchmark.py --backends triton,cuda,cutlass
    uv run python operators/gemm/benchmark.py --plot          # 额外画图（需要 matplotlib/pandas/seaborn）

同一个 GEMM 在 decode 与 prefill 是不同 regime：`M<=8` 近似 GEMV、每次都搬完整权重，
报告 latency 和 effective weight GB/s；`M>=32` 才报告 TFLOPs/s，用来判断 prefill 的
矩阵计算离 tensor-core / dp4a 理论峰值还有多远。weight GB/s 只按 packed int8 权重
`N*K` 计，不把它误称为全部 kernel 的实测 DRAM 流量。

``cuda`` 列默认跑 C++ 侧当前默认级别（见 `operators.gemm.cuda.KERNEL_LADDER`），
不逐级扫描；对比阶梯内部数字用 `operators/gemm/cuda/csrc` 里的版本号改
`operators.gemm.cuda.kernel.int8_gemm(..., version=N)` 单独跑。

``cutlass`` 要求 K 是 16 元素的整数倍（tensor core int8 mma 的对齐约束，见 test.py
docstring）；Qwen3-4B 的三档真实 K 都满足，这里不做该约束以外的形状扫描。

``--plot`` 分别画 decode 的 effective weight GB/s 与 prefill 的 TFLOPs/s，并按真实
projection shape 分面，避免把两个 regime 或不同 N/K 的计算密度混成一条曲线。

这里只打印结果、按需出图，不写 `results/`——写 `results/` 前必须先跑通完整
correctness 矩阵（`test.py`），并遵守 `.claude/rules/docs-results.md` 的复现要求。
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

# 同 test.py：脚本目录下有名为 `triton`/`cutlass` 的子包，会遮蔽真正的顶层包。
sys.path[0] = str(Path(__file__).resolve().parents[2])

import torch  # noqa: E402

from operators._harness import (  # noqa: E402
    add_plot_arg, make_arg_parser, plot_benchmark, print_manifest, selected, time_op,
)
from operators.gemm.pytorch import reference_int8_gemm  # noqa: E402
from operators.gemm.triton import int8_gemm as int8_gemm_triton  # noqa: E402

DEV = "cuda"
PNG_PATH = Path(__file__).resolve().parent / "benchmark_results.png"

# Qwen3-4B 的四类线性层：(projection, N 输出通道, K 输入通道)。N 会直接改变
# tile/grid、weight working set 和 occupancy，不能固定成代表值。
QWEN3_4B_SHAPES = (
    ("qkv_proj", 6144, 2560),
    ("o_proj", 2560, 4096),
    ("gate_up_proj", 19456, 2560),
    ("down_proj", 2560, 9728),
)
DECODE_BATCH_SIZES = (1, 8)
PREFILL_BATCH_SIZES = (32, 128, 512, 2048)


def _tflops(m: int, n: int, k: int, ms: float) -> float:
    return (2.0 * m * n * k) / (ms * 1e-3) / 1e12


def _rotating_weight_call(fn, a, weights, a_scale, scales, dtype):
    """Return a call that cycles weights beyond L2 rather than benchmarking cache hits."""
    index = 0

    def call():
        nonlocal index
        out = fn(a, weights[index], a_scale, scales[index], dtype)
        index = (index + 1) % len(weights)
        return out

    return call


def _row(
    records: list[dict], projection: str, backend: str, stats: dict[str, float], m: int, n: int, k: int
) -> None:
    ms = stats["median_ms"]
    row = {"projection": projection, "backend": backend, "M": m, "N": n, "K": k, "ms": ms}
    if m <= 8:
        # Packed int8 weight bytes only; this named effective metric is not a
        # profiler-derived account of every cache, scale, activation, or output byte.
        weight_gb_s = (n * k) / (ms * 1e-3) / 1e9
        row.update(regime="decode", weight_gb_s=weight_gb_s)
        print(
            f"  {backend:<8s} M={m:<5d} median={ms:8.4f} ms  P90={stats['p90_ms']:8.4f} ms  "
            f"{weight_gb_s:7.1f} effective weight GB/s"
        )
    else:
        tflops = _tflops(m, n, k, ms)
        row.update(regime="prefill", tflops=tflops)
        print(
            f"  {backend:<8s} M={m:<5d} median={ms:8.4f} ms  P90={stats['p90_ms']:8.4f} ms  "
            f"{tflops:7.2f} TFLOPs/s"
        )
    records.append(row)


def main() -> int:
    parser = make_arg_parser("operators.gemm 微基准")
    parser.set_defaults(backends="pytorch,triton,cuda,cutlass")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeat", type=int, default=200)
    parser.add_argument("--dtype", default="fp16", choices=("fp16", "bf16"))
    add_plot_arg(parser)
    args = parser.parse_args()
    backends = selected(args)

    if not torch.cuda.is_available():
        print("需要 CUDA 设备才能测量；没有可用 GPU，退出。")
        return 2

    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[args.dtype]

    int8_gemm_cuda = None
    if "cuda" in backends:
        from operators.gemm.cuda import int8_gemm as _cuda_fn, load_extension

        load_extension()
        int8_gemm_cuda = _cuda_fn

    int8_gemm_cutlass = None
    if "cutlass" in backends:
        from operators.gemm.cutlass import int8_gemm as _cutlass_fn
        from operators.gemm.cutlass import load_extension as _load_cutlass

        _load_cutlass()
        int8_gemm_cutlass = _cutlass_fn

    torch.manual_seed(0)
    print_manifest("operators.gemm benchmark", args.warmup, args.repeat)
    print(f"  dtype   : {args.dtype}")
    print("  shape   : Qwen3-4B qkv/o/gate_up/down 四个真实线性层")
    print("  decode  : M<=8 报 latency + effective packed-weight GB/s")
    print("  prefill : M>=32 报 2*M*N*K / 时间得到的 TFLOPs/s\n")

    records: list[dict] = []
    for projection, n, k in QWEN3_4B_SHAPES:
        print(f"--- INT8 GEMM    {projection}  N={n} K={k} ---")
        for m in (*DECODE_BATCH_SIZES, *PREFILL_BATCH_SIZES):
            a = torch.randint(-127, 128, (m, k), dtype=torch.int8, device=DEV)
            a_scale = (torch.rand(m, device=DEV) * 0.02 + 1e-3).float()
            # Repeating a Qwen projection that fits in L2 can report an
            # impossible "memory bandwidth".  Rotate enough independently
            # allocated packed weights to exceed 2×L2, per benchmark rule.
            weight_bytes = n * k
            copies = max(2, math.ceil(2 * torch.cuda.get_device_properties(0).L2_cache_size / weight_bytes) + 1)
            weights = [
                torch.randint(-127, 128, (n, k), dtype=torch.int8, device=DEV)
                for _ in range(copies)
            ]
            b_scales = [
                (torch.rand(n, device=DEV) * 0.02 + 1e-3).float()
                for _ in range(copies)
            ]

            if "triton" in backends:
                _row(records, projection, "triton",
                    time_op(_rotating_weight_call(int8_gemm_triton, a, weights, a_scale, b_scales, dtype),
                            args.warmup, args.repeat), m, n, k)
            if int8_gemm_cuda is not None:
                _row(records, projection, "cuda",
                    time_op(_rotating_weight_call(int8_gemm_cuda, a, weights, a_scale, b_scales, dtype),
                            args.warmup, args.repeat), m, n, k)
            if int8_gemm_cutlass is not None:
                _row(records, projection, "cutlass",
                    time_op(_rotating_weight_call(int8_gemm_cutlass, a, weights, a_scale, b_scales, dtype),
                            args.warmup, args.repeat), m, n, k)
            if "pytorch" in backends:
                _row(records, projection, "pytorch",
                    time_op(_rotating_weight_call(reference_int8_gemm, a, weights, a_scale, b_scales, dtype),
                            args.warmup, args.repeat), m, n, k)
        print()

    print("这些是 kernel 级延迟，不能直接换算成端到端吞吐收益。")

    if args.plot:
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
        decode_records = [row for row in records if row["regime"] == "decode"]
        prefill_records = [row for row in records if row["regime"] == "prefill"]
        if decode_records:
            plot_benchmark(
                decode_records, x="M", y="weight_gb_s", hue="backend", facet="projection",
                png_path=PNG_PATH.with_stem("benchmark_decode_weight_bandwidth"),
                title=f"operators.gemm decode effective weight bandwidth  ({gpu})",
                xlabel="M", ylabel="effective packed-weight GB/s",
            )
        if prefill_records:
            plot_benchmark(
                prefill_records, x="M", y="tflops", hue="backend", facet="projection",
                png_path=PNG_PATH.with_stem("benchmark_prefill_tflops"),
                title=f"operators.gemm prefill INT8 GEMM  ({gpu})",
                xlabel="M", ylabel="TFLOPs/s",
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
