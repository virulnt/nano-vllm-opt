#!/usr/bin/env python3
"""gemm operator 的独立微基准（可直接运行）。

    ./operators/gemm/cuda/build.sh                 # 先预编译，避免把 nvcc 计入首次迭代
    ./operators/gemm/cutlass/build.sh
    uv run python operators/gemm/benchmark.py
    uv run python operators/gemm/benchmark.py --backends triton,cuda,cutlass
    uv run python operators/gemm/benchmark.py --plot          # 额外画图（需要 matplotlib/pandas/seaborn）

INT8 GEMM 是**计算密集型**算子（乘加次数 2*M*N*K，随 K 线性增长，不是像 quant 那样访存
主导），所以这里报 TFLOPs/s 而不是带宽——用来判断某个 backend 离 tensor core / dp4a
的理论峰值还有多远。

``cuda`` 列默认跑 C++ 侧当前默认级别（见 `operators.gemm.cuda.KERNEL_LADDER`），
不逐级扫描；对比阶梯内部数字用 `operators/gemm/cuda/csrc` 里的版本号改
`operators.gemm.cuda.kernel.int8_gemm(..., version=N)` 单独跑。

``cutlass`` 要求 K 是 16 元素的整数倍（tensor core int8 mma 的对齐约束，见 test.py
docstring）；Qwen3-4B 的三档真实 K 都满足，这里不做该约束以外的形状扫描。

``--plot`` 按 K 分面（3 张子图）画多 backend 折线图，渲染逻辑在
`operators._harness.plot_benchmark`（全部 operator 的 benchmark.py 共用一份，样式
参考 `gpu-kernel-cookbook/operators/sgemm/benchmark.py`，纯风格参考，无代码/数据
依赖）。按 K 分面而不是单图叠画：M 相同时 K 越大 TFLOPs/s 也越高（计算密度不同），
叠在一张图里会误导成"这个 backend 更快"而不是"这个 K 算得更满"。

这里只打印结果、按需出图，不写 `results/`——写 `results/` 前必须先跑通完整
correctness 矩阵（`test.py`），并遵守 `.claude/rules/docs-results.md` 的复现要求。
"""

from __future__ import annotations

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

# Qwen3-4B 的三档真实 K：hidden(qkv/o_proj 输出侧)=2560、o_proj 输入=4096、
# down_proj 输入=9728。N 固定取一个代表性输出维度（这里用 hidden），扫描重点是 M/K。
SHAPE_K = (2560, 4096, 9728)
SHAPE_N = 2560
# M 覆盖 decode(1)、小批、prefill 量级。
BATCH_SIZES = (1, 8, 32, 128, 512, 2048)


def _tflops(m: int, n: int, k: int, ms: float) -> float:
    return (2.0 * m * n * k) / (ms * 1e-3) / 1e12


def _row(records: list[dict], backend: str, stats: dict[str, float], m: int, n: int,
         k: int) -> None:
    tflops = _tflops(m, n, k, stats["median_ms"])
    print(
        f"  {backend:<8s} M={m:<5d}                        median={stats['median_ms']:8.4f} ms  "
        f"P90={stats['p90_ms']:8.4f} ms  {tflops:7.2f} TFLOPs/s"
    )
    records.append({
        "backend": backend, "M": m, "N": n, "K": k,
        "ms": stats["median_ms"], "tflops": tflops,
    })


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
    print(f"  N       : {SHAPE_N}（固定，扫描重点是 M/K）")
    print("  TFLOPs/s: 按 2*M*N*K / 时间算，非实测 profiler 计数器\n")

    records: list[dict] = []
    n = SHAPE_N
    for k in SHAPE_K:
        print(f"--- INT8 GEMM    N={n} K={k} ---")
        for m in BATCH_SIZES:
            a = torch.randint(-127, 128, (m, k), dtype=torch.int8, device=DEV)
            b = torch.randint(-127, 128, (n, k), dtype=torch.int8, device=DEV)
            a_scale = (torch.rand(m, device=DEV) * 0.02 + 1e-3).float()
            b_scale = (torch.rand(n, device=DEV) * 0.02 + 1e-3).float()

            if "triton" in backends:
                _row(records, "triton",
                    time_op(lambda: int8_gemm_triton(a, b, a_scale, b_scale, dtype),
                            args.warmup, args.repeat),
                    m, n, k,
                )
            if int8_gemm_cuda is not None:
                _row(records, "cuda",
                    time_op(lambda: int8_gemm_cuda(a, b, a_scale, b_scale, dtype),
                            args.warmup, args.repeat),
                    m, n, k,
                )
            if int8_gemm_cutlass is not None:
                _row(records, "cutlass",
                    time_op(lambda: int8_gemm_cutlass(a, b, a_scale, b_scale, dtype),
                            args.warmup, args.repeat),
                    m, n, k,
                )
            if "pytorch" in backends:
                _row(records, "pytorch",
                    time_op(lambda: reference_int8_gemm(a, b, a_scale, b_scale, dtype),
                            args.warmup, args.repeat),
                    m, n, k,
                )
        print()

    print("这些是 kernel 级延迟，不能直接换算成端到端吞吐收益。")

    if args.plot:
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
        plot_benchmark(
            records, x="M", y="tflops", hue="backend", facet="K",
            png_path=PNG_PATH,
            title=f"operators.gemm INT8 GEMM performance  ({gpu})  N={SHAPE_N}",
            xlabel="M", ylabel="TFLOPs/s",
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
