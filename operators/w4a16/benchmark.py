#!/usr/bin/env python3
"""w4a16 operator 的独立微基准（可直接运行）。

    ./operators/w4a16/cuda/build.sh                # 先预编译，避免把 nvcc 计入首次迭代
    uv run python operators/w4a16/benchmark.py
    uv run python operators/w4a16/benchmark.py --backends triton,cuda
    uv run python operators/w4a16/benchmark.py --plot          # 额外画图

报 TFLOPs/s（按 2*M*N*K 算，与 `operators.gemm.benchmark` 同一口径）方便跟 W8A8
GEMM 横向比较，但要注意：W4A16 在小 M（decode 量级）下是**带宽受限**的——每次调用
要读整份权重（K*N/2 字节的 int4 packed 数据 + K/group_size*N 的 scale），计算量随 M
线性增长而访存量几乎不变，所以 M 越小 TFLOPs/s 越低不代表 kernel 差，而是这个 shape
本来就没多少计算可做，真正的收益是**权重体积只有 FP16 的 1/4**（int4 vs fp16），
减少的是 HBM 读取字节数，不是算力占用。

``cuda`` 是手写 shared-memory 反量化 + FMA 阶梯的单一实现（无 tensor core，无
CUTLASS——本仓库锁定的 CUTLASS 版本在 sm_89 上没有 int4 mixed-input GEMM 主循环，
见 `operators/w4a16/__init__.py` 顶部说明）。

``--plot`` 按 shape 分面画多 backend 折线图，渲染逻辑在
`operators._harness.plot_benchmark`（全部 operator 的 benchmark.py 共用一份）。

这里只打印结果、按需出图，不写 `results/`——写 `results/` 前必须先跑通完整
correctness 矩阵（`test.py`），并遵守 `.claude/rules/docs-results.md` 的复现要求。
"""

from __future__ import annotations

import sys
from pathlib import Path

# 同 test.py：脚本目录下有名为 `triton` 的子包，会遮蔽真正的 Triton。
sys.path[0] = str(Path(__file__).resolve().parents[2])

import torch  # noqa: E402

from operators._harness import (  # noqa: E402
    add_plot_arg, make_arg_parser, plot_benchmark, print_manifest, selected, time_op,
)
from operators.w4a16.pytorch import w4a16_gemm_reference  # noqa: E402
from operators.w4a16.triton import w4a16_gemm as w4a16_gemm_triton  # noqa: E402

DEV = "cuda"
PNG_PATH = Path(__file__).resolve().parent / "benchmark_results.png"
GROUP_SIZE = 128

# Qwen3-4B 的四类线性层：(名称, N 输出通道, K 输入通道)，与 test.py 的
# QWEN3_4B_SHAPES 同一组数字。
SHAPES = [
    ("qkv_proj", (32 + 8 + 8) * 128, 2560),
    ("o_proj", 2560, 32 * 128),
    ("gate_up_proj", 2 * 9728, 2560),
    ("down_proj", 2560, 9728),
]
BATCH_SIZES = (1, 8, 32, 128, 512, 2048)


def _pack_int4(nibbles: torch.Tensor) -> torch.Tensor:
    k, n = nibbles.shape
    view = nibbles.reshape(k // 8, 8, n).to(torch.int64)
    shifts = (torch.arange(8, device=nibbles.device, dtype=torch.int64) * 4).view(1, 8, 1)
    return (view << shifts).sum(dim=1).to(torch.int32)


def _tflops(m: int, n: int, k: int, ms: float) -> float:
    return (2.0 * m * n * k) / (ms * 1e-3) / 1e12


def _row(records: list[dict], backend: str, shape_name: str, stats: dict[str, float], m: int,
         n: int, k: int) -> None:
    tflops = _tflops(m, n, k, stats["median_ms"])
    print(
        f"  {backend:<8s} {shape_name:<14s} M={m:<5d}      median={stats['median_ms']:8.4f} ms  "
        f"P90={stats['p90_ms']:8.4f} ms  {tflops:7.2f} TFLOPs/s"
    )
    records.append({
        "backend": backend, "shape": shape_name, "M": m, "N": n, "K": k,
        "ms": stats["median_ms"], "tflops": tflops,
    })


def main() -> int:
    parser = make_arg_parser("operators.w4a16 微基准")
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

    w4a16_gemm_cuda = None
    if "cuda" in backends:
        from operators.w4a16.cuda import load_extension, w4a16_gemm as _cuda_fn

        load_extension()
        w4a16_gemm_cuda = _cuda_fn

    torch.manual_seed(0)
    print_manifest("operators.w4a16 benchmark", args.warmup, args.repeat)
    print(f"  dtype       : {args.dtype}")
    print(f"  group_size  : {GROUP_SIZE}")
    print("  TFLOPs/s    : 按 2*M*N*K / 时间算；小 M 下带宽受限，见模块 docstring\n")

    records: list[dict] = []
    for name, n, k in SHAPES:
        print(f"--- W4A16 GEMM    {name}  N={n} K={k} ---")
        nibbles = torch.randint(0, 16, (k, n), device=DEV, dtype=torch.int64)
        qweight = _pack_int4(nibbles)
        scales = (torch.rand(k // GROUP_SIZE, n, device=DEV) * 0.1 + 0.01).to(dtype)

        for m in BATCH_SIZES:
            x = (torch.randn(m, k, device=DEV) * 0.5).to(dtype)

            if "triton" in backends:
                _row(records, "triton", name,
                    time_op(lambda: w4a16_gemm_triton(x, qweight, scales, GROUP_SIZE),
                            args.warmup, args.repeat),
                    m, n, k,
                )
            if w4a16_gemm_cuda is not None:
                _row(records, "cuda", name,
                    time_op(lambda: w4a16_gemm_cuda(x, qweight, scales, GROUP_SIZE),
                            args.warmup, args.repeat),
                    m, n, k,
                )
            if "pytorch" in backends:
                _row(records, "pytorch", name,
                    time_op(lambda: w4a16_gemm_reference(x, qweight, scales, GROUP_SIZE),
                            args.warmup, args.repeat),
                    m, n, k,
                )
        print()

    print("这些是 kernel 级延迟，不能直接换算成端到端吞吐收益。")

    if args.plot:
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
        plot_benchmark(
            records, x="M", y="tflops", hue="backend", facet="shape",
            png_path=PNG_PATH,
            title=f"operators.w4a16 GEMM performance  ({gpu})",
            xlabel="M", ylabel="TFLOPs/s",
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
