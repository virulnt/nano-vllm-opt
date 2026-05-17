#!/usr/bin/env python3
"""fused_quant operator 的独立微基准（可直接运行）。

    ./operators/fused_quant/cuda/build.sh        # 先预编译
    uv run python operators/fused_quant/benchmark.py

对照分三档，不能把朴素 PyTorch chain 的多次 launch/中间张量全算成 fusion 收益：

A. `naive-pytorch`：与高层 PyTorch chain 和历史数字对照；
B. `two-kernel-triton`：独立优化的 producer + standalone optimized per-token A8；
C. `fused-*`：producer 直接生成 A8。

真正的 fusion gain 只能比较 C vs B；C vs A 只表示相对朴素 PyTorch chain 的收益。

``--plot`` 按算子（RMSNorm / SiLU-and-Mul）分面画延迟折线图，渲染逻辑在
`operators._harness.plot_benchmark`（全部 operator 的 benchmark.py 共用一份）。两个
算子的 K、访存/计算量都不同，y 轴统一用原始延迟（ms）而不是带宽/TFLOPs——这里每个
算子的字节数模型不一样，硬凑一个共同的吞吐单位反而会掩盖"融合 vs 不融合"这个真正
要看的对比。

这里只打印结果、按需出图，不写 `results/`；也不从 kernel 延迟推断端到端收益——那需要
完整模型的端到端测量，属于 `benchmarks/` 的职责。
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
from operators.fused_quant.triton import (  # noqa: E402
    quant_per_token as quant_per_token_triton,
    rmsnorm as rmsnorm_standalone_triton,
    rmsnorm_quantized as rmsnorm_triton,
    silu_and_mul as silu_standalone_triton,
    silu_and_mul_quantized as silu_triton,
)

DEV = "cuda"
DTYPE = torch.float16
PNG_PATH = Path(__file__).resolve().parent / "benchmark_results.png"

# Qwen3-4B：hidden=2560，intermediate=9728。
RMSNORM_K = 2560
SILU_K = 9728
BATCH_SIZES = (1, 8, 32, 128, 512)


def _row(records: list[dict], op: str, backend: str, m: int, stats: dict[str, float]) -> None:
    print(
        f"  {op:<8s} {backend:<12s} M={m:<5d}      median={stats['median_ms']:8.4f} ms  "
        f"P90={stats['p90_ms']:8.4f} ms  n={int(stats['samples'])}"
    )
    records.append({"op": op, "backend": backend, "M": m, "ms": stats["median_ms"]})


def _naive_quant(y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A 档：朴素 PyTorch quant，只用于与历史高层链对照。"""
    y_f32 = y.float()
    absmax = y_f32.abs().amax(dim=-1)
    scale = torch.where(absmax == 0, torch.ones_like(absmax), absmax / 127.0)
    q = torch.round(y_f32 * (1.0 / scale).unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    return q, scale


def _naive_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float):
    variance = (x.float() * x.float()).mean(dim=-1, keepdim=True)
    y = (x.float() * torch.rsqrt(variance + eps) * w.float()).to(x.dtype)
    return _naive_quant(y)


def _naive_silu(x: torch.Tensor):
    k = x.shape[-1] // 2
    gate, up = x[..., :k].float(), x[..., k:].float()
    y = (gate * torch.sigmoid(gate) * up).to(x.dtype)
    return _naive_quant(y)


def _fair_rmsnorm(
    x: torch.Tensor, w: torch.Tensor, eps: float, residual: torch.Tensor | None = None
):
    """B 档：两个独立优化 kernel，强制 FP producer 输出先落 HBM。"""
    output = rmsnorm_standalone_triton(x, w, eps, residual)
    if residual is not None:
        output, _ = output
    return quant_per_token_triton(output)


def _fair_silu(x: torch.Tensor):
    """B 档：optimized SiLU-and-Mul 写 FP，再由 standalone A8 kernel 读取。"""
    return quant_per_token_triton(silu_standalone_triton(x))


def bench_rmsnorm(records: list[dict], backends: set[str], warmup: int, repeat: int) -> None:
    print(f"--- RMSNorm(+residual) + A8    K={RMSNORM_K} ---")
    for m in BATCH_SIZES:
        x = torch.randn(m, RMSNORM_K, device=DEV, dtype=DTYPE)
        w = torch.randn(RMSNORM_K, device=DEV, dtype=DTYPE)
        res = torch.randn(m, RMSNORM_K, device=DEV, dtype=DTYPE)

        if "triton" in backends:
            _row(records, "rmsnorm", "fused-triton", m,
                time_op(lambda: rmsnorm_triton(x, w, 1e-6), warmup, repeat))
            _row(records, "rmsnorm", "fused-triton+res", m,
                time_op(lambda: rmsnorm_triton(x, w, 1e-6, res), warmup, repeat))
        if "cuda" in backends:
            from operators.fused_quant.cuda import rmsnorm_quantized as rmsnorm_cuda

            _row(records, "rmsnorm", "fused-cuda", m,
                time_op(lambda: rmsnorm_cuda(x, w, 1e-6), warmup, repeat))
            _row(records, "rmsnorm", "fused-cuda+res", m,
                time_op(lambda: rmsnorm_cuda(x, w, 1e-6, res), warmup, repeat))
        if "triton" in backends:
            _row(records, "rmsnorm", "two-kernel-triton", m,
                time_op(lambda: _fair_rmsnorm(x, w, 1e-6), warmup, repeat))
            _row(records, "rmsnorm", "two-kernel-triton+res", m,
                time_op(lambda: _fair_rmsnorm(x, w, 1e-6, res), warmup, repeat))
        if "pytorch" in backends:
            _row(records, "rmsnorm", "naive-pytorch", m,
                time_op(lambda: _naive_rmsnorm(x, w, 1e-6), warmup, repeat))


def bench_silu(records: list[dict], backends: set[str], warmup: int, repeat: int) -> None:
    print(f"\n--- SiLU-and-Mul + A8    K={SILU_K} ---")
    for m in BATCH_SIZES:
        x = torch.randn(m, 2 * SILU_K, device=DEV, dtype=DTYPE)

        if "triton" in backends:
            _row(records, "silu", "fused-triton", m, time_op(lambda: silu_triton(x), warmup, repeat))
        if "cuda" in backends:
            from operators.fused_quant.cuda import silu_and_mul_quantized as silu_cuda

            _row(records, "silu", "fused-cuda", m, time_op(lambda: silu_cuda(x), warmup, repeat))
        if "triton" in backends:
            _row(records, "silu", "two-kernel-triton", m,
                time_op(lambda: _fair_silu(x), warmup, repeat))
        if "pytorch" in backends:
            _row(records, "silu", "naive-pytorch", m,
                time_op(lambda: _naive_silu(x), warmup, repeat))


def main() -> int:
    parser = make_arg_parser("operators.fused_quant 微基准")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeat", type=int, default=200)
    add_plot_arg(parser)
    args = parser.parse_args()
    backends = selected(args)

    if not torch.cuda.is_available():
        print("需要 CUDA 设备才能测量；没有可用 GPU，退出。")
        return 2

    if "cuda" in backends:
        from operators.fused_quant.cuda import load_extension

        load_extension()

    torch.manual_seed(0)
    print_manifest("operators.fused_quant benchmark", args.warmup, args.repeat)

    records: list[dict] = []
    bench_rmsnorm(records, backends, args.warmup, args.repeat)
    bench_silu(records, backends, args.warmup, args.repeat)

    print("\n这些是 kernel 级延迟，不能直接换算成端到端吞吐收益。")

    if args.plot:
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
        plot_benchmark(
            records, x="M", y="ms", hue="backend", facet="op",
            png_path=PNG_PATH,
            title=f"operators.fused_quant latency  ({gpu})",
            xlabel="M", ylabel="latency (ms)",
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
