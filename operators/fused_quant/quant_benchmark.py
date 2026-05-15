#!/usr/bin/env python3
"""quant operator 的独立微基准（可直接运行）。

    ./operators/fused_quant/cuda/build.sh              # 先预编译，避免把 nvcc 计入首次迭代
    uv run python operators/fused_quant/quant_benchmark.py

per-token 量化是**纯带宽算子**：读 M*K 个 16-bit 元素、写 M*K 个 int8 加 M 个 fp32。
所以这里除了延迟还报有效带宽，用来判断某个 backend 离 HBM 峰值还有多远——只看毫秒数
无法区分"kernel 慢"和"这个 shape 本来就没多少活干"。

pytorch 列是朴素算子链（`abs -> amax -> div -> round -> clamp -> cast`），它每一步都要
往 HBM 落一份全尺寸中间张量，正是单 kernel 实现要打败的对象。

``--plot`` 按 K 分面画多 backend 折线图，渲染逻辑在 `operators._harness.plot_benchmark`
（全部 operator 的 benchmark.py 共用一份）。K 越大同一 M 下搬的字节越多、GB/s 也越高，
分面能避免把"这个 backend 更快"和"这一档字节数更大"混在一张图里误读。

这里只打印结果、按需出图，不写 `results/`。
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
from operators.fused_quant.pytorch import quant_per_token_reference  # noqa: E402
from operators.fused_quant.triton import quant_per_token as quant_triton  # noqa: E402

DEV = "cuda"
PNG_PATH = Path(__file__).resolve().parent / "quant_benchmark_results.png"

# Qwen3-4B 的三档真实 K：hidden=2560、o_proj 输入 4096、down_proj 输入 9728。
SHAPE_K = (2560, 4096, 9728)
# M 覆盖 decode(1)、小批、prefill 量级。
BATCH_SIZES = (1, 8, 32, 128, 512, 2048)


def _bytes_moved(m: int, k: int, itemsize: int) -> int:
    """一次 per-token 量化的最小访存量。

    读一遍 x（第二遍读基本命中 L2，不计入下界）、写 q 与 scale。这是理论下界，
    实测带宽除以它得到的比值不会超过 1。
    """
    return m * k * itemsize + m * k + m * 4


def _row(records: list[dict], backend: str, m: int, k: int, stats: dict[str, float],
         nbytes: int) -> None:
    gbps = nbytes / (stats["median_ms"] * 1e-3) / 1e9
    print(
        f"  {backend:<8s} M={m:<5d}                        median={stats['median_ms']:8.4f} ms  "
        f"P90={stats['p90_ms']:8.4f} ms  {gbps:7.1f} GB/s"
    )
    records.append({"backend": backend, "M": m, "K": k, "gbps": gbps})


def main() -> int:
    parser = make_arg_parser("operators.fused_quant standalone per-token 微基准")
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

    quant_cuda = None
    if "cuda" in backends:
        from operators.fused_quant.cuda import load_extension, quant_per_token as _cuda_fn

        load_extension()
        quant_cuda = _cuda_fn

    torch.manual_seed(0)
    print_manifest("operators.fused_quant standalone per-token benchmark", args.warmup, args.repeat)
    print(f"  dtype   : {args.dtype}")
    print("  带宽    : 按「读 x + 写 q + 写 scale」的理论下界算，非实测计数器\n")

    records: list[dict] = []
    for k in SHAPE_K:
        print(f"--- per-token INT8 量化    K={k} ---")
        for m in BATCH_SIZES:
            x = torch.randn(m, k, device=DEV, dtype=dtype)
            nbytes = _bytes_moved(m, k, x.element_size())
            if "triton" in backends:
                _row(records, "triton", m, k,
                    time_op(lambda: quant_triton(x), args.warmup, args.repeat), nbytes)
            if quant_cuda is not None:
                _row(records, "cuda", m, k,
                    time_op(lambda: quant_cuda(x), args.warmup, args.repeat), nbytes)
            if "pytorch" in backends:
                _row(
                    records, "pytorch", m, k,
                    time_op(lambda: quant_per_token_reference(x), args.warmup, args.repeat),
                    nbytes,
                )
        print()

    print("这些是 kernel 级延迟，不能直接换算成端到端吞吐收益。")

    if args.plot:
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
        plot_benchmark(
            records, x="M", y="gbps", hue="backend", facet="K",
            png_path=PNG_PATH,
            title=f"operators.fused_quant standalone per-token INT8 量化 bandwidth  ({gpu})",
            xlabel="M", ylabel="GB/s",
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
