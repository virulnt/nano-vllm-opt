#!/usr/bin/env python3
"""fused_quant operator 的独立微基准（可直接运行）。

    ./operators/fused_quant/cuda/build.sh        # 先预编译
    uv run python operators/fused_quant/benchmark.py

对照的关键不是"三个 backend 谁快"，而是**融合 vs 不融合**：非融合链要把 FP 激活写回
全局内存再读一遍做量化，融合核省掉的正是这一趟往返。所以每组 shape 都同时给出
`producer FP 输出 + 独立 per-token A8` 的非融合基线。

这里只打印结果，不写 `results/`；也不从 kernel 延迟推断端到端收益——那需要完整模型的
端到端测量，属于 `benchmarks/` 的职责。
"""

from __future__ import annotations

import sys
from pathlib import Path

# 同 test.py：脚本目录下有名为 `triton` 的子包，会遮蔽真正的 Triton。
sys.path[0] = str(Path(__file__).resolve().parents[2])

import torch  # noqa: E402

from operators._harness import make_arg_parser, print_manifest, selected, time_op  # noqa: E402
from operators.fused_quant.triton import (  # noqa: E402
    rmsnorm_quantized as rmsnorm_triton,
    silu_and_mul_quantized as silu_triton,
)

DEV = "cuda"
DTYPE = torch.float16

# Qwen3-4B：hidden=2560，intermediate=9728。
RMSNORM_K = 2560
SILU_K = 9728
BATCH_SIZES = (1, 8, 32, 128, 512)


def _row(label: str, stats: dict[str, float]) -> None:
    print(
        f"  {label:<52s} median={stats['median_ms']:8.4f} ms  "
        f"P90={stats['p90_ms']:8.4f} ms  n={int(stats['samples'])}"
    )


def _unfused_quant(y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """非融合基线的量化段：对已经落在全局内存里的 FP 激活做 per-token A8。

    刻意用朴素的 PyTorch 实现而不是 `myvllm.kernels.triton_quant`：这里要衡量的是
    "多一趟全局内存往返"的代价，换成另一个高度优化的 kernel 会把这笔开销掩掉，
    对照就失去意义。
    """
    y_f32 = y.float()
    absmax = y_f32.abs().amax(dim=-1)
    scale = torch.where(absmax == 0, torch.ones_like(absmax), absmax / 127.0)
    q = torch.round(y_f32 * (1.0 / scale).unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    return q, scale


def _unfused_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float):
    variance = (x.float() * x.float()).mean(dim=-1, keepdim=True)
    y = (x.float() * torch.rsqrt(variance + eps) * w.float()).to(x.dtype)
    return _unfused_quant(y)


def _unfused_silu(x: torch.Tensor):
    k = x.shape[-1] // 2
    gate, up = x[..., :k].float(), x[..., k:].float()
    y = (gate * torch.sigmoid(gate) * up).to(x.dtype)
    return _unfused_quant(y)


def bench_rmsnorm(backends: set[str], warmup: int, repeat: int) -> None:
    print(f"--- RMSNorm(+residual) + A8    K={RMSNORM_K} ---")
    for m in BATCH_SIZES:
        x = torch.randn(m, RMSNORM_K, device=DEV, dtype=DTYPE)
        w = torch.randn(RMSNORM_K, device=DEV, dtype=DTYPE)
        res = torch.randn(m, RMSNORM_K, device=DEV, dtype=DTYPE)

        if "triton" in backends:
            _row(f"triton      M={m}", time_op(lambda: rmsnorm_triton(x, w, 1e-6), warmup, repeat))
            _row(f"triton +res M={m}", time_op(lambda: rmsnorm_triton(x, w, 1e-6, res), warmup, repeat))
        if "cuda" in backends:
            from operators.fused_quant.cuda import rmsnorm_quantized as rmsnorm_cuda

            _row(f"cuda        M={m}", time_op(lambda: rmsnorm_cuda(x, w, 1e-6), warmup, repeat))
            _row(f"cuda   +res M={m}", time_op(lambda: rmsnorm_cuda(x, w, 1e-6, res), warmup, repeat))
        if "pytorch" in backends:
            _row(f"非融合链    M={m}", time_op(lambda: _unfused_rmsnorm(x, w, 1e-6), warmup, repeat))


def bench_silu(backends: set[str], warmup: int, repeat: int) -> None:
    print(f"\n--- SiLU-and-Mul + A8    K={SILU_K} ---")
    for m in BATCH_SIZES:
        x = torch.randn(m, 2 * SILU_K, device=DEV, dtype=DTYPE)

        if "triton" in backends:
            _row(f"triton      M={m}", time_op(lambda: silu_triton(x), warmup, repeat))
        if "cuda" in backends:
            from operators.fused_quant.cuda import silu_and_mul_quantized as silu_cuda

            _row(f"cuda        M={m}", time_op(lambda: silu_cuda(x), warmup, repeat))
        if "pytorch" in backends:
            _row(f"非融合链    M={m}", time_op(lambda: _unfused_silu(x), warmup, repeat))


def main() -> int:
    parser = make_arg_parser("operators.fused_quant 微基准")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeat", type=int, default=200)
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

    bench_rmsnorm(backends, args.warmup, args.repeat)
    bench_silu(backends, args.warmup, args.repeat)

    print("\n这些是 kernel 级延迟，不能直接换算成端到端吞吐收益。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
