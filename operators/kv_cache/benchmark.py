#!/usr/bin/env python3
"""KV per-token-head 融合写入的独立微基准（可直接运行）。

    ./operators/kv_cache/cuda/build.sh              # 先预编译，避免把 nvcc 计入首次迭代
    uv run python operators/kv_cache/benchmark.py
    uv run python operators/kv_cache/benchmark.py --backends triton,cuda
    uv run python operators/kv_cache/benchmark.py --plot          # 额外画图

融合量化+scatter 是访存主导的算子（读 K/V 两份 FP16/BF16，写两份 8-bit payload +
两份 FP32 缩放页），报有效带宽（GB/s）而不是延迟裸数，用来判断某个 backend 离 HBM
峰值还有多远。INT8 与 FP8 E4M3FN 的 payload/scale 布局逐字节相同，故可作干净的
写侧格式对照。开 `score_sum` 时额外有 `kv_heads` 次原子加，带宽公式不包含这部分
（原子加的字节数远小于 payload/缩放页，且其成本主要来自原子竞争而非带宽）。

`--score-sum` 两态都要跑：引擎侧只在开启 `kv_eviction_budget_tokens` 时才分配分数表，
只测其中一态会让微基准与真实引擎路径的口径对不上（契约重构 spec §3.5）。

原生 CUDA backend 仅覆盖对称 INT8；请求 FP8 + CUDA 会在计时前显式报错，
不把未实现的 FP8 CUDA 核伪装成 Triton 结果。

``--plot`` 按 kv_heads/head_dim 配置分面画多 backend 折线图，渲染逻辑在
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

from benchmarks.protocol import fingerprint_dataset, write_result_document  # noqa: E402
from operators._harness import (  # noqa: E402
    add_plot_arg, make_arg_parser, plot_benchmark, print_manifest, selected, time_op,
)
from operators.kv_cache.triton.store_per_token_head import (  # noqa: E402
    quantize_and_scatter_per_token_head,
)

DEV = "cuda"
PNG_PATH = Path(__file__).resolve().parent / "benchmark_results.png"
NUM_BLOCKS = 4096
BLOCK_SIZE = 16

# (标签, kv_heads, head_dim)：Qwen3-4B 的 GQA 配比是 kv_heads=8、head_dim=128。
CONFIGS = [
    ("qwen3-4b", 8, 128),
    ("small-head", 8, 64),
]
TOKEN_COUNTS = (1, 8, 32, 128, 512, 2048)


def _bytes_moved(tokens: int, kv_heads: int, head_dim: int, itemsize: int) -> int:
    """一次融合量化+scatter 的最小访存量：读两份 FP16/BF16、写两份 8-bit + FP32 scale。"""
    kv_bytes = 2 * tokens * kv_heads * head_dim * itemsize  # 读 K + 读 V
    payload_bytes = 2 * tokens * kv_heads * head_dim  # 写 K payload + V payload（int8）
    scale_bytes = 2 * tokens * kv_heads * 4  # 写 K/V 缩放页，每 (token, head) 一个 FP32
    return kv_bytes + payload_bytes + scale_bytes


def _make_storage(kv_heads: int, head_dim: int, payload_dtype: torch.dtype):
    """分配同尺寸的 8-bit payload 与 FP32 缩放页；仅 INT8/FP8 是可测格式。"""
    k_cache = torch.zeros(NUM_BLOCKS, BLOCK_SIZE, kv_heads, head_dim, dtype=payload_dtype,
                          device=DEV)
    v_cache = torch.zeros_like(k_cache)
    k_scales = torch.zeros(NUM_BLOCKS, BLOCK_SIZE, kv_heads, dtype=torch.float32, device=DEV)
    v_scales = torch.zeros_like(k_scales)
    score_sum = torch.zeros(NUM_BLOCKS, dtype=torch.float32, device=DEV)
    return k_cache, v_cache, k_scales, v_scales, score_sum


def _row(records: list[dict], backend: str, config_name: str, stats: dict[str, float],
        tokens: int, kv_heads: int, head_dim: int, itemsize: int) -> None:
    gbps = _bytes_moved(tokens, kv_heads, head_dim, itemsize) / (stats["median_ms"] * 1e-3) / 1e9
    print(
        f"  {backend:<8s} {config_name:<12s} T={tokens:<5d}      "
        f"median={stats['median_ms']:8.4f} ms  P90={stats['p90_ms']:8.4f} ms  {gbps:7.1f} GB/s"
    )
    records.append({
        "backend": backend,
        "config": config_name,
        "tokens": tokens,
        "median_ms": stats["median_ms"],
        "p90_ms": stats["p90_ms"],
        "samples": int(stats["samples"]),
        "effective_gbps": gbps,
    })


def main() -> int:
    parser = make_arg_parser("operators.kv_cache per-token-head store 微基准")
    # 生产写侧是 Triton；CUDA 是独立的 INT8 对照 backend。
    parser.set_defaults(backends="triton")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeat", type=int, default=200)
    parser.add_argument("--dtype", default="fp16", choices=("fp16", "bf16"))
    parser.add_argument(
        "--payload-dtype",
        default="int8",
        choices=("int8", "fp8_e4m3fn"),
        help="8-bit KV payload；两档都使用同尺寸 FP32 缩放页",
    )
    parser.add_argument("--score-sum", action="store_true", help="同时统计驱逐分数")
    parser.add_argument(
        "--output",
        type=Path,
        help="按 benchmarks/protocol.py 原子写结果 JSON 与相邻 manifest",
    )
    add_plot_arg(parser)
    args = parser.parse_args()
    backends = selected(args)

    if not torch.cuda.is_available():
        print("需要 CUDA 设备才能测量；没有可用 GPU，退出。")
        return 2

    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[args.dtype]
    payload_dtype = {
        "int8": torch.int8,
        "fp8_e4m3fn": torch.float8_e4m3fn,
    }[args.payload_dtype]

    store_int8_cuda = None
    if "cuda" in backends:
        if payload_dtype != torch.int8:
            parser.error("native CUDA backend 只实现对称 INT8；FP8 请只选择 triton")
        from operators.kv_cache.cuda import load_extension, store_int8 as _cuda_fn

        load_extension()
        store_int8_cuda = _cuda_fn

    torch.manual_seed(0)
    print_manifest("operators.kv_cache per-token-head store benchmark", args.warmup, args.repeat)
    print(f"  dtype       : {args.dtype}")
    print(f"  payload     : {args.payload_dtype}")
    print(f"  score_sum   : {args.score_sum}")
    print("  GB/s        : 按「读 K/V + 写 payload + 写缩放页」的理论下界算，非实测计数器\n")

    records: list[dict] = []
    for config_name, kv_heads, head_dim in CONFIGS:
        print(f"--- store_{args.payload_dtype:<11s} {config_name} kv_heads={kv_heads} head_dim={head_dim} ---")
        for tokens in TOKEN_COUNTS:
            key = (torch.randn(tokens, kv_heads, head_dim, device=DEV) * 0.5).to(dtype)
            value = (torch.randn(tokens, kv_heads, head_dim, device=DEV) * 0.5).to(dtype)
            slots = torch.randperm(NUM_BLOCKS * BLOCK_SIZE, device=DEV,
                                   dtype=torch.int32)[:tokens]
            itemsize = key.element_size()

            if "triton" in backends:
                kc, vc, kq, vq, score = _make_storage(kv_heads, head_dim, payload_dtype)
                score_arg = score if args.score_sum else None
                _row(records, "triton", config_name,
                    time_op(lambda: quantize_and_scatter_per_token_head(
                        key, value, slots, kc, vc, kq, vq, score_arg
                    ), args.warmup, args.repeat),
                    tokens, kv_heads, head_dim, itemsize,
                )
            if store_int8_cuda is not None:
                kc, vc, kq, vq, score = _make_storage(kv_heads, head_dim, payload_dtype)
                score_arg = score if args.score_sum else None
                _row(records, "cuda", config_name,
                    time_op(lambda: store_int8_cuda(key, value, slots, kc, vc, kq, vq,
                                                     score_arg),
                            args.warmup, args.repeat),
                    tokens, kv_heads, head_dim, itemsize,
                )
        print()

    print("这些是 kernel 级延迟，不能直接换算成端到端吞吐收益。")

    if args.output is not None:
        benchmark_config = {
            "benchmark": "operators.kv_cache.store_per_token_head",
            "seed": 0,
            "dtype": args.dtype,
            "payload_dtype": args.payload_dtype,
            "score_sum": args.score_sum,
            "num_blocks": NUM_BLOCKS,
            "block_size": BLOCK_SIZE,
            "configs": [
                {"name": name, "kv_heads": heads, "head_dim": dim}
                for name, heads, dim in CONFIGS
            ],
            "token_counts": list(TOKEN_COUNTS),
            "backends": sorted(backends),
        }
        dataset_fingerprint = fingerprint_dataset(
            {
                "config": name,
                "kv_heads": heads,
                "head_dim": dim,
                "tokens": tokens,
                "seed": 0,
            }
            for name, heads, dim in CONFIGS
            for tokens in TOKEN_COUNTS
        )
        result_path, manifest_path = write_result_document(
            args.output,
            {
                "benchmark": "operators.kv_cache.store_per_token_head",
                "payload_dtype": args.payload_dtype,
                "score_sum": args.score_sum,
                "records": records,
            },
            config=benchmark_config,
            dataset_fingerprint=dataset_fingerprint,
            warmup=args.warmup,
            repeats=args.repeat,
        )
        print(f"结果已落盘: {result_path}\nmanifest: {manifest_path}")

    if args.plot:
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
        plot_benchmark(
            records, x="tokens", y="effective_gbps", hue="backend", facet="config",
            png_path=PNG_PATH,
            title=f"operators.kv_cache per-token-head store bandwidth  ({gpu})",
            xlabel="tokens", ylabel="GB/s",
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
