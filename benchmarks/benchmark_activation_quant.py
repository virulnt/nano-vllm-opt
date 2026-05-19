"""Task 2 完成门：Triton per-token A8 vs 旧 PyTorch 算子链的逐点延迟对照。

门禁口径（执行手册 §7.3）：M≥32 时 Triton 必须逐点快于 PyTorch 算子链。M=1/8 只报告
——decode 的瓶颈在 INT8 GEMV，不在量化 kernel，拿小 M 的数字当结论会误导优化方向。

用法：
    python -m benchmarks.benchmark_activation_quant --config configs/benchmarks/stage3-w8a8.json

结果事实源是 JSONL；Markdown 表格由本脚本从同一份 JSONL 生成，不手写。
"""
import argparse
from pathlib import Path

import torch
import triton.testing

from benchmarks.protocol import (
    STAGE3_CONFIG_PATH,
    build_run_manifest,
    fingerprint_dataset,
    load_benchmark_config,
    write_json_atomic,
    write_jsonl_atomic,
)
from myvllm.kernels.triton_quant import quant_per_token_triton

_RESULT_DIR = Path(__file__).resolve().parent.parent / "docs" / "superpowers" / "results"
_DATA_DIR = _RESULT_DIR / "data" / "stage3"

_DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16}


def quant_per_token_torch_chain(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Stage 3 之前的 PyTorch 算子链，作为性能对照基线保留在 benchmark 里。

    刻意不从 `layers/quant.py` 引用：那里已经换成 Triton 实现，把旧链条留在生产代码里
    只会变成没人走的死路径。基线的唯一用途就是这张对照表。
    """
    absmax = x.abs().amax(dim=-1)
    scale = (absmax / 127.0).clamp(min=1e-8)
    x_q = (x / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
    return x_q, scale.to(torch.float16)


def _kernel_time_us(fn, x) -> dict:
    """kernel 净耗时（us），用 `triton.testing.do_bench`。

    不自己写计时循环，是因为朴素写法会量错，而且错得很有迷惑性：每轮 `end.synchronize()`
    会把 GPU 队列抽干，下一轮的 start 事件落在空闲流上，于是 elapsed_time 把 Python 侧
    约 25~30us 的 launch 开销一并算进"kernel 时间"。实测同一 kernel 三种口径分别是
    32.8us（逐轮同步）/ 24.2us（批量摊薄）/ 4.2us（do_bench）——前两者量的是 Python，
    不是 kernel。

    do_bench 的做法是：每轮用独立的 event 对、轮间不同步（CPU 跑在前面，GPU 队列保持满），
    且每轮前清 L2（否则重复读同一份输入量到的是 L2 带宽而非 HBM）。
    """
    p50, p90 = triton.testing.do_bench(lambda: fn(x), quantiles=[0.5, 0.9])
    return {"p50_us": p50 * 1000.0, "p90_us": p90 * 1000.0}


def _eager_time_us(fn, x, warmup: int, repeats: int) -> float:
    """eager 单次调用的墙钟耗时（us），含 Python/launch 开销。

    这个口径不是 kernel 性能，但它是 prefill 的真实成本：`run_model()` 对 prefill 一律
    走 eager，launch 开销不会像 decode 那样被 CUDA graph 吃掉。旧 PyTorch 算子链要发
    7 个 kernel、新实现只发 1 个，差距主要体现在这一列。
    """
    for _ in range(warmup):
        fn(x)
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        fn(x)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000.0 / repeats


def run(config: dict, output: Path, seed: int) -> int:
    """跑完整矩阵，写 JSONL/Markdown，返回进程退出码（0=门禁通过）。"""
    torch.manual_seed(seed)
    matrix = config["kernel_matrix"]
    warmup, repeats = matrix["warmup"], matrix["repeats"]
    rows = []
    for dtype_name in config["dtypes"]:
        dtype = _DTYPES[dtype_name]
        for shape in matrix["shapes"]:
            k = shape["k"]
            for m in matrix["m_values"]:
                x = (torch.randn(m, k, device="cuda", dtype=torch.float32) * 0.5).to(dtype)
                torch_stats = _kernel_time_us(quant_per_token_torch_chain, x)
                triton_stats = _kernel_time_us(quant_per_token_triton, x)
                speedup = torch_stats["p50_us"] / triton_stats["p50_us"]
                torch_eager = _eager_time_us(quant_per_token_torch_chain, x, warmup, repeats)
                triton_eager = _eager_time_us(quant_per_token_triton, x, warmup, repeats)
                rows.append({
                    "dtype": dtype_name,
                    "shape": shape["name"],
                    "m": m,
                    "k": k,
                    "torch_p50_us": torch_stats["p50_us"],
                    "torch_p90_us": torch_stats["p90_us"],
                    "triton_p50_us": triton_stats["p50_us"],
                    "triton_p90_us": triton_stats["p90_us"],
                    "speedup_p50": speedup,
                    "torch_eager_us": torch_eager,
                    "triton_eager_us": triton_eager,
                    "eager_speedup": torch_eager / triton_eager,
                    # 只读一次 x、只写 q(1B/元素) 与 scale(4B/行)，据此估算 HBM 流量
                    "estimated_hbm_bytes": m * k * (x.element_size() + 1) + m * 4,
                    "gated": m >= 32,
                })
                print(f"{dtype_name:9s} {shape['name']:8s} M={m:5d} K={k:5d}  "
                      f"kernel torch={torch_stats['p50_us']:8.2f} triton={triton_stats['p50_us']:8.2f} "
                      f"x{speedup:5.2f} | eager x{torch_eager / triton_eager:5.2f}")

    _DATA_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl_atomic(_DATA_DIR / "activation-quant-latency.jsonl", rows)
    manifest = build_run_manifest(
        config, dataset_fingerprint=fingerprint_dataset(rows), warmup=warmup, repeats=repeats
    )
    write_json_atomic(_DATA_DIR / "activation-quant-run-manifest.json", manifest.to_json())

    failures = [r for r in rows if r["gated"] and r["speedup_p50"] < 1.0]
    _write_doc(output, rows, failures, manifest)
    print(f"\n已写结果：{output}")
    if not manifest.is_official:
        print(f"[警告] 本次运行不是正式结果，缺: {', '.join(manifest.missing_for_official())}")
    if failures:
        print(f"[门禁未通过] M>=32 有 {len(failures)} 个点未快于 PyTorch 算子链")
        return 1
    print("[门禁通过] M>=32 全部逐点快于 PyTorch 算子链")
    return 0


def _write_doc(path: Path, rows: list[dict], failures: list[dict], manifest) -> None:
    gated = [r for r in rows if r["gated"]]
    lines = [
        "# Task 2 — Triton per-token A8 kernel microbenchmark",
        "",
        f"- git revision: `{manifest.git_revision[:7]}`；GPU: {manifest.gpu_name}；"
        f"driver {manifest.driver_version}；torch {manifest.torch_version}；triton {manifest.triton_version}",
        f"- eager 列 warmup {manifest.warmup} / repeats {manifest.repeats}；kernel 列由 do_bench 自行定 warmup。",
        f"- 正式结果: {'是' if manifest.is_official else '否（缺 ' + ', '.join(manifest.missing_for_official()) + '）'}",
        "- 门禁：M≥32 逐点快于 PyTorch 算子链。M=1/8 只报告，decode 瓶颈在 INT8 GEMV 而非量化。",
        "- 原始数据：`docs/superpowers/results/data/stage3/activation-quant-latency.jsonl`",
        "",
        f"**门禁结论：{'通过' if not failures else f'未通过（{len(failures)}/{len(gated)} 个受门点变慢）'}**",
        "",
        "口径说明：`kernel` 列是 `triton.testing.do_bench`（轮间不同步、每轮清 L2）量到的",
        "kernel 净耗时，对应 CUDA graph replay 下的真实成本；`eager` 列是含 Python/launch",
        "开销的墙钟单次耗时，对应 prefill（`run_model()` 对 prefill 一律走 eager）。",
        "",
        "| dtype | shape | M | K | kernel torch (us) | kernel triton (us) | kernel 加速比 | eager 加速比 | 受门 |",
        "|---|---|---:|---:|---:|---:|---:|---:|:--:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['dtype']} | {r['shape']} | {r['m']} | {r['k']} | "
            f"{r['torch_p50_us']:.2f} | {r['triton_p50_us']:.2f} | "
            f"{r['speedup_p50']:.2f}x | {r['eager_speedup']:.2f}x | {'✅' if r['gated'] else '—'} |"
        )
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=STAGE3_CONFIG_PATH)
    parser.add_argument("--output", type=Path,
                        default=_RESULT_DIR / "stage3-activation-quant-kernel.md")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    config = load_benchmark_config(args.config)
    return run(config, args.output, args.seed if args.seed is not None else config["seed"])


if __name__ == "__main__":
    raise SystemExit(main())
