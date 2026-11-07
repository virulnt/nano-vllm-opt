"""RTX 5090：同精度 tensorwise FP8 GEMM，CuTe 生产入口 vs torch._scaled_mm 默认算法。

Decode / Prefill 各 21 个 case，完整遍历 3 次。沿用 CUPTI GPU activity 总时长口径，
不含 host launch 开销，不声称所有轮换工作集都是冷 L2。
用法：python -m benchmark.fp8_gemm <新的结果目录>
"""

import argparse
import hashlib
import math
import statistics
import sys
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

# 直接运行脚本也使用本检出的生产入口，避免误导入其它安装版本。
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SHAPES = (
    (24576, 4096), (4096, 12288), (12288, 4096), (64, 4096),
    (4096, 4096), (8192, 4096), (1024, 4096),
)
SCENARIOS = {"decode": (1, 8, 16), "prefill": (128, 512, 2048)}
RUNS = 3
ROUNDS = 5
SCALE_A = 0.0125
SCALE_B = 0.025
REL_MAX_ERROR = 0.02


def cases():
    return [
        {"scenario": scenario, "m": m, "n": n, "k": k}
        for scenario, ms in SCENARIOS.items() for m in ms for n, k in SHAPES
    ]


def copies_for(nbytes, cap):
    return max(2, min(cap, -(-(256 << 20) // max(nbytes, 1))))


def summarize(rows):
    expected = {(c["scenario"], c["m"], c["n"], c["k"]) for c in cases()}
    keys = [(r["scenario"], r["m"], r["n"], r["k"]) for r in rows]
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("汇总必须包含完整的 42 个唯一 case，不能丢弃失败格或只取胜出形状")
    result = {}
    for scenario in SCENARIOS:
        speeds = [r["speedup"] for r in rows if r["scenario"] == scenario]
        if any(not math.isfinite(s) or s <= 0 for s in speeds):
            raise ValueError("加速比必须为有限正数")
        result[scenario] = {
            "cases": len(speeds),
            "geomean_speedup": math.exp(statistics.mean(math.log(s) for s in speeds)),
            "wins": sum(s > 1 for s in speeds),
            "worst_latency_regression_pct": max(0.0, max(1 / s - 1 for s in speeds)) * 100,
        }
    return result


def aggregate(runs):
    if len(runs) != RUNS or any(r["status"] != "complete" for r in runs):
        raise ValueError("必须完成 3 遍才能生成最终汇总")
    for run in runs:
        summarize(run["rows"])
    rows = []
    for case in cases():
        samples = [next(r for r in run["rows"] if all(r[k] == v for k, v in case.items())) for run in runs]
        rows.append({
            **case,
            **{k: statistics.median(r[k] for r in samples) for k in ("ours_us", "cublas_us", "speedup")},
            "run_speedups": [r["speedup"] for r in samples],
        })
    return {"rows": rows, "summary": summarize(rows)}


def split_activities(activities, order, reps):
    """fill 仅用作 GPU 分段标记；保留每个操作的全部 kernel / memcpy，不只取主 GEMM。"""
    segments = []
    for event in activities:
        if "fill" in event["name"].lower():
            segments.append([])
        elif segments:
            segments[-1].append(event)
        else:
            raise RuntimeError("标记前出现 GPU activity，无法可靠分段")
    if len(segments) != len(order) or any(not s for s in segments):
        raise RuntimeError(f"CUPTI 分段无效：{len(segments)} 段，期望 {len(order)} 段")
    blocks = []
    for arm, events in zip(order, segments):
        total = sum(e["us"] for e in events)
        if not math.isfinite(total) or total <= 0:
            raise RuntimeError("CUPTI GPU 时长无效")
        blocks.append({"arm": arm, "per_call_us": total / reps, "activities": events})
    return blocks


def check_output(out, ref, m, n):
    import torch

    if out.shape != (m, n) or out.dtype != torch.bfloat16:
        raise RuntimeError(f"输出契约错误：shape={tuple(out.shape)}, dtype={out.dtype}")
    err = ((out.float() - ref).abs().max() / ref.abs().max().clamp_min(1e-6)).item()
    if not math.isfinite(err) or err > REL_MAX_ERROR:
        raise RuntimeError(f"与共同 FP32 reference 不符：normalized_max_error={err}")
    return err


def run_case(case, run_index):
    import torch
    from torch.profiler import ProfilerActivity, profile

    from operators.gemm.fp8 import fp8_gemm

    m, n, k = (case[key] for key in ("m", "n", "k"))
    nw, na = copies_for(n * k, 32), copies_for(m * k, 8)
    w = [(torch.randn(n, k, device="cuda") * 0.05).to(torch.float8_e4m3fn) for _ in range(nw)]
    a = [(torch.randn(m, k, device="cuda") * 2).to(torch.float8_e4m3fn) for _ in range(na)]
    # 数值从同一 FP32 scalar 展开，CuTe 仍走真实 per-token/per-channel 入口。
    ta = torch.tensor(SCALE_A, device="cuda", dtype=torch.float32)
    tb = torch.tensor(SCALE_B, device="cuda", dtype=torch.float32)
    sa, sw = ta.expand(m).contiguous(), tb.expand(n).contiguous()
    marker = torch.zeros(1, device="cuda")
    reps = max(nw, na)

    def ours(i):
        return fp8_gemm(a[i % na], w[i % nw], sa, sw, torch.bfloat16)

    def cublas(i):
        return torch._scaled_mm(
            a[i % na], w[i % nw].t(), scale_a=ta, scale_b=tb,
            out_dtype=torch.bfloat16, use_fast_accum=False,
        )

    checks = []
    for i in range(reps):
        ref = (a[i % na].float() @ w[i % nw].float().t()) * ta * tb
        checks.append({name: check_output(fn(i), ref, m, n) for name, fn in (("ours", ours), ("cublas", cublas))})
    del ref
    for i in range(reps):
        ours(i)
        cublas(i)
    marker.fill_(-1)
    torch.cuda.synchronize()

    order = []
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for r in range(ROUNDS):
            # 跨完整遍历也交换先后，避免每遍总由同一实现先启动。
            arms = ["ours", "cublas"] if (r + run_index) % 2 == 0 else ["cublas", "ours"]
            for arm in arms + ["ours_ctl"]:
                marker.fill_(r)
                fn = cublas if arm == "cublas" else ours
                for i in range(reps):
                    fn(i)
                order.append(arm)
        torch.cuda.synchronize()
    activities = [
        {"name": e.name, "us": e.time_range.elapsed_us()}
        for e in sorted(prof.events(), key=lambda e: e.time_range.start)
        if e.device_type == torch.autograd.DeviceType.CUDA
    ]
    blocks = split_activities(activities, order, reps)
    per = {arm: [b["per_call_us"] for b in blocks if b["arm"] == arm] for arm in ("ours", "cublas", "ours_ctl")}
    paired_speedups = [c / o for o, c in zip(per["ours"], per["cublas"])]
    return {
        **case, "status": "ok", "reps_per_block": reps,
        "rotation": {"weight_copies": nw, "activation_copies": na,
                     "weight_bytes": nw * n * k, "activation_bytes": na * m * k,
                     "cold_l2_guaranteed": False},
        "correctness": checks,
        "ours_us": statistics.median(per["ours"]), "cublas_us": statistics.median(per["cublas"]),
        "speedup": statistics.median(paired_speedups), "paired_speedups": paired_speedups,
        "control_ratios": [c / o for c, o in zip(per["ours_ctl"], per["ours"])],
        "kernel_names": {
            arm: sorted({e["name"] for b in blocks if b["arm"] == arm for e in b["activities"]})
            for arm in ("ours", "cublas")
        },
        "blocks": blocks,
    }


def print_summary(summary):
    for scenario, row in summary.items():
        print(f"{scenario:7s}  geomean={row['geomean_speedup']:.4f}x  "
              f"wins={row['wins']}/{row['cases']}  "
              f"worst latency regression={row['worst_latency_regression_pct']:.2f}%", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="新的结果目录，拒绝覆盖已有目录")
    parser.add_argument("--seed", type=int, default=20261113)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"结果目录已存在，拒绝覆盖：{args.output}")

    import torch

    from benchmark.protocol import fingerprint_dataset, write_json_atomic, write_result_document

    if not torch.cuda.is_available():
        raise RuntimeError("需要 CUDA 和 RTX 5090；本脚本不会回退到 CPU 或其他设备")
    if torch.cuda.get_device_name() != "NVIDIA GeForce RTX 5090" or torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError(f"本实验固定 RTX 5090，当前设备为 {torch.cuda.get_device_name()}")
    # FP32 oracle 不走 TF32；baseline 明确关闭 fast accumulation。
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config = {
        "seed": args.seed, "runs": RUNS, "rounds_per_case": ROUNDS, "cases": cases(),
        "scale_a": SCALE_A, "scale_b": SCALE_B, "normalized_max_error_limit": REL_MAX_ERROR,
        "input_dtype": "float8_e4m3fn", "accumulator_dtype": "float32", "output_dtype": "bfloat16",
        "baseline": "torch._scaled_mm CUDA scalar-scale default algorithm; use_fast_accum=False",
        "baseline_verification": "Inspect recorded cublas kernel_names before claiming cuBLASLt results",
        "timing": "CUPTI sum of all GPU activities per block / calls; excludes marker and host overhead",
        "warmup": "one complete operand rotation after checking every used operand pair",
        "rotation": {"target_bytes": 256 << 20, "weight_cap": 32, "activation_cap": 8},
        "speedup": "cublas_us / ours_us, median of 5 paired rounds; final per-case median of 3 runs",
        "summary": "unweighted geometric mean per scenario; regression means latency increase vs baseline",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in (
            "operators/gemm/fp8/dispatch.py", "operators/gemm/fp8/sm120.py",
            "operators/gemm/fp8/sm80.py", "operators/gemm/fp8/tiles.py",
            "operators/common/argmax.py", "operators/common/launch.py")},
        "cutlass_dsl_version": version("nvidia-cutlass-dsl"),
    }
    args.output.mkdir(parents=True, exist_ok=False)
    fingerprint = fingerprint_dataset(cases())
    runs = []
    for run_index in range(RUNS):
        seed = args.seed + run_index
        torch.manual_seed(seed)
        run = {"status": "running", "run": run_index + 1, "seed": seed, "rows": [],
               "started_at": datetime.now(UTC).isoformat()}
        path = args.output / f"run-{run_index + 1:02d}.json"
        write_result_document(path, run, config={**config, "seed": seed},
                              dataset_fingerprint=fingerprint, warmup=1, repeats=ROUNDS)
        for case in cases():
            try:
                row = run_case(case, run_index)
            except Exception as exc:
                run["status"] = "failed"
                run["rows"].append({**case, "status": "failed", "error": f"{type(exc).__name__}: {exc}"})
                write_json_atomic(path, run)
                raise
            run["rows"].append(row)
            write_json_atomic(path, run)
            print(f"run={run_index + 1} {case} ours={row['ours_us']:.3f}us "
                  f"baseline={row['cublas_us']:.3f}us speedup={row['speedup']:.4f}x", flush=True)
        run.update(status="complete", summary=summarize(run["rows"]),
                   finished_at=datetime.now(UTC).isoformat())
        write_json_atomic(path, run)
        print_summary(run["summary"])
        runs.append(run)
    result = {"status": "complete", **aggregate(runs),
              "aggregation": config["speedup"], "baseline_verification": config["baseline_verification"]}
    write_result_document(args.output / "summary.json", result, config=config,
                          dataset_fingerprint=fingerprint, warmup=1, repeats=RUNS)
    print("FINAL (inspect baseline kernel names before using cuBLASLt label)", flush=True)
    print_summary(result["summary"])


if __name__ == "__main__":
    main()
