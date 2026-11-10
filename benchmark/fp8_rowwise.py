"""RTX 5090 rowwise FP8 GEMM：首格固定 m16w4 比较 split-K 与 vLLM；--sweep 使用生产分档。

python -m benchmark.fp8_rowwise <新结果目录> [--sweep]
"""

import argparse
import hashlib
import itertools
import math
import statistics
from importlib.metadata import version
from pathlib import Path

from benchmark import fp8_gemm as protocol_fp8
from benchmark.fp8_vllm import VLLM_SM120_KERNEL_MARKER, VLLM_VERSION, load_vllm_rowwise
from benchmark.protocol import fingerprint_dataset, write_json_atomic, write_result_document

FIRST = {"scenario": "decode", "m": 16, "n": 4096, "k": 12288}
ROUNDS = 6


def reference_output(a, w, sa, sw):
    return (a.float() @ w.float().T) * sa[:, None] * sw[None, :]


def check_output(output, reference):
    return protocol_fp8.check_output(output, reference, *reference.shape)


def run_case(case, cutlass_mm, *, sweep, arms_mode="all"):
    import torch
    from torch.profiler import ProfilerActivity, profile

    with_cute, with_vllm = arms_mode in ("all", "cute"), arms_mode in ("all", "vllm")
    if with_cute:
        from operators.gemm.fp8 import fp8_gemm
        from operators.gemm.fp8.dispatch import _plan

    m, n, k = (case[key] for key in ("m", "n", "k"))
    if n % 16 or k % 16:
        raise ValueError("vLLM CUTLASS 对照要求 N/K 16 对齐")
    nw = protocol_fp8.copies_for(n * k, 32)
    na = protocol_fp8.copies_for(m * k, 8)
    reps = max(nw, na)
    acts = [(torch.randn(m, k, device="cuda") * 2).to(torch.float8_e4m3fn) for _ in range(na)]
    weights = [(torch.randn(n, k, device="cuda") * 0.05).to(torch.float8_e4m3fn) for _ in range(nw)]
    sa = protocol_fp8.SCALE_A * (0.5 + torch.rand(m, device="cuda"))
    sw = protocol_fp8.SCALE_B * (0.5 + torch.rand(n, device="cuda"))

    tile = splits = None
    if with_cute:
        tile, _, splits, _, _ = _plan(m, n, k, None, "sm120", None, torch.cuda.current_device())
        if not sweep and (tile, splits) != ("m16w4", 2):
            raise RuntimeError(f"首格生产分档已变化：{tile=}, {splits=}")
    tile_arg = None if sweep else "m16w4"
    split_args = ({"cute_auto": None} if sweep else {"cute_s1": 1, "cute_s2": 2}) if with_cute else {}
    arms = [*split_args, *(["vllm"] if with_vllm else [])]

    def call(arm, i):
        a, w = acts[i % na], weights[i % nw]
        if arm == "vllm":
            return cutlass_mm(a, w.T, sa, sw, torch.bfloat16)
        return fp8_gemm(a, w, sa, sw, torch.bfloat16, tile=tile_arg, version="sm120", splits=split_args[arm])

    errors = {arm: [] for arm in arms}
    for i in range(reps):
        ref = reference_output(acts[i % na], weights[i % nw], sa, sw)
        for arm in arms:
            errors[arm].append(check_output(call(arm, i), ref))
    for arm in arms:
        for i in range(reps):
            call(arm, i)
    marker = torch.ones(1, device="cuda")
    torch.cuda.synchronize()
    order = []
    permutations = list(itertools.permutations(arms))
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for r in range(ROUNDS):
            for arm in permutations[r % len(permutations)]:
                marker.fill_(r)
                for i in range(reps):
                    call(arm, i)
                order.append(arm)
        torch.cuda.synchronize()
    events = [
        {"name": e.name, "us": e.time_range.elapsed_us()}
        for e in sorted(prof.events(), key=lambda e: e.time_range.start)
        if e.device_type == torch.autograd.DeviceType.CUDA
    ]
    blocks = protocol_fp8.split_activities(events, order, reps)
    samples = {arm: [b["per_call_us"] for b in blocks if b["arm"] == arm] for arm in arms}
    median = {arm: statistics.median(times) for arm, times in samples.items()}
    names = {arm: sorted({e["name"] for b in blocks if b["arm"] == arm for e in b["activities"]}) for arm in arms}
    return {
        **case, "status": "ok", "production_tile": tile, "production_splits": splits,
        "max_normalized_error": {arm: max(v) for arm, v in errors.items()},
        "median_us": median, "samples_us": samples, "kernel_names": names, "blocks": blocks,
        "weight_copies": nw, "activation_copies": na, "reps_per_block": reps,
        **({
            "saved_us_vs_vllm": {arm: median["vllm"] - median[arm] for arm in split_args},
            "speedup_vs_vllm": {arm: median["vllm"] / median[arm] for arm in split_args},
        } if with_cute and with_vllm else {}),
    }


def verify_kernel_counts(row):
    # CUPTI 可能返回 mangled C++ 符号；SM120 wrapper 在两种名称中都可辨认。
    for block in row["blocks"]:
        arm = block["arm"]
        expected = VLLM_SM120_KERNEL_MARKER if arm == "vllm" else "kernel_cutlass"
        names = [event["name"] for event in block["activities"]]
        count = sum(expected in name for name in names)
        if count != row["reps_per_block"]:
            raise RuntimeError(f"{arm} 实际观察到 {count} 次 GEMM，预期 {row['reps_per_block']}；{set(names)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--sweep", action="store_true", help="比较生产 CuTe SM120 分档与 vLLM 的 42 个形状")
    # vLLM 新版本锁定的 torch 与项目不同，两臂只能分进程运行；此时失去同进程轮换顺序，需在报告中注明。
    parser.add_argument("--arms", choices=("all", "cute", "vllm"), default="all")
    parser.add_argument("--vllm-version", default=VLLM_VERSION)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    import torch

    cases = protocol_fp8.cases() if args.sweep else [FIRST]
    config = {
        "cases": cases, "seed": args.seed, "expected_vllm": args.vllm_version if args.arms != "cute" else None,
        "arms": args.arms,
        "cute_version": "sm120", "timing": "CUPTI sum of all GPU activities, us/call; rotating operands",
        "rounds": ROUNDS, "normalized_max_error_limit": protocol_fp8.REL_MAX_ERROR,
        "scale_a": "0.0125 * Uniform[0.5, 1.5)", "scale_b": "0.025 * Uniform[0.5, 1.5)",
    }
    root = Path(__file__).resolve().parents[1]
    inputs = ("benchmark/fp8_rowwise.py", "benchmark/fp8_vllm.py", "benchmark/fp8_gemm.py",
              "operators/gemm/fp8/dispatch.py", "operators/gemm/fp8/sm120.py", "operators/gemm/fp8/tiles.py")
    config["source_sha256"] = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in inputs}
    run = {"status": "running", "rows": []}
    path = args.output / "result.json"
    write_result_document(path, run, config=config, dataset_fingerprint=fingerprint_dataset(cases),
                          warmup=1, repeats=ROUNDS)
    case = None
    try:
        if not torch.cuda.is_available() or torch.cuda.get_device_name() != "NVIDIA GeForce RTX 5090":
            raise RuntimeError("需要 NVIDIA GeForce RTX 5090")
        if torch.cuda.get_device_capability() != (12, 0):
            raise RuntimeError("需要 SM120")
        cutlass_mm = load_vllm_rowwise(args.vllm_version) if args.arms != "cute" else None
        run.update(torch=torch.__version__,
                   vllm=version("vllm") if cutlass_mm is not None else None,
                   cutlass_dsl=version("nvidia-cutlass-dsl") if args.arms != "vllm" else None)
        torch.manual_seed(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        for case in cases:
            row = run_case(case, cutlass_mm, sweep=args.sweep, arms_mode=args.arms)
            run["rows"].append(row)
            verify_kernel_counts(row)
            write_json_atomic(path, run)
            print(case, row["median_us"], "saved_us_vs_vllm", row.get("saved_us_vs_vllm"), flush=True)
        if args.sweep and args.arms == "all":
            run["geomean_speedup_vs_vllm"] = {
                s: math.exp(statistics.mean(math.log(r["speedup_vs_vllm"]["cute_auto"])
                                            for r in run["rows"] if r["scenario"] == s))
                for s in protocol_fp8.SCENARIOS
            }
        run["status"] = "complete"
    except Exception as exc:
        run.update(status="failed", failed_case=case, error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json_atomic(path, run)


if __name__ == "__main__":
    main()
