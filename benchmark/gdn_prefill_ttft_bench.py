"""量化 Qwen3.5-4B 的 GDN 预填充 TTFT 基准；每个长度/缓存/后端臂独立子进程。

统计请求入队到首个 token 可见的墙钟时间。缓存开启档使用唯一随机 prompt，
强制走完整预填充和前向中途导出，不把缓存命中造成的少算混作后端加速。
GPU 子进程自行获取共享 flock；父进程不持锁，避免子进程继承锁而死锁。
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GPU_LOCK = "/home/wangjinxi/.cache/nano-vllm-opt/kaluga-gpu.lock"
ARMS = {"flashinfer": ("flashinfer", "cuda")}


def percentile(values, p):
    """样本排序后线性插值，保留小样本 p10/p90 的确定口径。"""
    ordered = sorted(values)
    pos = (len(ordered) - 1) * p
    lo = int(pos)
    return ordered[lo] + (ordered[min(lo + 1, len(ordered) - 1)] - ordered[lo]) * (pos - lo)


def worker(spec_path):
    """锁内建引擎、预热并测量，结果通过公共 protocol 原子落盘。"""
    import torch

    from benchmark.protocol import fingerprint_dataset, write_result_document
    from myvllm import LLM, SamplingParams
    from myvllm.models.qwen3_5 import Qwen3_5GatedDeltaNet

    spec = json.loads(Path(spec_path).read_text())
    core, conv = ARMS[spec["arm"]]
    config = {"model": spec["model"], "max_num_batched_tokens": 8192,
                  "max_num_seqs": 1, "max_model_len": 8193, "gpu_memory_utilization": 0.85,
                  "kvcache_block_size": 256, "kvcache_dtype": "fp8_per_token_head",
                  "attention_backend": "flashinfer", "operator_backend": "cutlass", "enforce_eager": True,
                  "enable_prefix_cache": spec["prefix_cache"], "hybrid_state_host_bytes": 0,
                  "hybrid_state_cache_slots": 6, "hybrid_state_cache_interval": 256,
                  "gdn_prefill_core_backend": core, "gdn_prefill_conv_backend": conv,
                  "w8a8_fp8_gemm_backend": "cute", "w8a8_fp8_producer_backend": "cuda"}
    torch.manual_seed(spec["seed"])
    engine = LLM(**config)
    try:
        modules = [m for m in engine.model_runner.model.modules() if isinstance(m, Qwen3_5GatedDeltaNet)]
        observed = sorted({(m.prefill_core_backend, m.prefill_conv_backend) for m in modules})
        if not modules or observed != [(core, conv)]:
            raise RuntimeError(f"实际 GDN 后端不符：{observed}")
        index = engine.scheduler.hybrid_state_index
        stats = None if index is None else index.stats
        rng = random.Random(spec["seed"])
        prompts = [[rng.randrange(1000, 16000) for _ in range(spec["length"])]
                   for _ in range(spec["warmup"] + spec["repeats"])]
        sampling = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
        records = []
        for sample, prompt in enumerate(prompts):
            exports_before = 0 if stats is None else stats.export_published
            hits_before = 0 if stats is None else stats.hits
            torch.cuda.synchronize()
            start = time.perf_counter()
            engine.add_request(prompt, sampling)
            token = None
            steps = 0
            while not engine.is_finished():
                outputs, _, _ = engine.step()
                steps += 1
                for _, ids, _ in outputs:
                    if ids:
                        if token is not None or len(ids) != 1:
                            raise RuntimeError("单 token 测量返回了额外生成 token")
                        token = ids[0]
            torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - start) * 1000
            exports = 0 if stats is None else stats.export_published - exports_before
            hits = 0 if stats is None else stats.hits - hits_before
            if token is None or hits != 0:
                raise RuntimeError(f"TTFT 样本无 token 或意外命中前缀：token={token}, hits={hits}")
            if spec["prefix_cache"] and exports <= 0:
                raise RuntimeError("缓存开启样本没有前向中途导出，不能代表导出全链路")
            record = {"sample": sample, "warmup": sample < spec["warmup"], "ttft_ms": elapsed_ms,
                      "exports": exports, "hits": hits, "steps": steps, "first_token": token}
            records.append(record)
            print(json.dumps(record), flush=True)
        measured = [r["ttft_ms"] for r in records if not r["warmup"]]
        result = {"arm": spec["arm"], "length": spec["length"], "prefix_cache": spec["prefix_cache"],
                  "observed_backends": observed, "median_ms": statistics.median(measured),
                  "p10_ms": percentile(measured, .1), "p90_ms": percentile(measured, .9),
                  "samples": records, "gpu": torch.cuda.get_device_name(), "engine_config": config}
        write_result_document(spec["result"], result, config={**spec, "engine": config},
                              artifact_path=spec["model"],
                              dataset_fingerprint=fingerprint_dataset([{"tokens": p} for p in prompts]),
                              warmup=spec["warmup"], repeats=spec["repeats"])
        print(json.dumps({k: v for k, v in result.items() if k not in ("samples", "engine_config")}), flush=True)
    finally:
        engine.exit()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=str(Path.home() / "huggingface/Qwen3.5-4B-W8A8-FP8"))
    parser.add_argument("--lengths", type=int, nargs="+", default=[512, 2048, 8192])
    parser.add_argument("--prefix-cache", choices=("both", "on", "off"), default="both")
    parser.add_argument("--arms", choices=tuple(ARMS), nargs="+", default=list(ARMS))
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--seed", type=int, default=905)
    parser.add_argument("--output", type=Path, default=ROOT / "data/gdn-prefill-ttft")
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--gpu-lock", default=GPU_LOCK, help="子进程持有的共享 GPU flock 路径（远端机器与本机不同）")
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    if args.repeats < 1 or args.warmup < 1 or any(n < 257 or n > 8192 for n in args.lengths):
        parser.error("repeats/warmup 必须为正，prompt 长度在 257..8192")
    args.output.mkdir(parents=True, exist_ok=True)
    caches = [False, True] if args.prefix_cache == "both" else [args.prefix_cache == "on"]
    results, failures = [], []
    for length in args.lengths:
        for cache in caches:
            for arm in args.arms:
                cell = args.output / f"L{length}_cache{int(cache)}_{arm}"
                cell.mkdir(exist_ok=True)
                result_path = cell / "result.json"
                spec = {"arm": arm, "length": length, "prefix_cache": cache, "model": str(Path(args.model).expanduser()),
                            "warmup": args.warmup, "repeats": args.repeats, "seed": args.seed,
                            "result": str(result_path.resolve())}
                spec_path = cell / "spec.json"
                spec_path.write_text(json.dumps(spec, indent=2))
                command = ["flock", args.gpu_lock, sys.executable, "-u", str(Path(__file__).resolve()), "--worker", str(spec_path.resolve())]
                print(f"RUN L={length} prefix_cache={cache} arm={arm}", flush=True)
                with (cell / "worker.log").open("w") as log:
                    completed = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
                if completed.returncode or not result_path.exists():
                    failures.append({"length": length, "prefix_cache": cache, "arm": arm,
                                     "returncode": completed.returncode, "log": str(cell / "worker.log")})
                    print(f"FAIL {failures[-1]}", flush=True)
                    continue
                result = json.loads(result_path.read_text())
                results.append(result)
                print(f"RESULT L={length} cache={cache} arm={arm} median={result['median_ms']:.3f} "
                      f"p10={result['p10_ms']:.3f} p90={result['p90_ms']:.3f} ms", flush=True)
    # 每格结果已带 manifest；汇总仅引用这些原始产物，不构造第二套身份格式。
    print(json.dumps({"completed": len(results), "failures": failures}), flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
