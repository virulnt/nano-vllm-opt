"""在同一 Qwen3.5-9B 引擎内只替换 W8A8 GEMM（CuTe / vLLM 0.32），每臂单独启动一个进程。

关闭 MTP；两臂须在与 vLLM wheel 匹配的同一 torch 环境中运行。
"""

import argparse
import json
import math
import random
import statistics
from importlib.metadata import version
from pathlib import Path

from benchmark.fp8_vllm import SUPPORTED_VLLM_TORCH, VLLM_VERSION, load_vllm_rowwise
from benchmark.protocol import fingerprint_dataset, manifest_path_for, write_result_document
from benchmark.replay import Request, artifact, engine_for, replay, resolved_engine_config


def workload(args):
    rng = random.Random(args.seed)

    def make_batch():
        return [
            Request(0.0, [rng.randrange(1024, 8192) for _ in range(args.input_tokens)], args.output_tokens)
            for _ in range(args.batch)
        ]

    return [make_batch() for _ in range(args.warmup)], [make_batch() for _ in range(args.repeats)]


def summary(rows):
    values = {}
    for metric in ("ttft_s", "tpot_s"):
        samples = sorted(row[metric] * 1000 for row in rows)
        values[f"{metric[:-2]}_ms"] = {
            "samples": len(samples),
            "p50": statistics.median(samples),
            "p95": samples[math.ceil(0.95 * len(samples)) - 1],
        }
    return values


def profile_kernels(engine, plan, params, timeout, arm):
    import torch
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        replay(engine, plan, params, timeout)
        torch.cuda.synchronize()
    names = sorted({
        event.name for event in prof.events()
        if event.device_type == torch.autograd.DeviceType.CUDA
    })
    markers = {"cute": "operatorsgemmfp8sm120Fp8GemmKernel", "vllm": "enable_sm120_family"}
    unexpected = [marker for other, marker in markers.items() if other != arm]
    if not any(markers[arm] in name for name in names) or any(
        marker in name for marker in unexpected for name in names
    ):
        raise RuntimeError(f"实际 GPU kernel 与 {arm} 不一致: {names}")
    return names


def run(args):
    import torch

    from myvllm import SamplingParams
    from myvllm.layers import linear

    torch.manual_seed(args.seed)
    warmup, plans = workload(args)
    digest = fingerprint_dataset(
        {"phase": phase, "trial": index, "batch": [vars(req) for req in plan]}
        for phase, batches in (("warmup", warmup), ("measure", plans))
        for index, plan in enumerate(batches)
    )
    settings = {
        "quantization": "w8a8_fp8",
        "w8a8_producer_fusion": True,
        "speculative_method": None,
        "enforce_eager": args.eager,
        "enable_prefix_cache": False,
        "preemption_recovery": "recompute",
        "max_model_len": args.input_tokens + args.output_tokens,
        "max_num_seqs": args.batch,
        "max_num_batched_tokens": max(args.batch * args.input_tokens, args.input_tokens + args.output_tokens),
        "num_kvcache_blocks": args.batch * (math.ceil((args.input_tokens + args.output_tokens) / 16) + 2),
    }
    config = {
        "vllm_baseline": VLLM_VERSION, "arm": args.arm, "model": str(args.model.resolve()), "seed": args.seed,
        "batch": args.batch, "input_tokens": args.input_tokens, "output_tokens": args.output_tokens,
        "sampling": {"temperature": 0, "ignore_eos": True}, "engine_requested": settings,
    }
    result = {"arm": args.arm, "input_hash": digest, "records": [], "trials": []}
    stage = "backend"
    engine = None
    try:
        config["packages"] = {
            name: version(name) for name in ("flashinfer-python", "nvidia-cutlass-dsl", "transformers")
        }
        if torch.__version__.split('+')[0] != SUPPORTED_VLLM_TORCH[VLLM_VERSION]:
            raise RuntimeError(f'vLLM {VLLM_VERSION} 与当前 {torch.__version__=} 不匹配，两臂必须使用同一环境')
        if args.arm == 'vllm':
            config['packages']['vllm'] = version('vllm')
            if version('vllm').split('+')[0] != VLLM_VERSION:
                raise RuntimeError(f"要求 vLLM {VLLM_VERSION}，实际为 {version('vllm')}")

        def vllm_gemm(a, w, scale_a, scale_w, *, out_dtype):
            # 预防上游 wrapper 对未对齐形状改用 Triton。
            if w.shape[0] % 16 or w.shape[1] % 16:
                raise ValueError(f"vLLM CUTLASS 要求 N、K 按 16 对齐，权重 shape={tuple(w.shape)}")
            return cutlass_mm(a, w.T, scale_a, scale_w, out_dtype=out_dtype)

        if args.arm == "vllm":
            cutlass_mm = load_vllm_rowwise(VLLM_VERSION)
            # CUDA graph 在 Engine 初始化中捕获，替换必须发生在构造前。
            linear.fp8_gemm = vllm_gemm

        def params(length):
            return SamplingParams(temperature=0, max_tokens=length, ignore_eos=True)

        stage = "engine"
        engine = engine_for(config["model"], settings)
        config["engine"] = resolved_engine_config(engine.config)
        stage = "warmup"
        for plan in warmup:
            replay(engine, plan, params, args.timeout)
        torch.cuda.synchronize()
        stage = "measure"
        for index, plan in enumerate(plans):
            rows, diagnostics = [], {}
            result["trials"].append({"trial": index, "diagnostics": diagnostics, "requests": rows})
            before = engine.scheduler.stats.scheduled_draft_tokens
            replay(engine, plan, params, args.timeout, records=rows, diagnostics=diagnostics, record_token_ids=True)
            diagnostics['draft_tokens_scheduled'] = engine.scheduler.stats.scheduled_draft_tokens - before
            diagnostics['output_tok_s'] = sum(r['num_output_tokens'] for r in rows) / max(r['completed_at_s'] for r in rows)
            for row in rows:
                deliveries = row["token_delivery_offsets_s"]
                if row['num_output_tokens'] != args.output_tokens or row["num_preemptions"]:
                    raise RuntimeError(f"生成长度、逐 token 交付或抢占不符合对照预期: {row}")
                row["trial"] = index
                row["tpot_s"] = (deliveries[-1] - deliveries[0]) / (args.output_tokens - 1)
                result["records"].append(row)
        stage = "verify_kernel"
        result["kernel_names"] = profile_kernels(engine, warmup[-1], params, args.timeout, args.arm)
        result.update(status="ok", summary=summary(result["records"]))
        result['summary']['output_tok_s_p50'] = statistics.median(t['diagnostics']['output_tok_s'] for t in result['trials'])
    except Exception as exc:
        result.update(status="error", stage=stage, error=repr(exc))
        write_result_document(args.out, result, config=config, dataset_fingerprint=digest)
        raise
    finally:
        if engine is not None:
            engine.exit()

    write_result_document(args.out, result, config=config, artifact_path=artifact(args.model),
                          dataset_fingerprint=digest, warmup=args.warmup, repeats=args.repeats)
    print(json.dumps(result["summary"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--arm", choices=("cute", "vllm"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--input-tokens", type=int, default=512)
    parser.add_argument("--output-tokens", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    if min(args.batch, args.input_tokens, args.warmup, args.repeats, args.timeout) <= 0 or args.output_tokens < 2:
        parser.error("batch/input-tokens/warmup/repeats/timeout 必须为正，output-tokens 至少为 2")
    if args.out.exists() or manifest_path_for(args.out).exists():
        raise FileExistsError(args.out)
    run(args)


if __name__ == "__main__":
    main()
