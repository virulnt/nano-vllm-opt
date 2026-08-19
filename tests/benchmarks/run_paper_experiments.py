"""按 §11.5 的本机契约依次跑论文实验，落盘走 protocol 的结果 + manifest 对。

这不是新的 benchmark 框架，只是把 ``paper_workloads``（请求列表）与 ``paper_bench``
（GPU 运行层）接起来的调度壳：选 workload、定规模、轮转策略、写结果。判定与渲染
全部复用 ``bench_prefix_cache`` 的 ``compare_policies`` / ``classify_comparison`` /
``format_comparison``。

本机条件（§11.5，不在这里重新论证）：Qwen3-4B compressed-tensors W8A8 + INT8 KV、
CUDA Graph 开、TP=1、关 PagedEviction、关投机、batch=1、每请求输出 1 token。
容量不是自变量——``num_kvcache_blocks`` 由 ModelRunner 按实测显存无条件覆盖，因此
每格把**实际块数与工作集块数**一起报，读者据此还原等价容量与压力。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests.benchmarks import protocol
from tests.benchmarks.bench_prefix_cache import (
    classify_comparison,
    compare_policies,
    format_comparison,
)
from tests.benchmarks.paper_bench import PAPER_POLICIES, run_paper_group
from tests.benchmarks.paper_workloads import (
    PAPER_COLD_START,
    PaperRequestList,
    build_quality_requests,
    build_trace_a_requests,
    build_wikiqa_requests,
    load_quality_corpus,
    load_trace_a_records,
    load_wikiqa_corpus,
    scaled_warmup,
)

DEFAULT_MODEL = Path.home() / "huggingface" / "w8a8-controlled-llmc-scale-a0.8" / "gptq-a0.8"
CORPUS_CACHE = _REPO_ROOT / "data" / "prefix_cache" / "paper_reproduction" / "corpus"
RESULT_DIR = _REPO_ROOT / "data" / "prefix_cache" / "paper_reproduction"

#: `max_model_len` 必须容得下最长的一条 prompt，否则那一组按 §11.5 判废——**不截断**。
#: QuALITY 实测最长 8,458 token（3,072 条里 24 条超过 8,192），因此默认提到 12,288；
#: 模型的 `max_position_embeddings` 是 40,960，装得下。提上限会略微压缩 KV 池，
#: 实际块数由每次运行读出来报，不预设。
DEFAULT_MAX_MODEL_LEN = 12288

ENGINE_KWARGS = {
    "enforce_eager": False,
    "gpu_memory_utilization": 0.9,
    "kv_eviction_min_retained_tokens": None,
    "kvcache_block_size": 16,
    "max_model_len": DEFAULT_MAX_MODEL_LEN,
    "max_num_batched_tokens": DEFAULT_MAX_MODEL_LEN,
    "max_num_seqs": 64,
    "operator_backend": "cutlass",
    "speculative": False,
    "tensor_parallel_size": 1,
}


def build_request_list(workload: str, *, windows: int, limit: int | None) -> PaperRequestList:
    """按 workload 取语料并构造请求列表。缩减只按整窗口（QA）或前缀（Trace A）。"""
    if workload == "quality":
        return build_quality_requests(load_quality_corpus(CORPUS_CACHE), windows=windows)
    if workload == "wikiqa":
        return build_wikiqa_requests(load_wikiqa_corpus(CORPUS_CACHE), windows=windows)
    if workload == "trace_a":
        return build_trace_a_requests(load_trace_a_records(), limit=limit)
    raise ValueError(f"未知 workload: {workload!r}")


def warmup_for(request_list: PaperRequestList) -> int:
    """QA 两套按论文全量统计；Trace A 前 20,000 条只捂热，缩减时按同比例缩。"""
    if request_list.workload != "trace_a":
        return 0
    return scaled_warmup(
        total_original=request_list.scaled_from,
        warmup_original=PAPER_COLD_START,
        total_local=len(request_list.prompts),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", required=True, choices=("quality", "wikiqa", "trace_a"))
    parser.add_argument("--windows", type=int, default=6, help="QA 的采样窗口数；论文是 6")
    parser.add_argument("--limit", type=int, default=None, help="Trace A 的前缀条数；None = 全量")
    parser.add_argument("--policies", default=",".join(PAPER_POLICIES))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--output-tokens", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=DEFAULT_MAX_MODEL_LEN)
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--tag", default="", help="结果文件名后缀，用于区分重复轮次")
    args = parser.parse_args(argv)

    policies = tuple(p.strip() for p in args.policies.split(",") if p.strip())
    engine_kwargs = {
        **ENGINE_KWARGS,
        "max_model_len": args.max_model_len,
        "max_num_batched_tokens": args.max_model_len,
    }

    print(f"[1/3] 构造 {args.workload} 请求列表 …", flush=True)
    request_list = build_request_list(args.workload, windows=args.windows, limit=args.limit)
    warmup_requests = warmup_for(request_list)
    print(
        f"      {len(request_list.prompts)} 条（论文规模 {request_list.scaled_from}，"
        f"scaled={request_list.is_scaled}），血缘={request_list.lineage}，"
        f"warmup={warmup_requests}，指纹={request_list.fingerprint[:16]}",
        flush=True,
    )

    print(f"[2/3] 跑 {len(policies)} 档策略：{', '.join(policies)} …", flush=True)
    started = time.time()
    out = run_paper_group(
        request_list,
        model_path=args.model,
        quantization="w8a8_int8",
        kvcache_dtype="int8",
        policies=policies,
        batch_size=args.batch_size,
        output_tokens=args.output_tokens,
        warmup_requests=warmup_requests,
        engine_kwargs=engine_kwargs,
    )
    elapsed = time.time() - started
    capacity, rows = out["capacity"], out["rows"]
    print(f"      完成，用时 {elapsed / 60:.1f} min", flush=True)

    # 每格补上 workload / pressure，compare_policies 按这两个键配对
    for row in rows:
        row.setdefault("workload", args.workload)
        row.setdefault("pressure", capacity.get("pressure"))

    comparisons = {
        f"{base}_to_{cand}": compare_policies(rows, baseline=base, candidate=cand)
        for base, cand in (("legacy", "lru"), ("lru", "dbl"), ("dbl", "arc"), ("lru", "arc"))
        if base in policies and cand in policies
    }
    payload = {
        "capacity": capacity,
        "rows": rows,
        "comparisons": comparisons,
        "classifications": {k: classify_comparison(v) for k, v in comparisons.items()},
    }

    suffix = f"_{args.tag}" if args.tag else ""
    result_path = RESULT_DIR / f"paper_{args.workload}{suffix}.json"
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    config = {
        "benchmark": "run_paper_experiments",
        "workload": args.workload,
        "policies": list(policies),
        "batch_size": args.batch_size,
        "output_tokens": args.output_tokens,
        "warmup_requests": warmup_requests,
        "engine_kwargs": engine_kwargs,
        "kvcache_dtype": "int8",
        "quantization": "w8a8_int8",
        "model": args.model,
        "elapsed_s": round(elapsed, 1),
        **request_list.manifest_fields(),
        **{f"capacity_{k}": v for k, v in capacity.items() if k != "trace_fingerprint"},
    }
    protocol.write_result_document(
        result_path,
        payload,
        config=config,
        dataset_fingerprint=request_list.fingerprint,
        warmup=warmup_requests,
        repeats=1,
    )

    print(f"\n[3/3] 结果 {result_path}")
    print(f"      manifest {protocol.manifest_path_for(result_path)}")
    print(
        f"\nKV 池 {capacity['kv_blocks']} 块 = {capacity['kv_capacity_tokens']:,} token；"
        f"工作集 {capacity['working_set_blocks']:,} 块；压力 {capacity['pressure']:.1f}x"
    )
    print(
        f"prompt token 合计 {capacity['total_prompt_tokens']:,}，最长 {capacity['max_prompt_tokens']}，"
        f"max_model_len {capacity['max_model_len']}"
    )
    for row in rows:
        if row.get("status") != "ok":
            print(f"  {row['policy']:7s} 判废：{row.get('status')}")
            continue
        print(
            f"  {row['policy']:7s} 复用捕获率 {row['reuse_capture_ratio']:.3%}  "
            f"实测 prefill {row['prefill_tokens_per_request']:.1f} tok/req  "
            f"mean/p50 TTFT {row['mean_ttft_s']:.4f}/{row['ttft_p50_s']:.4f}s  "
            f"抢占 {row.get('preemptions')}  "
            f"残差 {row['prefill_residual_tokens']}"
        )
    for name, comparison in comparisons.items():
        base, cand = name.split("_to_")
        print(format_comparison(
            comparison, title=f"{base} → {cand}", baseline=base, candidate=cand,
            verdict=payload["classifications"][name],
        ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
