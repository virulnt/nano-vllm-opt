"""Qwen3-4B 的 FP16/INT8/FP8 KV Cache 质量矩阵。

数值保真度用 cache-aware 分块 logits，令后续 chunk 真正回读量化 KV；
GSM8K 与 passkey needle 则分别覆盖贪心生成与长上下文 decode 回读。三档固定使用
同一份原精度权重，隔离 KV payload dtype 的影响。


测试入口：
    uv run pytest tests/benchmarks -q
"""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tests.benchmarks.quality_utils import fingerprint_chunks, load_corpus_chunks
from tests.benchmarks.fidelity_gate import compute_fidelity
from tests.benchmarks.metrics import abs_delta, parse_metric_key, recovery_pct
from tests.benchmarks.protocol import fingerprint_dataset, write_result_document
from tests.benchmarks.subprocess_quant import WorkerRequest, run_worker
from tests.benchmarks.needle_probe import DEPTHS
TASKS = (
    {"name": "gsm8k", "num_fewshot": 5, "metric": "exact_match,flexible-extract"},
    {"name": "arc_challenge", "num_fewshot": 25, "metric": "acc_norm,none"},
    {"name": "hellaswag", "num_fewshot": 10, "metric": "acc_norm,none"},
)
PROFILE_LIMIT = {"smoke": 30, "regression": 300, "release": None}

KV_DTYPES = ("fp16", "int8_per_token_head", "fp8_per_token_head")
_GSM8K = next(task for task in TASKS if task["name"] == "gsm8k")


def parse_lengths(value: str) -> list[int]:
    """Parse a non-empty, duplicate-free comma-separated context-length list.

    Args:
        value: Comma-separated positive integer context lengths.

    Returns:
        Context lengths in the caller-provided order.

    Raises:
        ValueError: If a length is invalid or duplicated.
    """
    try:
        lengths = [int(item) for item in value.split(",")]
    except ValueError as exc:
        raise ValueError(f"--needle-lengths 必须是逗号分隔正整数，实际是 {value!r}") from exc
    if not lengths or any(length <= 0 for length in lengths) or len(set(lengths)) != len(lengths):
        raise ValueError(f"--needle-lengths 必须是无重复正整数，实际是 {value!r}")
    return lengths


def build_gsm8k_rows(scores: dict[str, dict]) -> list[dict]:
    """Align GSM8K scores to the FP16-KV baseline without hiding deltas.

    Args:
        scores: Mapping from KV dtype to one lm-eval GSM8K result object.

    Returns:
        One row per KV dtype, with the FP16 row as the comparison baseline.
    """
    metric = _GSM8K["metric"]
    baseline = parse_metric_key(scores["fp16"]["gsm8k"], metric)
    rows = []
    for dtype in KV_DTYPES:
        score = parse_metric_key(scores[dtype]["gsm8k"], metric)
        rows.append(
            {
                "kvcache_dtype": dtype,
                "score": score,
                "delta_vs_fp16": abs_delta(baseline, score),
                "recovery_vs_fp16_pct": recovery_pct(baseline, score),
            }
        )
    return rows


def _fidelity_config(args: argparse.Namespace, dtype: str, out_path: str) -> dict:
    return {
        "num_chunks": args.num_chunks,
        "chunk_len": args.chunk_len,
        "chunk_size": args.chunk_size,
        "split": args.split,
        "kvcache_dtype": dtype,
        "out_path": out_path,
    }


def run_fidelity(model: str, args: argparse.Namespace) -> dict:
    """Run FP16-KV vs each 8-bit KV logits comparison in isolated workers."""
    results = {}
    with tempfile.TemporaryDirectory() as root:
        baseline = run_worker(
            WorkerRequest("dump_logits", model, None, _fidelity_config(args, "fp16", f"{root}/fp16.pt")),
            f"{root}/fp16",
        )
        for dtype in KV_DTYPES[1:]:
            candidate = run_worker(
                WorkerRequest("dump_logits", model, None, _fidelity_config(args, dtype, f"{root}/{dtype}.pt")),
                f"{root}/{dtype}",
            )
            results[dtype] = compute_fidelity(baseline["logits_path"], candidate["logits_path"])
    return results


def run_gsm8k(model: str, limit: int, max_model_len: int) -> list[dict]:
    """Run greedy GSM8K for each KV dtype in independent engine processes."""
    config = {"tasks": [_GSM8K], "limit": limit, "max_model_len": max_model_len}
    scores = {}
    with tempfile.TemporaryDirectory() as root:
        for dtype in KV_DTYPES:
            scores[dtype] = run_worker(
                WorkerRequest("lm_eval", model, None, config, kvcache_dtype=dtype),
                os.path.join(root, dtype),
            )
    return build_gsm8k_rows(scores)


def run_needle(model: str, lengths: list[int], samples: int) -> dict:
    """Run all long-context needle cells; retain OOM status rather than dropping cells."""
    results = {dtype: {"cells": []} for dtype in KV_DTYPES}
    with tempfile.TemporaryDirectory() as root:
        for dtype in KV_DTYPES:
            for length in lengths:
                config = {"length": length, "depths": DEPTHS, "samples": samples}
                result = run_worker(
                    WorkerRequest("needle", model, None, config, kvcache_dtype=dtype),
                    os.path.join(root, f"{dtype}-{length}"),
                )
                results[dtype]["cells"].extend(result["cells"])
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="原精度 Qwen3-4B checkpoint 目录")
    parser.add_argument("--output", required=True, help="结果 JSON 路径（manifest 同目录落盘）")
    parser.add_argument("--profile", choices=tuple(PROFILE_LIMIT), default="regression")
    parser.add_argument("--gsm8k-limit", type=int, default=None)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--num-chunks", type=int, default=4)
    parser.add_argument("--chunk-len", type=int, default=256)
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--split", default="test")
    parser.add_argument("--needle-lengths", default="2048,4096,8192,16384,32768")
    parser.add_argument("--needle-samples", type=int, default=5)
    args = parser.parse_args()

    if args.gsm8k_limit is not None and args.gsm8k_limit <= 0:
        parser.error("--gsm8k-limit 必须为正整数")
    if min(args.num_chunks, args.chunk_len, args.chunk_size, args.max_model_len, args.needle_samples) <= 0:
        parser.error("所有长度、样本数与 --max-model-len 必须为正整数")
    if args.chunk_size > args.chunk_len:
        parser.error("--chunk-size 不能大于 --chunk-len，否则没有量化 KV 回读区间")

    model = str(Path(args.model).expanduser())
    if not Path(model).is_dir():
        parser.error(f"模型目录不存在: {model}")
    lengths = parse_lengths(args.needle_lengths)
    gsm8k_limit = args.gsm8k_limit if args.gsm8k_limit is not None else PROFILE_LIMIT[args.profile]

    # 先按 fidelity 实际读到的 tokens 建指纹；needle/GSM8K 的任务身份也纳入，避免只改
    # 矩阵参数或 lm-eval task 配置却沿用同一个 run identity。
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model)
    chunks = load_corpus_chunks(tokenizer, args.num_chunks, args.chunk_len, split=args.split)
    dataset_fingerprint = fingerprint_dataset(
        [
            {"wikitext_chunks": fingerprint_chunks(chunks)},
            {"gsm8k": {"task": _GSM8K, "limit": gsm8k_limit}},
            {"needle": {"lengths": lengths, "depths": DEPTHS, "samples": args.needle_samples}},
        ]
    )
    config = {
        "benchmark": "kv_quality_matrix",
        "model": model,
        "kvcache_dtypes": list(KV_DTYPES),
        "profile": args.profile,
        "gsm8k_limit": gsm8k_limit,
        "max_model_len": args.max_model_len,
        "fidelity": {
            "num_chunks": args.num_chunks,
            "chunk_len": args.chunk_len,
            "chunk_size": args.chunk_size,
            "split": args.split,
        },
        "needle": {"lengths": lengths, "depths": DEPTHS, "samples": args.needle_samples},
        "seed": 0,
    }
    payload = {
        "model": model,
        "kvcache_dtypes": list(KV_DTYPES),
        "fidelity_vs_fp16": run_fidelity(model, args),
        "gsm8k": run_gsm8k(model, gsm8k_limit, args.max_model_len),
        "needle": run_needle(model, lengths, args.needle_samples),
    }
    result_path, manifest_path = write_result_document(
        args.output, payload, config=config, dataset_fingerprint=dataset_fingerprint
    )
    print(f"QUALITY_JSON {result_path}")
    print(f"QUALITY_MANIFEST {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
