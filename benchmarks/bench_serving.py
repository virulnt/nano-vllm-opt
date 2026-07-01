"""Serving narrative benchmark：并发阶梯下的 TTFT/ITL/吞吐与 KV 容量取证。

本入口服务于 Baseline → Diagnosis → Optimization → Attribution 叙事里的端到端
serving 表，而不是替代 kernel 微基准。它固定一组 synthetic 多用户请求，逐个并发格
起独立子进程构建 LLM，记录：

- KV bytes/token、KV 池容量、同负载理论容量；
- TTFT、ITL/TPOT、output tok/s、峰值显存；
- OOM/调度失败边界的原始错误证据。

每格单起进程是刻意的：引擎持有全局 process group / 固定 shm，且 KV 池大小受当时
显存环境影响。失败格保留在 JSON 里，不因为后续格成功而删除。

示例：
    .venv/bin/python -m benchmarks.bench_serving \
      --model ~/huggingface/Qwen3-4B \
      --quantization none --kvcache-dtype fp16 \
      --concurrency 1,4,8,16,32 --prompt-tokens 512 --output-tokens 256 \
      --json data/serving-bf16-fp16kv.json

    .venv/bin/python -m benchmarks.bench_serving \
      --model ~/huggingface/w8a8-community/llmc-a0.8 \
      --quantization w8a8 --kvcache-dtype int8 \
      --concurrency 1,4,8,16,32 --prompt-tokens 512 --output-tokens 256 \
      --json data/serving-w8a8-int8kv.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
from pathlib import Path
from random import Random
from typing import Any, Mapping, Sequence

from benchmarks.kv_cache_memory import kv_cache_memory_report
from myvllm.engine.kv_quant import KVQuantMode, get_kv_quant_mode

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CELL_ERRORS = (RuntimeError, AssertionError, MemoryError, ValueError)


# --- 纯函数：CLI 与汇总 --------------------------------------------------------


def parse_int_list(text: str, *, name: str) -> list[int]:
    """解析逗号分隔正整数列表；重复值直接拒绝，避免同一格覆盖结果。"""
    try:
        values = [int(item) for item in text.split(",") if item]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{name} 必须是逗号分隔整数：{text!r}") from exc
    if not values or any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError(f"{name} 必须是非空正整数列表：{text!r}")
    if len(set(values)) != len(values):
        raise argparse.ArgumentTypeError(f"{name} 不能包含重复值：{values!r}")
    return values


def _median_numeric(samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """同一并发格多次重复逐标量取中位数；非数值字段不合成。"""
    if not samples:
        return {}
    merged: dict[str, Any] = {}
    keys = set().union(*(sample.keys() for sample in samples))
    for key in sorted(keys):
        values = [sample.get(key) for sample in samples]
        if all(
            isinstance(value, (int, float)) and not isinstance(value, bool)
            for value in values
        ):
            merged[key] = statistics.median(values)
        elif key in samples[0]:
            merged[key] = samples[0][key]
    return merged


def max_ok_concurrency(rows: Sequence[Mapping[str, Any]]) -> int:
    """返回成功格里的最大并发；全失败时为 0。"""
    return max(
        (int(row["concurrency"]) for row in rows if row.get("status") == "ok"),
        default=0,
    )


def _cell(value: Any, fmt: str, scale: float = 1.0) -> str:
    if value is None:
        return "—"
    return fmt.format(value * scale)


def format_kv_dashboard(rows: Sequence[Mapping[str, Any]]) -> str:
    """渲染 KV memory dashboard；所有数字来自真实引擎配置或纯 layout 公式。"""
    lines = [
        "\n## KV cache dashboard",
        "| 并发 | 状态 | KV bytes/token | KV 容量 token | 同负载理论容量 seq | "
        "KV 块数 | KV block bytes | 预算 MiB | 权重 MiB | 环境占用 MiB |",
        "|---:|---|--:|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for row in rows:
        status = row.get("status", "unknown")
        lines.append(
            f"| {row.get('concurrency')} | `{status}` "
            f"| {_cell(row.get('kv_bytes_per_token'), '{:.0f}')} "
            f"| {_cell(row.get('kv_tokens_capacity'), '{:.0f}')} "
            f"| {_cell(row.get('workload_sequence_capacity'), '{:.0f}')} "
            f"| {_cell(row.get('kv_blocks'), '{:.0f}')} "
            f"| {_cell(row.get('kv_block_bytes'), '{:.0f}')} "
            f"| {_cell(row.get('budget_bytes'), '{:.0f}', 1 / 2**20)} "
            f"| {_cell(row.get('weights_bytes'), '{:.0f}', 1 / 2**20)} "
            f"| {_cell(row.get('env_occupied_bytes'), '{:.0f}', 1 / 2**20)} |"
        )
    # 引擎会在 KV 不足时抢占并重新预填充，因此“完成”不等于“同时驻留”。
    # 真正的容量边界由 preemptions=0、max_forward_seqs 与理论容量共同判读。
    lines.append(f"\n最大完成并发（可能包含抢占）：{max_ok_concurrency(rows)}")
    return "\n".join(lines)


def format_serving_table(rows: Sequence[Mapping[str, Any]]) -> str:
    """渲染 serving 指标表；OOM/失败格保留 status，不留空。"""
    lines = [
        "\n## Serving concurrency ladder",
        "| 并发 | 状态 | TTFT p50 ms | TTFT p99 ms | ITL p50 ms | ITL p99 ms | "
        "稳态 TPOT ms | 输出 tok/s | 最大 forward seq | preemptions | 墙钟 s | 峰值显存 GB |",
        "|---:|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for row in rows:
        if row.get("status") != "ok":
            lines.append(
                f"| {row.get('concurrency')} | `{row.get('status')}` | "
                "— | — | — | — | — | — | — | — | — | — |"
            )
            continue
        lines.append(
            f"| {row.get('concurrency')} | `ok` "
            f"| {_cell(row.get('ttft_p50_s'), '{:.1f}', 1000)} "
            f"| {_cell(row.get('ttft_p99_s'), '{:.1f}', 1000)} "
            f"| {_cell(row.get('tpot_p50_s'), '{:.1f}', 1000)} "
            f"| {_cell(row.get('tpot_p99_s'), '{:.1f}', 1000)} "
            f"| {_cell(row.get('tpot_steady_mean_s'), '{:.1f}', 1000)} "
            f"| {_cell(row.get('output_tok_s'), '{:.1f}')} "
            f"| {_cell(row.get('max_forward_seqs'), '{:.0f}')} "
            f"| {_cell(row.get('preemptions'), '{:.0f}')} "
            f"| {_cell(row.get('wall_s'), '{:.3f}')} "
            f"| {_cell(row.get('peak_mem_gb'), '{:.3f}')} |"
        )
    return "\n".join(lines)


def format_report(rows: Sequence[Mapping[str, Any]]) -> str:
    return format_kv_dashboard(rows) + "\n" + format_serving_table(rows)


# --- 子进程 op ----------------------------------------------------------------


def _workload_sequence_capacity(kv_tokens_capacity: int, block_size: int, tokens: int) -> int:
    blocks_per_seq = (tokens + block_size - 1) // block_size
    return kv_tokens_capacity // (blocks_per_seq * block_size) if blocks_per_seq else 0


def _make_prompts(seed: int, repeat_index: int, concurrency: int, prompt_tokens: int) -> list[list[int]]:
    """生成同格内互不相同的 synthetic prompt，避免前缀缓存污染普通并发表。"""
    prompts = []
    for index in range(concurrency):
        rng = Random((seed * 1_000_003 + repeat_index) * 1_000_003 + index)
        prompts.append([rng.randrange(0, 10000) for _ in range(prompt_tokens)])
    return prompts


def _clear_prefix_cache_metadata(engine) -> None:
    """清掉空闲块的前缀哈希元数据，让普通 serving 表不被 prefix cache 污染。

    Prefix cache 有专门的 ``benchmarks.prefix_ttft`` 归因表；本入口的 baseline / KV
    scaling 要隔离容量与调度效应。清理只发生在两次请求之间，此时所有序列已结束，
    不触碰 payload，也不改变生产执行路径。
    """
    manager = engine.scheduler.block_manager
    manager.hash_to_block_id.clear()
    for block in manager.blocks:
        if block.ref_count == 0:
            block.hash = -1
            block.token_ids = []


class _ServingProbe:
    """一次 serving run 的调度压力观测。"""

    def __init__(self, engine):
        self.scheduler = engine.scheduler
        self.max_forward_seqs = 0
        self.max_waiting_before = 0
        self.max_running_before = 0
        self.max_used_blocks = 0
        self.preemptions = 0
        self._schedule = None
        self._preempt = None

    def __enter__(self):
        self._schedule = self.scheduler.schedule
        self._preempt = self.scheduler.preempt

        def schedule(_original=self._schedule):
            self.max_waiting_before = max(self.max_waiting_before, len(self.scheduler.waiting))
            self.max_running_before = max(self.max_running_before, len(self.scheduler.running))
            seqs, is_prefill = _original()
            self.max_forward_seqs = max(self.max_forward_seqs, len(seqs))
            self.max_used_blocks = max(
                self.max_used_blocks, len(self.scheduler.block_manager.used_block_ids)
            )
            return seqs, is_prefill

        def preempt(seq, _original=self._preempt):
            self.preemptions += 1
            return _original(seq)

        self.scheduler.schedule = schedule
        self.scheduler.preempt = preempt
        return self

    def __exit__(self, *exc) -> None:
        self.scheduler.schedule = self._schedule
        self.scheduler.preempt = self._preempt

    def to_json(self) -> dict[str, int]:
        return {
            "max_forward_seqs": self.max_forward_seqs,
            "max_waiting_before": self.max_waiting_before,
            "max_running_before": self.max_running_before,
            "max_used_blocks": self.max_used_blocks,
            "preemptions": self.preemptions,
        }


def op_serving_cell(req) -> dict:
    """子进程：构建一份 LLM，测一个并发格，返回单 cell。"""
    import torch

    from myvllm import LLM, SamplingParams
    from benchmarks.kv_budget import budget_cell, probe_kv_budget
    from benchmarks.steploop import run_with_latency, warmup_shapes

    cfg = req.config
    concurrency = int(cfg["concurrency"])
    prompt_tokens = int(cfg["prompt_tokens"])
    output_tokens = int(cfg["output_tokens"])
    warmup_runs = int(cfg.get("warmup_runs", 1))
    repeats = int(cfg.get("repeats", 3))
    seed = int(cfg.get("seed", 0))
    max_model_len = int(cfg["max_model_len"])
    errors = (torch.cuda.OutOfMemoryError,) + _CELL_ERRORS

    base = {
        "concurrency": concurrency,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "quantization": req.quantization,
        "kvcache_dtype": req.kvcache_dtype,
        "attention_backend": cfg.get("engine_kwargs", {}).get("attention_backend", "triton"),
    }

    engine_kwargs = dict(cfg.get("engine_kwargs", {}))
    budget_probe = probe_kv_budget()
    try:
        llm = LLM(
            req.model_path,
            quantization=req.quantization,
            kvcache_dtype=req.kvcache_dtype,
            enforce_eager=bool(cfg.get("enforce_eager", True)),
            tensor_parallel_size=1,
            gpu_memory_utilization=float(cfg.get("gpu_memory_utilization", 0.9)),
            max_model_len=max_model_len,
            max_num_batched_tokens=int(cfg["max_num_batched_tokens"]),
            max_num_seqs=int(cfg["max_num_seqs"]),
            kvcache_block_size=int(cfg["kvcache_block_size"]),
            **engine_kwargs,
        )
    except errors as e:
        return {"cell": {**base, "status": f"engine_failed:{e!r}"[:300]}}

    block_size = llm.config.kvcache_block_size
    kv_blocks = llm.config.num_kvcache_blocks
    enable_eviction_score = cfg.get("engine_kwargs", {}).get(
        "kv_eviction_budget_tokens"
    ) is not None
    memory = kv_cache_memory_report(
        llm.config.hf_config,
        block_size,
        enable_eviction_score=enable_eviction_score,
    )
    kv_tokens_capacity = kv_blocks * block_size
    kv_mode = get_kv_quant_mode(req.kvcache_dtype)
    mode_bytes = {
        KVQuantMode.NONE: memory["fp16_bytes_per_token"],
        KVQuantMode.INT8_PER_TOKEN_HEAD: memory["int8_bytes_per_token"],
        KVQuantMode.FP8_PER_TOKEN_HEAD: memory["fp8_bytes_per_token"],
    }
    capacity = {
        "block_size": block_size,
        "kv_blocks": kv_blocks,
        "kv_tokens_capacity": kv_tokens_capacity,
        "kv_bytes_per_token": mode_bytes[kv_mode],
        "fp16_kv_bytes_per_token": memory["fp16_bytes_per_token"],
        "int8_kv_bytes_per_token": memory["int8_bytes_per_token"],
        "fp8_kv_bytes_per_token": memory["fp8_bytes_per_token"],
        "workload_sequence_capacity": _workload_sequence_capacity(
            kv_tokens_capacity, block_size, prompt_tokens + output_tokens
        ),
        "allocated_after_build_gb": round(torch.cuda.memory_allocated() / 1e9, 3),
        **budget_cell(llm, budget_probe),
    }

    def params_factory(n: int):
        return SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=n)

    try:
        warmup_shapes(llm, params_factory, prompt_tokens, concurrency)
        for warmup_index in range(warmup_runs):
            prompts = _make_prompts(seed, -warmup_index - 1, concurrency, prompt_tokens)
            params = [params_factory(output_tokens) for _ in range(concurrency)]
            llm.generate(prompts, params, use_tqdm=False)
            torch.cuda.synchronize()
    except errors as e:
        return {"cell": {**base, **capacity, "status": f"warmup_failed:{e!r}"[:300]}}

    samples: list[dict[str, Any]] = []
    try:
        for repeat_index in range(repeats):
            prompts = _make_prompts(seed, repeat_index, concurrency, prompt_tokens)
            params = [params_factory(output_tokens) for _ in range(concurrency)]
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            _clear_prefix_cache_metadata(llm)
            with _ServingProbe(llm) as probe:
                run = run_with_latency(llm, prompts, params)
            torch.cuda.synchronize()
            sample = run.summary()
            sample.update(probe.to_json())
            sample["total_output_tokens"] = sample.pop("output_tokens")
            sample["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)
            samples.append(sample)
    except errors as e:
        manager = llm.scheduler.block_manager
        return {
            "cell": {
                **base,
                **capacity,
                "status": (
                    f"run_failed:{e!r} "
                    f"(free_blocks={len(manager.free_block_ids)}, "
                    f"used_blocks={len(manager.used_block_ids)})"
                )[:300],
                "samples": samples,
            }
        }

    merged = _median_numeric(samples)
    return {
        "cell": {
            **merged,
            **base,
            **capacity,
            "status": "ok",
            "repeats": repeats,
            "warmup_runs": warmup_runs,
            "samples": samples,
        }
    }


# --- 父进程 CLI ----------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=None, help="checkpoint 或 compressed-tensors 产物路径")
    parser.add_argument(
        "--quantization",
        default="none",
        choices=("none", "int8", "w8a8", "w8a8_fp8", "w4a16"),
        help="引擎 quantization；none 表示原精度权重。w8a8（=w8a8_int8）与 w8a8_fp8 "
             "是两条不同血缘的 compressed-tensors 产物，--model 必须换成对应那一份",
    )
    parser.add_argument(
        "--kvcache-dtype",
        default="fp16",
        choices=("fp16", "int8", "int8_per_token_head", "fp8_per_token_head"),
    )
    parser.add_argument(
        "--attention-backend",
        default="triton",
        choices=("triton", "flash_attn", "cuda"),
        help="cuda 只支持 8-bit KV（QuantizedKVBackend，迁移 spec §3.7）；"
             "cuda + fp16 KV 会在 Config 构造期显式报错，不静默回落",
    )
    parser.add_argument("--concurrency", default="1,4,8,16,32")
    parser.add_argument("--prompt-tokens", type=int, default=512)
    parser.add_argument("--output-tokens", type=int, default=256)
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--max-num-seqs", type=int, default=None)
    parser.add_argument("--max-num-batched-tokens", type=int, default=None)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--kvcache-block-size", type=int, default=16)
    parser.add_argument("--enforce-eager", default="1", help="1=eager；0=允许 CUDA graph decode")
    parser.add_argument("--kv-eviction-budget-tokens", type=int, default=None)
    parser.add_argument("--kv-eviction-strategy", default="score", choices=("score", "oldest"))
    parser.add_argument("--kv-eviction-recent-window", type=int, default=32)
    parser.add_argument("--kv-eviction-protect-sink", default="1")
    parser.add_argument("--json", default=None, help="结果 JSON 路径（同时写 manifest）")
    parser.add_argument("--from-json", default=None, help="只渲染已有 JSON，不跑实验")
    return parser


def _load_rows_from_json(path: str) -> list[dict[str, Any]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and isinstance(payload.get("rows"), list):
        return payload["rows"]
    raise SystemExit(f"无法从 {path} 读取 rows/list payload")


def _run_rows(args: argparse.Namespace, concurrencies: Sequence[int]) -> list[dict[str, Any]]:
    from benchmarks.subprocess_quant import WorkerRequest, run_worker

    quantization = None if args.quantization == "none" else args.quantization
    max_num_seqs = args.max_num_seqs or max(concurrencies)
    if max_num_seqs < max(concurrencies):
        raise SystemExit(
            f"--max-num-seqs={max_num_seqs} 小于最大并发 {max(concurrencies)}；"
            "这会把并发阶梯变成调度上限测试，无法隔离 KV 容量瓶颈"
        )
    max_tokens_per_seq = args.prompt_tokens + args.output_tokens
    max_num_batched_tokens = args.max_num_batched_tokens or max(
        max(concurrencies), args.prompt_tokens * max(concurrencies)
    )
    max_model_len = args.max_model_len or (max_tokens_per_seq + args.kvcache_block_size)

    engine_kwargs: dict[str, Any] = {}
    if args.attention_backend != "triton":
        engine_kwargs["attention_backend"] = args.attention_backend
    if args.kv_eviction_budget_tokens is not None:
        engine_kwargs.update(
            kv_eviction_budget_tokens=args.kv_eviction_budget_tokens,
            kv_eviction_strategy=args.kv_eviction_strategy,
            kv_eviction_recent_window=args.kv_eviction_recent_window,
            kv_eviction_protect_sink=args.kv_eviction_protect_sink == "1",
        )

    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as droot:
        for concurrency in concurrencies:
            cfg = {
                "concurrency": concurrency,
                "prompt_tokens": args.prompt_tokens,
                "output_tokens": args.output_tokens,
                "warmup_runs": args.warmup_runs,
                "repeats": args.repeats,
                "seed": args.seed,
                "gpu_memory_utilization": args.gpu_memory_utilization,
                "max_num_seqs": max_num_seqs,
                "max_num_batched_tokens": max_num_batched_tokens,
                "max_model_len": max_model_len,
                "kvcache_block_size": args.kvcache_block_size,
                "enforce_eager": args.enforce_eager == "1",
                "engine_kwargs": engine_kwargs,
            }
            req = WorkerRequest(
                "serving_cell",
                args.model,
                quantization,
                cfg,
                kvcache_dtype=args.kvcache_dtype,
            )
            cell_id = f"c{concurrency}"
            try:
                cell = run_worker(req, os.path.join(droot, cell_id))["cell"]
            except RuntimeError as e:
                cell = {
                    "concurrency": concurrency,
                    "prompt_tokens": args.prompt_tokens,
                    "output_tokens": args.output_tokens,
                    "quantization": quantization,
                    "kvcache_dtype": args.kvcache_dtype,
                    "status": f"worker_failed:{e}"[:300],
                }
            rows.append(cell)
            print(
                f"# concurrency={concurrency}: {cell.get('status')} "
                f"tok/s={cell.get('output_tok_s')} ttft_p50={cell.get('ttft_p50_s')}",
                flush=True,
            )
    return rows


def _config_for_manifest(args: argparse.Namespace, concurrencies: Sequence[int]) -> dict[str, Any]:
    from benchmarks.protocol import artifact_lineage

    return {
        "benchmark": "bench_serving",
        "model": args.model,
        # FP8 产物没有 artifact_manifest.json，仍须把 config.json 的 format/version
        # 写进本次 manifest，避免只靠路径或 --quantization 名称猜测权重血缘。
        "lineage": artifact_lineage(args.model),
        "quantization": None if args.quantization == "none" else args.quantization,
        "kvcache_dtype": args.kvcache_dtype,
        "attention_backend": args.attention_backend,
        "concurrency": list(concurrencies),
        "prompt_tokens": args.prompt_tokens,
        "output_tokens": args.output_tokens,
        "warmup_runs": args.warmup_runs,
        "repeats": args.repeats,
        "seed": args.seed,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_num_seqs": args.max_num_seqs or max(concurrencies),
        "max_num_batched_tokens": args.max_num_batched_tokens
        or max(max(concurrencies), args.prompt_tokens * max(concurrencies)),
        "max_model_len": args.max_model_len
        or (args.prompt_tokens + args.output_tokens + args.kvcache_block_size),
        "kvcache_block_size": args.kvcache_block_size,
        "enforce_eager": args.enforce_eager == "1",
        "kv_eviction_budget_tokens": args.kv_eviction_budget_tokens,
        "kv_eviction_strategy": args.kv_eviction_strategy,
        "kv_eviction_recent_window": args.kv_eviction_recent_window,
        "kv_eviction_protect_sink": args.kv_eviction_protect_sink == "1",
    }


def main(argv: Sequence[str] | None = None) -> int:
    from benchmarks.protocol import fingerprint_dataset, write_result_document

    args = _parser().parse_args(argv)
    if args.from_json:
        rows = _load_rows_from_json(args.from_json)
        print(format_report(rows))
        return 0
    if not args.model:
        raise SystemExit("真实运行必须提供 --model；--from-json 渲染模式不需要")

    if args.prompt_tokens <= 0 or args.output_tokens <= 0:
        raise SystemExit("--prompt-tokens 与 --output-tokens 必须为正整数")
    if args.warmup_runs < 0 or args.repeats <= 0:
        raise SystemExit("--warmup-runs 必须 >=0，--repeats 必须 >=1")

    concurrencies = parse_int_list(args.concurrency, name="concurrency")
    rows = _run_rows(args, concurrencies)
    print("SERVING_BENCH " + json.dumps(rows, ensure_ascii=False))
    print(format_report(rows))

    if args.json:
        config = _config_for_manifest(args, concurrencies)
        dataset_fingerprint = fingerprint_dataset(
            [
                {
                    "kind": "synthetic_serving",
                    "seed": args.seed,
                    "concurrency": concurrency,
                    "prompt_tokens": args.prompt_tokens,
                    "output_tokens": args.output_tokens,
                }
                for concurrency in concurrencies
            ]
        )
        # 现有 INT8 产物目录带 artifact_manifest.json（版本三元组），
        # `export_fp8_probe.py` 导出的 FP8 产物没有；传了会直接报错，
        # 故 FP8 的产物身份改由 config 里的路径承担。
        artifact_path = args.model if args.quantization == "w8a8" else None
        result, manifest = write_result_document(
            args.json,
            rows,
            config=config,
            artifact_path=artifact_path,
            dataset_fingerprint=dataset_fingerprint,
            warmup=args.warmup_runs,
            repeats=args.repeats,
        )
        print(f"# 结果 {result}")
        print(f"# manifest {manifest}")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(_REPO_ROOT))
    raise SystemExit(main())
