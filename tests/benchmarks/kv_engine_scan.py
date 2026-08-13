"""引擎级 KV 三档扫描：固定 W8A8 权重，只改 KV Cache 的读写方式。

三档（权重、调度、采样全部相同，唯一变量是 KV）：
    甲 fp16    —— `kvcache_dtype="fp16"`，量化前的原始成本；
    乙 dequant —— `kvcache_dtype="int8"` + 注入 `DequantInt8KVBackend`，
                  写侧与丙完全一致，读侧先物化临时 FP16 KV；
    丙 fused   —— `kvcache_dtype="int8"`，正式路径的融合核。

两张表：
- **斜率表**（`--mode slope`）：batch × 上下文长度的逐 token 延迟，
  回答「INT8 KV 是否压平长上下文的逐 token 延迟增长」；
- **并发表**（`--mode concurrency`）：同一显存预算下各档的 KV 池能装下多少条
  该长度的序列，以及跑满时的总吞吐——把「每 token 74.25 KB 对 144 KB」换算成
  批容量优势。

全档 **eager**：乙档每次读都要新分配临时 FP16 KV，与 CUDA graph 的静态显存假设
不合；三档同时用 eager 才是公平对照（launch 开销对三档一致）。故本表的绝对延迟
高于 graph 下的部署值，档间比值才是结论。


测试入口：
    uv run pytest tests/benchmarks -q
"""

import argparse
import json
import math
import os
import sys
import tempfile

# 三档标签 → (kvcache_dtype, 是否注入乙档 backend)
TIERS = {
    "fp16": ("fp16", False),
    "dequant": ("int8", True),
    "fused": ("int8", False),
}
BATCHES = [1, 8, 16]
CONTEXTS = [2048, 4096, 8192, 16384, 32768]
DECODE_TOKENS = 32
PROMPT_MARGIN = 64
_OOM_ERRORS = (RuntimeError, AssertionError, MemoryError)


def max_concurrency(kv_blocks: int, block_size: int, seq_tokens: int) -> int:
    """该 KV 池最多同时驻留多少条 seq_tokens 长的序列。"""
    blocks_per_seq = math.ceil(seq_tokens / block_size)
    return kv_blocks // blocks_per_seq if blocks_per_seq else 0


def op_kv_tier_scan(req) -> dict:
    """子进程：建一档引擎，把该上下文下要测的各 batch 一次跑完。

    一进程一 LLM 是引擎的硬约束，但同一个引擎可以连测多个 batch——建模型是这套
    扫描里最贵的一步（每次几十秒），按 (档, 上下文) 建一次而不是按格建一次，
    整轮从 36 次建模型降到 12 次。
    """
    from random import randint, seed

    import torch

    from myvllm import LLM, SamplingParams
    from myvllm.engine.kv_backend import set_kv_backend
    from tests.benchmarks.kv_budget import budget_cell, probe_kv_budget
    from tests.benchmarks.steploop import run_with_latency, warmup_shapes

    cfg = req.config
    tier = cfg["tier"]
    length = cfg["length"]
    decode_tokens = cfg.get("decode_tokens", DECODE_TOKENS)
    max_len = length + PROMPT_MARGIN
    oom_errors = (torch.cuda.OutOfMemoryError,) + _OOM_ERRORS

    torch.cuda.reset_peak_memory_stats()
    # 甲档是 fp16 KV、乙丙是 int8 KV，块数天然不同；预算分子却与 dtype 无关，
    # 记下来才能判断档间容量差是量化带来的还是环境漂移带来的。
    budget_probe = probe_kv_budget()
    try:
        llm = LLM(
            req.model_path,
            enforce_eager=True,
            tensor_parallel_size=1,
            quantization=req.quantization,
            kvcache_dtype=req.kvcache_dtype,
            gpu_memory_utilization=0.9,
            max_model_len=max_len,
            max_num_batched_tokens=max_len,
        )
    except oom_errors as e:
        return {
            "tier": tier,
            "length": length,
            "cells": [
                {"tier": tier, "length": length, "batch": b, "status": f"oom:{e!r}"[:300]}
                for b in cfg.get("batches", [1])
            ],
        }

    if TIERS[tier][1]:
        # 注入只发生在 benchmark 子进程内；正式配置面没有对应开关。
        from tests.benchmarks.dequant_backend import DequantInt8KVBackend

        set_kv_backend(DequantInt8KVBackend())

    block_size = llm.config.kvcache_block_size
    kv_blocks = llm.config.num_kvcache_blocks
    seq_tokens = length + decode_tokens
    fit = max_concurrency(kv_blocks, block_size, seq_tokens)
    capacity = {
        "kv_blocks": kv_blocks,
        "kv_tokens_capacity": kv_blocks * block_size,
        "max_concurrency": fit,
        **budget_cell(llm, budget_probe),
    }
    # 并发模式：batch 由该档自己的池容量决定，正是要对比的量。
    if cfg.get("mode") == "concurrency":
        batches = [min(fit, llm.config.max_num_seqs)]
    else:
        batches = cfg["batches"]

    prompt_len = max(1, length - PROMPT_MARGIN)
    # 预热本档会出现的全部 M（预填充的 prompt_len 与解码的 1..max(batches)）。
    # 不预热的话每个新 M 的 Triton 自动调优（约两秒）会整个落进某个 token 间隔。
    warmup_shapes(
        llm,
        lambda n: SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=n),
        prompt_len,
        max(batches) if batches else 1,
    )

    cells = []
    for batch in batches:
        base = {"tier": tier, "length": length, "batch": batch, **capacity}
        if batch < 1 or fit < batch:
            # 池装不下这么多条并发：如实记录，而不是让调度器串行跑出个「假 batch」。
            cells.append({**base, "status": "kv_pool_too_small"})
            continue
        # 每格用互不相同的 prompt：同一进程里连测多个 batch 时，若各格复用同一批
        # token，后测的格会命中前一格留在块池里的前缀，预填充被白送，测量不可比。
        seed(length * 1000 + batch)
        prompts = [[randint(0, 10000) for _ in range(prompt_len)] for _ in range(batch)]
        params = [SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=decode_tokens) for _ in range(batch)]
        try:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            run = run_with_latency(llm, prompts, params)  # LLM 即 LLMEngine
            torch.cuda.synchronize()
        except oom_errors as e:
            cells.append({**base, "status": f"oom:{e!r}"[:300]})
            torch.cuda.empty_cache()
            continue
        cells.append(
            {
                **base,
                "status": "ok",
                "prompt_len": prompt_len,
                "decode_tokens": decode_tokens,
                "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
                **run.summary(),
            }
        )
    return {"tier": tier, "length": length, "cells": cells}


def format_slope(rows: list[dict], batches: list[int], contexts: list[int]) -> str:
    """稳态逐 token 延迟（ms）对上下文长度，三档同表——斜率图的数据源。

    取 `tpot_steady_mean_s`：batch>1 时后到序列的预填充步会插进先到序列的 token
    间隔，整段 TPOT 会被抬高数倍，那是预填充成本而非解码成本。
    """
    index = {(r["tier"], r["batch"], r["length"]): r for r in rows}
    lines = []
    for batch in batches:
        lines.append(f"\n## 稳态逐 token 延迟（ms），batch={batch}")
        lines.append("| KV 档 | " + " | ".join(f"{c // 1024}K" for c in contexts) + " |")
        lines.append("|---|" + "--:|" * len(contexts))
        for tier in TIERS:
            cells = []
            for ctx in contexts:
                row = index.get((tier, batch, ctx))
                if row is None:
                    cells.append("—")
                elif row["status"] != "ok":
                    cells.append("池不足" if row["status"] == "kv_pool_too_small" else "OOM")
                else:
                    value = row.get("tpot_steady_mean_s") or row.get("tpot_mean_s")
                    cells.append(f"{value * 1000:.1f}" if value else "—")
            lines.append(f"| {tier} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def format_concurrency(rows: list[dict], contexts: list[int]) -> str:
    """同一显存预算下的最大并发与总吞吐。"""
    index = {(r["tier"], r["length"]): r for r in rows}
    lines = []
    for title, key, fmt in (
        ("最大并发（条）", "max_concurrency", "{:d}"),
        ("总输出吞吐（tok/s）", "output_tok_s", "{:.1f}"),
        ("KV 池容量（token）", "kv_tokens_capacity", "{:,d}"),
    ):
        lines.append(f"\n## {title}")
        lines.append("| KV 档 | " + " | ".join(f"{c // 1024}K" for c in contexts) + " |")
        lines.append("|---|" + "--:|" * len(contexts))
        for tier in TIERS:
            cells = []
            for ctx in contexts:
                row = index.get((tier, ctx))
                value = row.get(key) if row else None
                if row is None or value is None:
                    cells.append("—" if row is None else "OOM")
                else:
                    cells.append(fmt.format(value))
            lines.append(f"| {tier} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> int:
    from tests.benchmarks.protocol import write_result_document
    from tests.benchmarks.subprocess_quant import WorkerRequest, run_worker

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--w8a8", required=True, help="compressed-tensors W8A8 产物路径")
    p.add_argument("--mode", choices=("slope", "concurrency"), default="slope")
    p.add_argument("--batches", default=None)
    p.add_argument("--contexts", default=None)
    p.add_argument("--tiers", default=None, help="逗号分隔的档位子集")
    p.add_argument("--decode-tokens", type=int, default=DECODE_TOKENS)
    p.add_argument("--json", default=None)
    args = p.parse_args()

    batches = [int(x) for x in args.batches.split(",")] if args.batches else BATCHES
    contexts = [int(x) for x in args.contexts.split(",")] if args.contexts else CONTEXTS
    tiers = args.tiers.split(",") if args.tiers else list(TIERS)

    rows = []
    with tempfile.TemporaryDirectory() as droot:
        for tier in tiers:
            kvcache_dtype, _ = TIERS[tier]
            for length in contexts:
                cfg = {
                    "tier": tier,
                    "length": length,
                    "batches": batches,
                    "mode": args.mode,
                    "decode_tokens": args.decode_tokens,
                }
                req = WorkerRequest(
                    "kv_tier_scan",
                    args.w8a8,
                    "w8a8",
                    cfg,
                    kvcache_dtype=kvcache_dtype,
                )
                result = run_worker(req, os.path.join(droot, f"{tier}-{length}"))
                rows.extend(result["cells"])
                for cell in result["cells"]:
                    print(f"# {tier} batch={cell['batch']} ctx={length}: {cell.get('status')}", flush=True)
    print("KV_TIER_SCAN " + json.dumps(rows, ensure_ascii=False))
    if args.mode == "slope":
        print(format_slope(rows, batches, contexts))
    else:
        print(format_concurrency(rows, contexts))
    print(
        "\n注：全档 eager（乙档每次读都要新分配临时 FP16 KV，与 CUDA graph 的"
        "静态显存假设不合）；绝对延迟高于 graph 下的部署值，档间比值才是结论。"
    )
    if args.json:
        # 传 artifact 路径而不只是记在 config 里：manifest 会连同产物的 version triple
        # 一起落盘，换一份 W8A8 权重就换一份身份，两轮结果不会被误当成可比。
        result, manifest = write_result_document(
            args.json,
            rows,
            config={
                "benchmark": "kv_engine_scan",
                "mode": args.mode,
                "tiers": list(tiers),
                "batches": batches,
                "contexts": contexts,
                "decode_tokens": args.decode_tokens,
                "w8a8": args.w8a8,
            },
            artifact_path=args.w8a8,
        )
        print(f"# 结果 {result}")
        print(f"# manifest {manifest}")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    raise SystemExit(main())
