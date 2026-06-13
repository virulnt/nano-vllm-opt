"""块驱逐评测矩阵：4 组对照 × 三场景（spec 2026-07-25-stage4 第四章）。

对照组（全部 INT8 KV，唯一变量是驱逐策略）：
    full        —— 不驱逐，上界基线（质量恢复率分母，即 B3 口径）；
    sliding     —— 滑动窗口：oldest + 无沉没块保护，结构化下界；
    sink_recent —— 沉没块 + 近期窗口：StreamingLLM 的块级等价物；
    paged       —— 块级 PagedEviction（本设计）：范数比 + 融合统计。

场景：
    A 长输入短输出 —— 预填充收口驱逐是主角，测 TTFT/TPOT/KV 峰值；
    B 长输入长输出 —— 解码期整页驱逐是主角，测 KV 占用是否封顶；
    C 固定显存池并发吞吐 —— 预算封顶把单序列 KV 占用压小，
      同一池能装下的并发数放大，总吞吐是驱逐最有说服力的收益。

指标口径（spec 4.3）：显存回收块数与解引用块数分列；每格报告保护块
占预算比例；质量（needle）恢复率以 full（完整 INT8 KV）为分母。

运行：
    .venv/bin/python -m benchmarks.eviction_matrix --scenario A --lengths 4096,8192
    .venv/bin/python -m benchmarks.eviction_matrix --scenario quality --lengths 4096
"""
import argparse
import json
import os
import sys
import tempfile

# 对照组 → 引擎驱逐旋钮（full 不开驱逐）
MODES = {
    "full": None,
    "sliding": {"kv_eviction_strategy": "oldest", "kv_eviction_protect_sink": False},
    "sink_recent": {"kv_eviction_strategy": "oldest", "kv_eviction_protect_sink": True},
    "paged": {"kv_eviction_strategy": "score", "kv_eviction_protect_sink": True},
}
# 场景 → 解码长度：A 短输出（收口驱逐主导）；B 长输出（解码期驱逐主导）
SCENARIO_DECODE = {"A": 128, "B": 1536}
PROMPT_MARGIN = 64
_OOM_ERRORS = (RuntimeError, AssertionError, MemoryError)


def engine_kwargs_for(mode: str, budget_tokens: int) -> dict:
    """按对照组构造 kv_eviction_* 引擎参数。"""
    knobs = MODES[mode]
    if knobs is None:
        return {}
    return {"kv_eviction_budget_tokens": budget_tokens, **knobs}


class _BlockUsageProbe:
    """包裹 engine.step，逐步采样池占用峰值与单序列块表峰值。"""

    def __init__(self, engine):
        self.engine = engine
        self.peak_pool_blocks = 0
        self.peak_seq_blocks = 0
        self._original = None

    def __enter__(self):
        self._original = self.engine.step

        def step():
            outputs = self._original()
            manager = self.engine.scheduler.block_manager
            self.peak_pool_blocks = max(
                self.peak_pool_blocks, len(manager.used_block_ids)
            )
            for seq in self.engine.scheduler.running:
                self.peak_seq_blocks = max(self.peak_seq_blocks, len(seq.block_table))
            return outputs

        self.engine.step = step
        return self

    def __exit__(self, *exc):
        self.engine.step = self._original


def op_eviction_matrix(req) -> dict:
    """子进程：一格一引擎，跑指定场景并回传延迟 + 驱逐收益分列。"""
    from random import randint, seed

    import torch

    from myvllm import LLM, SamplingParams
    from benchmarks.steploop import run_with_latency, warmup_shapes

    cfg = req.config
    mode = cfg["mode"]
    scenario = cfg["scenario"]
    length = cfg["length"]
    budget_tokens = cfg["budget_tokens"]
    decode_tokens = cfg.get("decode_tokens", SCENARIO_DECODE.get(scenario, 128))
    max_len = length + decode_tokens + PROMPT_MARGIN
    oom_errors = (torch.cuda.OutOfMemoryError,) + _OOM_ERRORS
    base = {"mode": mode, "scenario": scenario, "length": length,
            "budget_tokens": budget_tokens}

    try:
        llm = LLM(
            req.model_path, enforce_eager=True, tensor_parallel_size=1,
            quantization=req.quantization, kvcache_dtype=req.kvcache_dtype,
            gpu_memory_utilization=0.9, max_model_len=max_len,
            max_num_batched_tokens=max_len,
            **engine_kwargs_for(mode, budget_tokens),
        )
    except oom_errors as e:
        return {"cell": {**base, "status": f"oom:{e!r}"[:300]}}

    block_size = llm.config.kvcache_block_size
    kv_blocks = llm.config.num_kvcache_blocks
    budget_blocks = budget_tokens // block_size
    if scenario == "C":
        # 固定池最大并发：驱逐档单序列瞬时需要「预算 + 余量」块——新块先开启、
        # 封闭后才驱逐，稳态序列会瞬时摸到预算之上的块数。按稳态 +1 算会让
        # 池刚好装不下瞬时峰值，触发抢占重预填充抖动（实测 TPOT 抬高十倍）。
        # 余量按 block_size=256 时代实测有效的 2 块（512 token）换算成等价 token
        # 量，而不是固定 2 块——block_size 变小后固定块数余量线性缩水
        # （2*16=32 token 对同样的瞬时峰值远远不够，2026-07-28 block_size=16
        # 迁移时在 4096ctx/128budget_blocks 场景下实测复现过一次十倍 TPOT 抖动，
        # 换算成 token 余量后消失，见 results/stage4-paged-eviction-block16.md）。
        headroom_blocks = max(2, -(-512 // block_size))
        per_seq = (
            budget_blocks + headroom_blocks if mode != "full"
            else -(-(length + decode_tokens) // block_size)
        )
        batch = max(1, min(kv_blocks // per_seq, llm.config.max_num_seqs))
    else:
        batch = cfg.get("batch", 1)

    prompt_len = max(1, length - PROMPT_MARGIN)
    seed(length * 7 + budget_tokens)
    prompts = [[randint(0, 10000) for _ in range(prompt_len)] for _ in range(batch)]
    params = [
        SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=decode_tokens)
        for _ in range(batch)
    ]
    try:
        # warmup 也在保护范围内：KV 池装不下整条 prompt 时调度器断言失败，
        # 必须记为本格 OOM 而不是崩掉整轮矩阵。
        warmup_shapes(
            llm,
            lambda n: SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=n),
            prompt_len, batch,
        )
        # warmup 序列同样会触发驱逐：清零统计，只记正式运行的收益
        if llm.eviction is not None:
            from myvllm.engine.eviction import EvictionStats

            llm.eviction.stats = EvictionStats()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        with _BlockUsageProbe(llm) as probe:
            run = run_with_latency(llm, prompts, params)
        torch.cuda.synchronize()
    except oom_errors as e:
        return {"cell": {**base, "status": f"oom:{e!r}"[:300]}}

    stats = llm.eviction.stats if llm.eviction is not None else None
    protected = (
        (1 if llm.config.kv_eviction_protect_sink else 0)
        + llm.config.kv_eviction_recent_window + 1
    )
    return {"cell": {
        **base, "status": "ok", "batch": batch,
        "kv_blocks": kv_blocks, "budget_blocks": budget_blocks,
        "peak_pool_blocks": probe.peak_pool_blocks,
        "peak_seq_blocks": probe.peak_seq_blocks,
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
        # 收益分列（spec 3.3）：解引用只削带宽，归零回收才省显存
        "evicted_blocks": stats.evicted_blocks if stats else 0,
        "freed_blocks": stats.freed_blocks if stats else 0,
        "prefill_evictions": stats.prefill_evictions if stats else 0,
        "decode_evictions": stats.decode_evictions if stats else 0,
        "protection_shortfalls": stats.protection_shortfalls if stats else 0,
        # 保护块占预算比例（spec 4.3.2）：沉没块 + 近期窗口 + 未封闭尾块
        "protected_ratio": (
            round(protected / budget_blocks, 3) if mode != "full" else None
        ),
        **run.summary(),
    }}


def _perf_rows(model, scenario, modes, lengths, budget, decode_tokens, droot):
    from benchmarks.subprocess_quant import WorkerRequest, run_worker

    rows = []
    for mode in modes:
        for length in lengths:
            cfg = {"mode": mode, "scenario": scenario, "length": length,
                   "budget_tokens": budget}
            if decode_tokens is not None:
                cfg["decode_tokens"] = decode_tokens
            req = WorkerRequest(
                "eviction_matrix", model, None, cfg, kvcache_dtype="int8",
            )
            try:
                result = run_worker(
                    req, os.path.join(droot, f"{scenario}-{mode}-{length}")
                )
                cell = result["cell"]
            except RuntimeError as e:
                # 单格 worker 崩溃（如超预期 OOM 路径）：记录后继续其余格
                cell = {"mode": mode, "scenario": scenario, "length": length,
                        "budget_tokens": budget,
                        "status": f"worker_failed:{e}"[:300]}
            rows.append(cell)
            print(f"# {scenario}/{mode} ctx={length}: {cell.get('status')} "
                  f"tpot={cell.get('tpot_steady_mean_s')} "
                  f"evicted={cell.get('evicted_blocks')} "
                  f"freed={cell.get('freed_blocks')}", flush=True)
    return rows


def _quality_rows(model, modes, lengths, budget, droot):
    """needle 质量列：恢复率以 full 档为分母（spec 4.3.3）。"""
    from benchmarks.subprocess_quant import WorkerRequest, run_worker

    rows = []
    for mode in modes:
        for length in lengths:
            cfg = {"length": length,
                   "engine_kwargs": engine_kwargs_for(mode, budget)}
            req = WorkerRequest("needle", model, None, cfg, kvcache_dtype="int8")
            try:
                result = run_worker(
                    req, os.path.join(droot, f"needle-{mode}-{length}")
                )
            except RuntimeError as e:
                rows.append({"mode": mode, "budget_tokens": budget,
                             "length": length, "depth": None,
                             "status": f"worker_failed:{e}"[:300]})
                continue
            for cell in result["cells"]:
                rows.append({"mode": mode, "budget_tokens": budget, **cell})
                print(f"# needle/{mode} ctx={length} depth={cell['depth']}: "
                      f"{cell.get('accuracy')}", flush=True)
    return rows


def format_perf(rows: list[dict], modes: list[str], lengths: list[int]) -> str:
    index = {(r["mode"], r["length"]): r for r in rows}
    lines = []
    for title, key, scale, fmt in (
        ("稳态逐 token 延迟（ms）", "tpot_steady_mean_s", 1000, "{:.1f}"),
        ("单序列块表峰值（块）", "peak_seq_blocks", 1, "{:d}"),
        ("池占用峰值（块）", "peak_pool_blocks", 1, "{:d}"),
        ("驱逐块数（解引用口径）", "evicted_blocks", 1, "{:d}"),
        ("回收块数（显存口径）", "freed_blocks", 1, "{:d}"),
        ("总输出吞吐（tok/s）", "output_tok_s", 1, "{:.1f}"),
        ("并发数", "batch", 1, "{:d}"),
    ):
        lines.append(f"\n## {title}")
        lines.append("| 对照 | " + " | ".join(f"{c // 1024}K" for c in lengths) + " |")
        lines.append("|---|" + "--:|" * len(lengths))
        for mode in modes:
            cells = []
            for ctx in lengths:
                row = index.get((mode, ctx))
                value = row.get(key) if row and row["status"] == "ok" else None
                if row is None:
                    cells.append("—")
                elif row["status"] != "ok":
                    cells.append("OOM")
                else:
                    cells.append(fmt.format(round(value * scale) if fmt == "{:d}"
                                            else value * scale)
                                 if value is not None else "—")
            lines.append(f"| {mode} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def format_quality(rows: list[dict], modes: list[str]) -> str:
    """质量表 + 恢复率（分母 = full 档同格准确率）。"""
    full = {(r["length"], r["depth"]): r.get("accuracy")
            for r in rows if r["mode"] == "full" and r["status"] == "ok"}
    lines = ["\n## needle 准确率（恢复率以 full 为分母）"]
    lines.append("| 对照 | 长度 | depth | 准确率 | 恢复率 |")
    lines.append("|---|--:|--:|--:|--:|")
    for r in rows:
        if r["status"] != "ok":
            acc, rec = "OOM", "—"
        else:
            acc = f"{r['accuracy']:.2f}"
            base = full.get((r["length"], r["depth"]))
            rec = f"{r['accuracy'] / base:.2f}" if base else "—"
        lines.append(
            f"| {r['mode']} | {r['length']} | {r['depth']} | {acc} | {rec} |"
        )
    return "\n".join(lines)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=os.environ.get(
        "MYVLLM_TEST_MODEL_4B", os.path.expanduser("~/huggingface/Qwen3-4B")))
    p.add_argument("--scenario", choices=("A", "B", "C", "quality"), required=True)
    p.add_argument("--modes", default=None, help="逗号分隔对照组子集")
    p.add_argument("--lengths", default="4096,8192")
    p.add_argument("--budget", type=int, default=2048)
    p.add_argument("--decode-tokens", type=int, default=None)
    p.add_argument("--json", default=None)
    args = p.parse_args()

    modes = args.modes.split(",") if args.modes else list(MODES)
    lengths = [int(x) for x in args.lengths.split(",")]

    with tempfile.TemporaryDirectory() as droot:
        if args.scenario == "quality":
            rows = _quality_rows(args.model, modes, lengths, args.budget, droot)
            print("EVICTION_QUALITY " + json.dumps(rows, ensure_ascii=False))
            print(format_quality(rows, modes))
        else:
            rows = _perf_rows(args.model, args.scenario, modes, lengths,
                              args.budget, args.decode_tokens, droot)
            print("EVICTION_MATRIX " + json.dumps(rows, ensure_ascii=False))
            print(format_perf(rows, modes, lengths))
    if args.json:
        from benchmarks.protocol import write_result_document

        # 模型是原精度 Qwen3-4B（非 compressed-tensors 产物），没有 artifact manifest
        # 可读，故只把路径记进 config 参与指纹，不传 artifact_path。
        result, manifest = write_result_document(
            args.json,
            rows,
            config={
                "benchmark": "eviction_matrix",
                "scenario": args.scenario,
                "modes": modes,
                "lengths": lengths,
                "budget": args.budget,
                "decode_tokens": args.decode_tokens,
                "model": args.model,
            },
        )
        print(f"# 结果 {result}")
        print(f"# manifest {manifest}")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    raise SystemExit(main())
