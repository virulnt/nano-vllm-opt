"""Critical-pressure active KV 在长上下文与固定显存并发场景下的评测矩阵。"""

import argparse
import json
import os
import sys
import tempfile

# full 不开驱逐；paged 使用唯一的 V/K page-mean score 策略。
MODES = ("full", "paged")
# 场景 → 解码长度：A 短输出；B 长输出；C 按完整上下文估算并发起点。
SCENARIO_DECODE = {"A": 128, "B": 1536}
PROMPT_MARGIN = 64
_OOM_ERRORS = (RuntimeError, AssertionError, MemoryError)


def engine_kwargs_for(mode: str, min_retained_tokens: int) -> dict:
    """按对照组构造 kv_eviction_* 引擎参数。"""
    if mode == "full":
        return {}
    if mode not in MODES:
        raise ValueError(f"未知 mode：{mode}")
    return {"kv_eviction_min_retained_tokens": min_retained_tokens}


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
            self.peak_pool_blocks = max(self.peak_pool_blocks, len(manager.used_block_ids))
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
    from tests.benchmarks.serving_common import warmup_shapes
    from tests.benchmarks.steploop import run_decode_diagnostic

    cfg = req.config
    mode = cfg["mode"]
    scenario = cfg["scenario"]
    length = cfg["length"]
    min_retained_tokens = cfg["min_retained_tokens"]
    base_seed = cfg.get("seed", 0)
    repeat = cfg.get("repeat", 0)
    decode_tokens = cfg.get("decode_tokens", SCENARIO_DECODE.get(scenario, 128))
    max_len = length + decode_tokens + PROMPT_MARGIN
    oom_errors = (torch.cuda.OutOfMemoryError,) + _OOM_ERRORS
    base = {
        "mode": mode,
        "scenario": scenario,
        "length": length,
        "min_retained_tokens": min_retained_tokens,
        "repeat": repeat,
    }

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
            **engine_kwargs_for(mode, min_retained_tokens),
        )
    except oom_errors as e:
        return {"cell": {**base, "status": f"oom:{e!r}"[:300]}}

    block_size = llm.config.kvcache_block_size
    kv_blocks = llm.config.num_kvcache_blocks
    min_retained_blocks = min_retained_tokens // block_size
    if scenario == "C":
        # Active eviction 只在 preemption 已发生后按需回收，不能再用 retention floor
        # 当成稳定态单序列 KV 封顶；并发起点统一按完整上下文计算。
        per_seq = -(-(length + decode_tokens) // block_size)
        batch = max(1, min(kv_blocks // per_seq, llm.config.max_num_seqs))
    else:
        batch = cfg.get("batch", 1)

    prompt_len = max(1, length - PROMPT_MARGIN)
    # base_seed 参与哈希使正式重跑可控且可复现；repeat 偏移让同一格的多次重复
    # 使用不同 prompt，避免重复测量同一条 prompt 掩盖真实方差。
    seed(base_seed * 1_000_003 + length * 7 + min_retained_tokens + repeat)
    prompts = [[randint(0, 10000) for _ in range(prompt_len)] for _ in range(batch)]
    params = [SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=decode_tokens) for _ in range(batch)]
    try:
        # warmup 也在保护范围内：KV 池装不下整条 prompt 时调度器断言失败，
        # 必须记为本格 OOM 而不是崩掉整轮矩阵。
        warmup_shapes(
            llm,
            lambda n: SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=n),
            prompt_len,
            batch,
        )
        # warmup 的 preemption 不能给正式 workload 提前取得 CRITICAL 资格；统计与
        # 历史状态都必须隔离，否则正式样本会出现零 preemption 却发生 reclaim 的假证据。
        if llm.eviction is not None:
            from dataclasses import fields

            from myvllm.engine.eviction import EvictionStats

            for field in fields(EvictionStats):
                setattr(llm.eviction.stats, field.name, 0)
            llm.scheduler.clear_kv_pressure_history()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        with _BlockUsageProbe(llm) as probe:
            run = run_decode_diagnostic(llm, prompts, params)
        torch.cuda.synchronize()
    except oom_errors as e:
        return {"cell": {**base, "status": f"oom:{e!r}"[:300]}}

    stats = llm.eviction.stats if llm.eviction is not None else None
    protected = llm.config.kv_eviction_recent_window + 1
    return {
        "cell": {
            **base,
            "status": "ok",
            "batch": batch,
            "kv_blocks": kv_blocks,
            "min_retained_blocks": min_retained_blocks,
            "peak_pool_blocks": probe.peak_pool_blocks,
            "peak_seq_blocks": probe.peak_seq_blocks,
            "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
            # 收益分列（spec 3.3）：解引用只削带宽，归零回收才省显存
            "evicted_blocks": stats.evicted_blocks if stats else 0,
            "freed_blocks": stats.freed_blocks if stats else 0,
            "critical_entries": stats.critical_entries if stats else 0,
            "critical_steps": stats.critical_steps if stats else 0,
            "lossy_reclaim_attempts": stats.lossy_reclaim_attempts if stats else 0,
            "lossy_reclaim_successes": stats.lossy_reclaim_successes if stats else 0,
            "preemptions": stats.preemptions if stats else 0,
            "recomputed_prefill_tokens": stats.recomputed_prefill_tokens if stats else 0,
            "preemptions_avoided": stats.preemptions_avoided if stats else 0,
            # 仅作配置解释：近期保护窗口相对 retention floor 的比例。
            "protected_to_floor_ratio": (
                round(protected / min_retained_blocks, 3) if mode != "full" else None
            ),
            **run.summary(),
        }
    }


def _perf_rows(model, scenario, modes, lengths, min_retained_tokens, decode_tokens, droot, seed=0, repeats=1):
    """跑性能矩阵，每格重复 `repeats` 次。

    repeat 循环在最外层、mode 循环在给定 `modes` 顺序下居中：同一顺序内的
    重复次数之间只有 prompt（由 seed+repeat 派生）不同，其余环境不变，这样
    重复间的方差可以直接回答 D0 的问题——顺序效应是否稳定复现，还是噪声。
    """
    from tests.benchmarks.subprocess_quant import WorkerRequest, run_worker

    rows = []
    for repeat in range(repeats):
        for mode in modes:
            for length in lengths:
                cfg = {
                    "mode": mode,
                    "scenario": scenario,
                    "length": length,
                    "min_retained_tokens": min_retained_tokens,
                    "seed": seed,
                    "repeat": repeat,
                }
                if decode_tokens is not None:
                    cfg["decode_tokens"] = decode_tokens
                req = WorkerRequest(
                    "eviction_matrix",
                    model,
                    None,
                    cfg,
                    kvcache_dtype="int8",
                )
                try:
                    result = run_worker(
                        req,
                        os.path.join(droot, f"{scenario}-{mode}-{length}-r{repeat}"),
                    )
                    cell = result["cell"]
                except RuntimeError as e:
                    # 单格 worker 崩溃（如超预期 OOM 路径）：记录后继续其余格
                    cell = {
                        "mode": mode,
                        "scenario": scenario,
                        "length": length,
                        "min_retained_tokens": min_retained_tokens,
                        "repeat": repeat,
                        "status": f"worker_failed:{e}"[:300],
                    }
                rows.append(cell)
                print(
                    f"# {scenario}/{mode} ctx={length} repeat={repeat}: "
                    f"{cell.get('status')} "
                    f"tpot={cell.get('decode_interval_mean_s')} "
                    f"evicted={cell.get('evicted_blocks')} "
                    f"freed={cell.get('freed_blocks')}",
                    flush=True,
                )
    return rows


def format_perf(rows: list[dict], modes: list[str], lengths: list[int]) -> str:
    """按 (mode, length) 聚合所有 repeat：repeats>1 时 TPOT 列另附 std，避免
    多次重复的方差被字典覆盖悄悄丢弃（这正是 D0 要暴露的问题）。
    """
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        groups.setdefault((row["mode"], row["length"]), []).append(row)
    lines = []
    for title, key, scale, fmt in (
        ("稳态逐 token 延迟（ms）", "decode_interval_mean_s", 1000, "{:.1f}"),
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
                cell_rows = groups.get((mode, ctx), [])
                ok_values = [r.get(key) for r in cell_rows if r.get("status") == "ok" and r.get(key) is not None]
                total = len(cell_rows)
                ok = len(ok_values)
                if not cell_rows:
                    cells.append("—")
                elif not ok_values:
                    cells.append("OOM")
                else:
                    mean = sum(ok_values) / ok
                    # 部分 repeat 失败时必须显式标出失败数，不能让均值看起来
                    # 像是全部重复都成功——benchmarks.md 禁止删掉异常结果后
                    # 只展示成功样本。
                    suffix = f" ({ok}/{total})" if ok < total else ""
                    if fmt == "{:d}":
                        cells.append(fmt.format(round(mean * scale)) + suffix)
                    elif ok > 1:
                        # 样本标准差（n-1），不是总体标准差；n=ok 个重复。
                        variance = sum((v - mean) ** 2 for v in ok_values) / (ok - 1)
                        std = variance**0.5
                        cells.append(f"{fmt.format(mean * scale)}±{fmt.format(std * scale)} (n={ok}){suffix}")
                    else:
                        cells.append(fmt.format(mean * scale) + suffix)
            lines.append(f"| {mode} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model", default=os.environ.get("MYVLLM_TEST_MODEL_4B", os.path.expanduser("~/huggingface/Qwen3-4B"))
    )
    p.add_argument("--scenario", choices=("A", "B", "C"), required=True)
    p.add_argument("--modes", default=None, help="逗号分隔对照组子集")
    p.add_argument("--lengths", default="4096,8192")
    p.add_argument("--min-retained-tokens", type=int, default=2048)
    p.add_argument("--decode-tokens", type=int, default=None)
    p.add_argument("--seed", type=int, default=0, help="prompt 生成种子，写入 manifest 供正式结果复现")
    p.add_argument("--repeats", type=int, default=1, help="每格重复次数")
    p.add_argument("--json", default=None)
    args = p.parse_args()

    modes = args.modes.split(",") if args.modes else list(MODES)
    lengths = [int(x) for x in args.lengths.split(",")]

    with tempfile.TemporaryDirectory() as droot:
        rows = _perf_rows(
            args.model,
            args.scenario,
            modes,
            lengths,
            args.min_retained_tokens,
            args.decode_tokens,
            droot,
            seed=args.seed,
            repeats=args.repeats,
        )
        print("EVICTION_MATRIX " + json.dumps(rows, ensure_ascii=False))
        print(format_perf(rows, modes, lengths))
    if args.json:
        from hashlib import sha256

        from tests.benchmarks.protocol import write_result_document

        # 模型是原精度 Qwen3-4B（非 compressed-tensors 产物），没有 artifact manifest
        # 可读，故只把路径记进 config 参与指纹，不传 artifact_path。prompt 由
        # randint(seed) 合成而非读自数据集文件，指纹用 seed 派生，不物化整批
        # prompt 求哈希。
        result, manifest = write_result_document(
            args.json,
            rows,
            config={
                "benchmark": "eviction_matrix",
                "scenario": args.scenario,
                "modes": modes,
                "lengths": lengths,
                "min_retained_tokens": args.min_retained_tokens,
                "decode_tokens": args.decode_tokens,
                "model": args.model,
                "seed": args.seed,
            },
            dataset_fingerprint=sha256(f"synthetic-seed-{args.seed}".encode()).hexdigest(),
            repeats=args.repeats,
        )
        print(f"# 结果 {result}")
        print(f"# manifest {manifest}")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    raise SystemExit(main())
