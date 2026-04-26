"""基线矩阵 v2：四配置 × 五上下文长度的容量、峰值显存与首字/逐 token 延迟。

相对 v1 的三处变化：
1. 配置表来自 `benchmarks/baselines.py`，B2（原精度权重 + INT8 KV）不再缺列；
2. 延迟分段落地——`benchmarks/steploop.py` 逐序列记录首字与逐 token 延迟，
   v1 只报整段墙钟的局限就此关闭；
3. 按上下文长度逐格扫描并沿用 needle 的 per-length 精确配额：
   `max_model_len` / `max_num_batched_tokens` 都按本格长度给，否则按最长长度配额
   会让原精度权重的 warmup 峰值吃光 KV 池，掩盖真实交叉点。

一进程一 LLM（引擎用全局进程组与固定 shm），故每格单起子进程，走既有
`subprocess_quant` 协议。构建或调度失败按 OOM 记录原始断言 repr，不崩整轮。

运行：
    .venv/bin/python -m benchmarks.perf_matrix --fp ~/huggingface/Qwen3-4B \
        --w8a8 ~/huggingface/w8a8-community/llmc-a0.8
"""
import argparse
import json
import os
import sys
import tempfile

# 单格工作负载：batch=1 长上下文，直接给出「首字延迟随上下文长度怎么涨」。
# 输出 32 token 足以让逐 token 延迟的 p50/p99 有样本，又不至于在 32K 上拖太久。
DECODE_TOKENS = 32
# 提示词留给生成的余量：prompt 取 length - PROMPT_MARGIN，保证总长不越 max_model_len。
PROMPT_MARGIN = 64
# 长上下文并发格：验证「同一 KV 池买到多少并发」，batch 由该长度的池容量决定。
_OOM_ERRORS = (RuntimeError, AssertionError, MemoryError)


def op_perf(req) -> dict:
    """子进程：按本格长度精确配额建 LLM，跑固定负载并返回容量与延迟。"""
    from random import randint, seed

    import torch

    from myvllm import LLM, SamplingParams
    from benchmarks.kv_budget import budget_cell, probe_kv_budget
    from benchmarks.steploop import run_with_latency, warmup_shapes

    cfg = req.config
    length = cfg["length"]
    batch = cfg.get("batch", 1)
    decode_tokens = cfg.get("decode_tokens", DECODE_TOKENS)
    enforce_eager = cfg.get("enforce_eager", True)
    max_len = length + PROMPT_MARGIN
    oom_errors = (torch.cuda.OutOfMemoryError,) + _OOM_ERRORS

    torch.cuda.reset_peak_memory_stats()
    # 块数是环境相关量，必须连同预算分子一起记，否则跨配置比值不可解释。
    budget_probe = probe_kv_budget()
    try:
        llm = LLM(
            req.model_path, enforce_eager=enforce_eager, tensor_parallel_size=1,
            quantization=req.quantization, kvcache_dtype=req.kvcache_dtype,
            gpu_memory_utilization=0.9, max_model_len=max_len,
            max_num_batched_tokens=max_len,
        )
    except oom_errors as e:
        return {"length": length, "status": f"oom:{e!r}"[:300]}

    block_size = llm.config.kvcache_block_size
    kv_blocks = llm.config.num_kvcache_blocks
    capacity = {
        "kv_blocks": kv_blocks,
        "kv_tokens_capacity": kv_blocks * block_size,
        # 建好后的总占用（权重 + 按 util 填满的 KV 池），三配置会被 util 顶到近似
        # 常数；权重差异体现在 kv_blocks 而非此值。
        "total_mem_after_build_gb": round(torch.cuda.memory_allocated() / 1e9, 3),
        # 预算分子四项：跨配置比较块数时必须一并读，否则读不出环境漂移。
        **budget_cell(llm, budget_probe),
    }

    seed(0)
    prompt_len = max(1, length - PROMPT_MARGIN)
    prompts = [[randint(0, 10000) for _ in range(prompt_len)] for _ in range(batch)]
    params = [
        SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=decode_tokens)
        for _ in range(batch)
    ]
    try:
        # 预热本格会出现的 M：不预热的话首字延迟里裹着一次约两秒的 Triton 自动调优，
        # 测出来的是调优而不是预填充（详见 steploop.warmup_shapes）。
        warmup_shapes(
            llm,
            lambda n: SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=n),
            prompt_len, batch,
        )
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        run = run_with_latency(llm, prompts, params)  # LLM 即 LLMEngine
        torch.cuda.synchronize()
    except oom_errors as e:
        return {"length": length, "status": f"oom:{e!r}"[:300], **capacity}

    return {
        "length": length,
        "batch": batch,
        "prompt_len": prompt_len,
        "decode_tokens": decode_tokens,
        "status": "ok",
        "enforce_eager": enforce_eager,
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
        **capacity,
        **run.summary(),
    }


def format_matrix(matrix: dict, lengths: list[int]) -> str:
    """把 {label: {length: cell}} 渲染为对照表；OOM 格标 OOM 不留空。"""
    lines = []
    for metric, key, unit, scale in (
        ("KV 池容量", "kv_tokens_capacity", "token", 1),
        ("峰值显存", "peak_mem_gb", "GB", 1),
        ("首字延迟", "ttft_mean_s", "ms", 1000),
        ("逐 token 延迟", "tpot_steady_mean_s", "ms", 1000),
    ):
        lines.append(f"\n## {metric}（{unit}）")
        lines.append("| 配置 | " + " | ".join(f"{n // 1024}K" for n in lengths) + " |")
        lines.append("|---|" + "--:|" * len(lengths))
        for label, cells in matrix.items():
            row = []
            for length in lengths:
                cell = cells.get(str(length)) or cells.get(length)
                if cell is None:
                    row.append("—")
                elif cell.get("status") != "ok" or cell.get(key) is None:
                    row.append("OOM" if cell is not None else "—")
                else:
                    value = cell[key] * scale
                    row.append(f"{value:.1f}" if scale != 1 else f"{value:,}")
            lines.append(f"| {label} | " + " | ".join(row) + " |")
    return "\n".join(lines)


def format_budget_audit(matrix: dict, lengths: list[int], groups: dict) -> str:
    """KV 池预算审计：同权重下不同 KV 精度的预算分子必须相等，不等即环境漂移。

    没有这一节时，「INT8 KV 把池翻了几倍」读起来像量化的性质，实际上可能只是两次
    子进程之间桌面显存变了。分子与 `kvcache_dtype` 无关，是一条可机检的不变量。

    Args:
        groups: {权重路径: [标签]}，同组内的格才可互相比较块数。
    """
    from benchmarks.kv_budget import blocks_needed, drift_note

    lines = ["\n## KV 池预算审计（块数是环境相关量，跨配置比较前先看这里）",
             "| 长度 | 配置 | 实得块数 | 该长度需要 | 预算 MiB | 环境占用 MiB "
             "| 环境清零后块数（上界） |",
             "|---|---|--:|--:|--:|--:|--:|"]
    warnings = []
    for length in lengths:
        for labels in groups.values():
            group_cells = {}
            for label in labels:
                cells = matrix.get(label, {})
                cell = cells.get(str(length)) or cells.get(length)
                if cell is None or not cell.get("budget_bytes"):
                    continue
                group_cells[label] = cell
                blocks = cell.get("kv_blocks") or 0
                block_size = (cell["kv_tokens_capacity"] // blocks) if blocks else 0
                need = blocks_needed(length, block_size) if block_size else 0
                lines.append(
                    f"| {length // 1024}K | {label} | {blocks} | {need or '—'} "
                    f"| {cell['budget_bytes'] / 2**20:.0f} "
                    f"| {cell['env_occupied_bytes'] / 2**20:.0f} "
                    f"| {cell['blocks_at_zero_env']} |"
                )
            note = drift_note(group_cells)
            if note:
                warnings.append(f"- {length // 1024}K，{'/'.join(group_cells)}：{note}")
    if warnings:
        lines.append("\n**环境漂移告警——以下长度的跨配置块数比不可用作结论：**")
        lines.extend(warnings)
    else:
        lines.append("\n预算分子跨配置一致，块数比可用作结论。")
    return "\n".join(lines)


def main() -> int:
    from benchmarks.baselines import LENGTHS, build_configs
    from benchmarks.subprocess_quant import WorkerRequest, run_worker

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fp", required=True, help="原精度基线模型路径")
    p.add_argument("--w8a8", required=True, help="compressed-tensors W8A8 产物路径")
    p.add_argument("--lengths", default=None,
                   help="逗号分隔的上下文长度，默认 2K/4K/8K/16K/32K")
    p.add_argument("--labels", default=None, help="逗号分隔的基线标签子集")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--decode-tokens", type=int, default=DECODE_TOKENS)
    p.add_argument("--enforce-eager", default="1",
                   help="1=eager（默认）；0=启用 CUDA graph 捕获")
    args = p.parse_args()

    lengths = ([int(x) for x in args.lengths.split(",")] if args.lengths else LENGTHS)
    configs = build_configs(
        args.fp, args.w8a8, args.labels.split(",") if args.labels else None
    )
    matrix: dict[str, dict] = {}
    with tempfile.TemporaryDirectory() as droot:
        for baseline in configs:
            cells = {}
            for length in lengths:
                cfg = {
                    "length": length, "batch": args.batch,
                    "decode_tokens": args.decode_tokens,
                    "enforce_eager": args.enforce_eager == "1",
                }
                req = WorkerRequest(
                    "perf", baseline.model_path, baseline.quantization, cfg,
                    kvcache_dtype=baseline.kvcache_dtype,
                )
                cells[length] = run_worker(
                    req, os.path.join(droot, f"{baseline.label}-{length}")
                )
                print(f"# {baseline.code} {baseline.label} @{length}: "
                      f"{cells[length].get('status')}", flush=True)
            matrix[baseline.label] = cells
    print("PERF_MATRIX " + json.dumps(matrix, ensure_ascii=False))
    print(format_matrix(matrix, lengths))
    # 同权重的基线才可互比块数（B0/B2 一组、B1/B3 一组）。
    groups: dict[str, list[str]] = {}
    for baseline in configs:
        groups.setdefault(baseline.model_path, []).append(baseline.label)
    print(format_budget_audit(matrix, lengths, groups))
    return 0


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    raise SystemExit(main())
