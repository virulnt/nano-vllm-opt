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

加 `--fp8 <FP8_DYNAMIC 产物>` 展开 B4（FP8 权重 + FP16 KV），`--out` 把矩阵按
`benchmarks/protocol.py` 落盘（结果 + manifest 成对）。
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
    from benchmarks.protocol import fingerprint_dataset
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
    # 指纹在子进程里对**真正喂进去的** token 求，而不是在父进程按 seed 重算一遍：
    # 复算等于把生成逻辑抄成两份，一旦哪天改了 prompt 构造方式，指纹会继续"对得上"
    # 却不再描述实际输入。父进程把各格指纹再聚合成整轮的 dataset_fingerprint。
    prompts_fingerprint = fingerprint_dataset({"tokens": p} for p in prompts)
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
        return {"length": length, "status": f"oom:{e!r}"[:300],
                "prompts_fingerprint": prompts_fingerprint, **capacity}

    return {
        "length": length,
        "batch": batch,
        "prompt_len": prompt_len,
        "decode_tokens": decode_tokens,
        "prompts_fingerprint": prompts_fingerprint,
        "status": "ok",
        "enforce_eager": enforce_eager,
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
        **capacity,
        **run.summary(),
    }


def failure_mark(status: str) -> str:
    """把失败格的原始 status 分成「真 CUDA OOM」与「其它失败」两类。

    `op_perf` 有意把 `AssertionError` 也算进失败集合（引擎在 KV 池装不下该长度时
    是断言失败而非 OOM），但把两者都渲染成 OOM 会制造假证据：真 OOM 说明显存确实
    耗尽；而「池建起来了，但一条 32K 序列排不进去」（`scheduler.py` 的
    `assert scheduled_seqs`）时可用显存还剩不少。判据取 status 里的异常 repr，
    因此对历史 JSON 同样成立。
    """
    return "OOM" if "OutOfMemoryError" in status or "out of memory" in status else "失败"


def format_matrix(matrix: dict, lengths: list[int]) -> str:
    """把 {label: {length: cell}} 渲染为对照表；失败格标原因不留空。"""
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
                elif cell.get("status") != "ok":
                    row.append(failure_mark(cell["status"]))
                elif cell.get(key) is None:
                    # 跑成功但该指标无样本（如只出 1 个 token 时没有 TPOT 间隔），
                    # 与失败不是一回事，留空号而不是记成失败。
                    row.append("—")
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
    p.add_argument("--w8a8", required=True,
                   help="compressed-tensors int-quantized（W8A8-INT8）产物路径")
    p.add_argument("--fp8", default=None,
                   help="compressed-tensors float-quantized（FP8_DYNAMIC）产物路径；"
                        "给了才展开 B4")
    p.add_argument("--lengths", default=None,
                   help="逗号分隔的上下文长度，默认 2K/4K/8K/16K/32K")
    p.add_argument("--labels", default=None, help="逗号分隔的基线标签子集")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--decode-tokens", type=int, default=DECODE_TOKENS)
    p.add_argument("--enforce-eager", default="1",
                   help="1=eager（默认）；0=启用 CUDA graph 捕获")
    p.add_argument("--out", default=None,
                   help="结果 JSON 路径；同时写同名 .manifest.json（运行身份）")
    args = p.parse_args()

    lengths = ([int(x) for x in args.lengths.split(",")] if args.lengths else LENGTHS)
    configs = build_configs(
        args.fp, args.w8a8, args.labels.split(",") if args.labels else None,
        fp8=args.fp8,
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
    # 同权重的基线才可互比块数（B0/B2 一组、B1/B3 一组、B4 独立一组）。
    groups: dict[str, list[str]] = {}
    for baseline in configs:
        groups.setdefault(baseline.model_path, []).append(baseline.label)
    print(format_budget_audit(matrix, lengths, groups))
    if args.out:
        from benchmarks.protocol import (
            artifact_lineage,
            fingerprint_dataset,
            write_result_document,
        )

        # 不传 artifact_path：一次运行同时用到两三份权重来源，而该参数只收一份。
        # 改为把每条来源的量化血缘（compressed-tensors format + 版本）一起写进
        # config——INT8 与 FP8 是两份不同产物，表里少了这一项就说不清某一行是
        # 哪条血缘跑出来的。
        config = {
            "seed": 0,  # op_perf 用 seed(0) 生成 prompt token
            "benchmark": "perf_matrix",
            "models": {b.label: b.model_path for b in configs},
            "lineage": {b.label: artifact_lineage(b.model_path) for b in configs},
            "quantization": {b.label: b.quantization for b in configs},
            "kvcache_dtype": {b.label: b.kvcache_dtype for b in configs},
            "lengths": lengths,
            "batch": args.batch,
            "decode_tokens": args.decode_tokens,
            "enforce_eager": args.enforce_eager == "1",
        }
        # 整轮的数据身份 = 各格实际输入指纹按 (label, length) 顺序聚合；
        # 建引擎就 OOM 的格没有输入，如实记 None 而不是跳过——跳过会让"少跑了一格"
        # 与"某格换了输入"聚合出同一个指纹。
        dataset_fingerprint = fingerprint_dataset(
            {"label": b.label, "length": length,
             "prompts": (matrix[b.label].get(length) or {}).get("prompts_fingerprint")}
            for b in configs for length in lengths
        )
        # warmup=1：每格跑一遍 warmup_shapes（覆盖本格全部 M）后才计时；
        # repeats=1：每格一次测量，逐 token 延迟的分位数来自格内 32 个 token。
        result, manifest = write_result_document(
            args.out, matrix, config=config,
            dataset_fingerprint=dataset_fingerprint, warmup=1, repeats=1,
        )
        print(f"# wrote {result} + {manifest}", flush=True)
    return 0


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    raise SystemExit(main())
