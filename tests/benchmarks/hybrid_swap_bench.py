"""Qwen3.5 hybrid-state swap 的固定 trace 四档对照。

同一条 trace（相同 prompt、相同抢占边界）在四档下各跑一次：

```text
A  no-preempt          不触发抢占的上界
B  recompute           既有 destructive preempt → 重新 prefill
C  sync-swap           checkpoint/restore 全程阻塞，只作 transfer-path 对照
D  async-swap          候选实现：copy stream 与模型计算重叠
```

抢占边界按**逻辑 token 状态**定义（"该请求缓存了首个 prefill chunk 之后"、"该请求产出
第 N 个 token 之后"），不是 step 序号——只有这样四档才在同一个语义边界上被打断，B 的
重新 prefill 步数与 D 的恢复步数不同也不会让 trace 失配。

一个子进程建一次引擎、跑完同一 recovery 配置下的两档（A/B 或 C/D）：`preemption_recovery`
是构建期配置，跨档必须换引擎，但同组的两档只差 harness 是否阻塞，可以共用。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

# 脚本直接执行时仓库根不在 sys.path；必须在 package import 前补入。
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

ARM_LABELS = {
    "A": "no-preempt",
    "B": "recompute",
    "C": "sync-swap",
    "D": "async-swap",
}
# recovery 配置 → 该配置下可测的档；组内共用一个引擎。
ARM_GROUPS = {"recompute": ("A", "B"), "hybrid_swap": ("C", "D")}
ARM_RECOVERY = {arm: group for group, arms in ARM_GROUPS.items() for arm in arms}

# KV 精度轴的执行前提由 Config 强制（原精度走 flash_attn + 256 块，FP8 走 triton + 16 块）。
KV_PROFILES = {
    "fp16": {"attention_backend": "flash_attn", "kvcache_block_size": 256},
    "fp8_per_token_head": {"attention_backend": "triton", "kvcache_block_size": 16},
}
WEIGHT_DIRS = {
    "bf16": "Qwen3.5-4B",
    "int8_w8a8": "Qwen3.5-4B-W8A8",
    "fp8_w8a8": "Qwen3.5-4B-W8A8-FP8",
}

DECODE_TOKENS = 32
DEFAULT_CONTEXTS = (1024, 4096, 8192)
PROMPT_SEED = 20260908


def trace_events(decode_tokens: int) -> list[dict]:
    """固定 trace 的两个抢占边界：R1 的 chunked prefill 中段与 R0 的 decode 中段。

    decode 边界取输出长度的一半而不是靠前的固定值：两次抢占必须错开，否则两条请求
    会同时离开可执行集合，异步档就没有任何可重叠的计算，测到的只是空转轮询。
    """
    return [
        {"kind": "prefill_mid", "target": 1},
        {"kind": "decode_mid", "target": 0, "after_output_tokens": max(4, decode_tokens // 2)},
    ]


_OOM_ERRORS = ("OutOfMemoryError", "MemoryError")


# --- 纯函数：trace、cell 展开与判读 ------------------------------------------------


def make_prompts(context: int, num_requests: int = 2, seed: int = PROMPT_SEED) -> list[list[int]]:
    """构造固定 trace 的 prompt token ids。

    每条请求用不同 token，避免同进程内前后档之间发生意外的内容重合。
    """
    from random import Random

    rng = Random(seed)
    return [[rng.randint(0, 10000) for _ in range(context)] for _ in range(num_requests)]


def prompt_fingerprint(prompts: list[list[int]]) -> str:
    """prompt token ids 的顺序敏感指纹，写进 manifest 供复现核对。"""
    digest = hashlib.sha256()
    for prompt in prompts:
        digest.update(json.dumps(prompt, separators=(",", ":")).encode("utf-8"))
    return digest.hexdigest()


def output_fingerprint(token_ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(token_ids, separators=(",", ":")).encode("utf-8")).hexdigest()


def expand_groups(
    contexts: list[int], kv_dtypes: list[str], weights: list[str], arms: list[str]
) -> list[dict]:
    """展开 (context, kv, weights, recovery) 子进程任务；同 recovery 的档合并成一次建模。"""
    groups = []
    for weight in weights:
        for kv_dtype in kv_dtypes:
            for context in contexts:
                for recovery, group_arms in ARM_GROUPS.items():
                    selected = [arm for arm in group_arms if arm in arms]
                    if not selected:
                        continue
                    groups.append(
                        {
                            "weights": weight,
                            "kvcache_dtype": kv_dtype,
                            "context": context,
                            "preemption_recovery": recovery,
                            "arms": selected,
                        }
                    )
    return groups


def equality_matrix(cells: list[dict]) -> list[dict]:
    """按 (weights, kv, context) 分组比较各档的输出 token 是否逐 token 相同。

    对比的是同一格内不同档的同一条请求；缺档或失败格记为 `unavailable`，不当作相同。
    """
    index: dict[tuple, dict[str, dict]] = {}
    for cell in cells:
        key = (cell["weights"], cell["kvcache_dtype"], cell["context"])
        index.setdefault(key, {})[cell["arm"]] = cell
    rows = []
    for key, arms in sorted(index.items()):
        baseline = arms.get("A")
        for arm, cell in sorted(arms.items()):
            if arm == "A":
                continue
            if baseline is None or baseline.get("status") != "ok" or cell.get("status") != "ok":
                verdict = "unavailable"
                mismatched = None
            else:
                mismatched = [
                    request["index"]
                    for request, base_request in zip(cell["requests"], baseline["requests"])
                    if request["output_token_ids"] != base_request["output_token_ids"]
                ]
                verdict = "equal" if not mismatched else "mismatch"
            rows.append(
                {
                    "weights": key[0],
                    "kvcache_dtype": key[1],
                    "context": key[2],
                    "arm": arm,
                    "baseline": "A",
                    "verdict": verdict,
                    "mismatched_requests": mismatched,
                }
            )
    return rows


def _event_metric(cell: dict | None, kind: str, key: str) -> float | None:
    """取该格某个抢占边界的指标；缺格、失败格或缺项一律返回 None，不补 0。"""
    if cell is None or cell.get("status") != "ok":
        return None
    for event in cell["events"]:
        if event["kind"] == kind:
            return event.get(key)
    return None


def format_resume_table(cells: list[dict], contexts: list[int], kind: str = "decode_mid") -> str:
    """恢复到同一逻辑边界的耗时（ms）。

    两个抢占边界必须分开看：`prefill_mid` 的恢复时间里含未缓存 prompt 后缀的正常
    prefill，四档都要付；只有 `decode_mid` 才是纯恢复代价的对比。
    """
    index = {(cell["weights"], cell["kvcache_dtype"], cell["context"], cell["arm"]): cell for cell in cells}
    keys = sorted({(cell["weights"], cell["kvcache_dtype"]) for cell in cells})
    lines = []
    for weights, kv_dtype in keys:
        lines.append(f"\n## {kind} 抢占恢复耗时（ms）· {weights} 权重 / {kv_dtype} KV")
        lines.append("| 档 | " + " | ".join(f"{c}" for c in contexts) + " |")
        lines.append("|---|" + "--:|" * len(contexts))
        for arm in ("B", "C", "D"):
            row = []
            for context in contexts:
                cell = index.get((weights, kv_dtype, context, arm))
                value = _event_metric(cell, kind, "resume_ready_s")
                if cell is None:
                    row.append("—")
                elif cell.get("status") != "ok":
                    row.append(cell["status"].split(":")[0])
                else:
                    row.append(f"{value * 1000:.1f}" if value is not None else "—")
            lines.append(f"| {arm} {ARM_LABELS[arm]} | " + " | ".join(row) + " |")
    return "\n".join(lines)


def format_transfer_table(cells: list[dict], contexts: list[int]) -> str:
    """同步档的纯 transfer 阻塞时间（ms）：D2H + 资源交接 + H2D + unpack 的关键路径成本。"""
    index = {(cell["weights"], cell["kvcache_dtype"], cell["context"]): cell for cell in cells if cell["arm"] == "C"}
    keys = sorted({(cell["weights"], cell["kvcache_dtype"]) for cell in cells})
    lines = []
    for weights, kv_dtype in keys:
        lines.append(f"\n## C sync-swap 的 checkpoint/restore 阻塞时间（ms）· {weights} 权重 / {kv_dtype} KV")
        lines.append("| 抢占边界 | " + " | ".join(f"{c}" for c in contexts) + " |")
        lines.append("|---|" + "--:|" * len(contexts))
        for kind in ("prefill_mid", "decode_mid"):
            row = []
            for context in contexts:
                value = _event_metric(index.get((weights, kv_dtype, context)), kind, "blocking_wait_s")
                row.append(f"{value * 1000:.1f}" if value is not None else "—")
            lines.append(f"| {kind} | " + " | ".join(row) + " |")
    return "\n".join(lines)


def format_wall_table(cells: list[dict], contexts: list[int]) -> str:
    """整条 trace 的完成时间（ms）：抢占恢复策略对端到端的净影响。"""
    index = {(cell["weights"], cell["kvcache_dtype"], cell["context"], cell["arm"]): cell for cell in cells}
    keys = sorted({(cell["weights"], cell["kvcache_dtype"]) for cell in cells})
    lines = []
    for weights, kv_dtype in keys:
        lines.append(f"\n## trace 完成时间（ms）· {weights} 权重 / {kv_dtype} KV")
        lines.append("| 档 | " + " | ".join(f"{c}" for c in contexts) + " |")
        lines.append("|---|" + "--:|" * len(contexts))
        for arm in ("A", "B", "C", "D"):
            row = []
            for context in contexts:
                cell = index.get((weights, kv_dtype, context, arm))
                if cell is None:
                    row.append("—")
                elif cell.get("status") != "ok":
                    row.append(cell["status"].split(":")[0])
                else:
                    row.append(f"{cell['wall_s'] * 1000:.1f}")
            lines.append(f"| {arm} {ARM_LABELS[arm]} | " + " | ".join(row) + " |")
    return "\n".join(lines)


def format_bytes_table(cells: list[dict]) -> str:
    """checkpoint 分项字节数：KV payload / scale / GDN conv / GDN recurrent。"""
    lines = [
        "\n## checkpoint 字节数（每次抢占）",
        "| 权重 | KV | context | KV payload | KV scale | GDN conv | GDN recurrent | 合计 |",
        "|---|---|--:|--:|--:|--:|--:|--:|",
    ]
    seen = set()
    for cell in sorted(cells, key=lambda c: (c["weights"], c["kvcache_dtype"], c["context"])):
        if cell.get("status") != "ok":
            continue
        for event in cell["events"]:
            parts = event.get("checkpoint_bytes")
            if not parts:
                continue
            key = (cell["weights"], cell["kvcache_dtype"], cell["context"], event["kind"])
            if key in seen:
                continue
            seen.add(key)
            lines.append(
                f"| {cell['weights']} | {cell['kvcache_dtype']} | {cell['context']} ({event['kind']}) | "
                f"{parts['kv_payload']:,} | {parts['kv_scale']:,} | {parts['gdn_conv']:,} | "
                f"{parts['gdn_recurrent']:,} | {parts['total']:,} |"
            )
    return "\n".join(lines)


def format_equality_table(rows: list[dict]) -> str:
    lines = [
        "\n## 输出 token 一致性（对照 A no-preempt）",
        "| 权重 | KV | context | 档 | 结论 |",
        "|---|---|--:|---|---|",
    ]
    for row in rows:
        detail = row["verdict"]
        if row["verdict"] == "mismatch":
            detail = f"mismatch: 请求 {row['mismatched_requests']}"
        lines.append(
            f"| {row['weights']} | {row['kvcache_dtype']} | {row['context']} | "
            f"{row['arm']} {ARM_LABELS[row['arm']]} | {detail} |"
        )
    return "\n".join(lines)


# --- 子进程：一次建模跑完同组各档 --------------------------------------------------


def _snapshot_stats(stats) -> dict[str, int]:
    keys = (
        "preemptions",
        "recomputed_prefill_tokens",
        "swap_preemptions",
        "swap_out_bytes",
        "swap_overflow_recompute",
        "swap_failures",
        "swapped_requests_peak",
    )
    return {key: getattr(stats, key, 0) for key in keys}


def _run_arm(llm, arm: str, prompts: list[list[int]], decode_tokens: int) -> dict:
    """在一个已建好的引擎上跑完整条 trace，返回该档的原始观测。"""
    from time import perf_counter

    import torch

    from myvllm import SamplingParams
    from myvllm.engine.sequence import SequenceStatus

    scheduler = llm.scheduler
    scheduler.clear_kv_pressure_history()
    # peak 是取最大值而不是累加的字段，跨档做差会被上一档的峰值吃掉。
    scheduler.stats.swapped_requests_peak = 0
    stats_before = _snapshot_stats(scheduler.stats)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    for prompt in prompts:
        llm.add_request(prompt, SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=decode_tokens))
    sequences = list(scheduler.waiting)
    assert len(sequences) == len(prompts)

    pending_events = trace_events(decode_tokens) if arm != "A" else []
    fired_events: list[dict] = []
    first_token_at: dict[int, float] = {}
    finished_at: dict[int, float] = {}
    outputs: dict[int, list[int]] = {sequence.seq_id: [] for sequence in sequences}

    def observe(now: float) -> None:
        for sequence in sequences:
            if sequence.num_completion_tokens > 0 and sequence.seq_id not in first_token_at:
                first_token_at[sequence.seq_id] = now
            if sequence.is_finished and sequence.seq_id not in finished_at:
                finished_at[sequence.seq_id] = now
        for event in fired_events:
            sequence = sequences[event["target"]]
            if event["resume_ready_s"] is None and (
                sequence.status is SequenceStatus.RUNNING and sequence.num_cached_tokens >= event["boundary_tokens"]
            ):
                event["resume_ready_s"] = now - event["fired_at"]
                event["resume_ready_steps"] = event["_steps"]
            if event["next_token_s"] is None and sequence.num_completion_tokens > event["tokens_at_fire"]:
                event["next_token_s"] = now - event["fired_at"]

    def try_fire(step_index: int) -> None:
        for spec in list(pending_events):
            sequence = sequences[spec["target"]]
            if spec["kind"] == "prefill_mid":
                ready = 0 < sequence.num_cached_tokens < sequence.num_prompt_tokens
            else:
                ready = (
                    sequence.status is SequenceStatus.RUNNING
                    and not sequence.is_prefill
                    and sequence.num_completion_tokens >= spec["after_output_tokens"]
                )
            if not ready or sequence.is_finished:
                continue
            pending_events.remove(spec)
            fired_events.append(_fire(spec, sequence, step_index))

    def _fire(spec: dict, sequence, step_index: int) -> dict:
        boundary = sequence.num_cached_tokens
        tokens_at_fire = sequence.num_completion_tokens
        if sequence in scheduler.running:
            scheduler.running.remove(sequence)
        elif sequence in scheduler.waiting:
            scheduler.waiting.remove(sequence)
        else:
            raise RuntimeError(f"trace 事件 {spec['kind']} 的目标不在可抢占队列中")
        fired_at = perf_counter()
        scheduler.preempt(sequence)
        event = {
            "kind": spec["kind"],
            "target": spec["target"],
            "seq_id": sequence.seq_id,
            "step": step_index,
            "boundary_tokens": boundary,
            "tokens_at_fire": tokens_at_fire,
            "recovery": scheduler.preemption_recovery,
            "checkpoint_bytes": None,
            "blocking_wait_s": None,
            "resume_ready_s": None,
            "resume_ready_steps": None,
            "next_token_s": None,
            "fired_at": fired_at,
            "_steps": 0,
        }
        manager = getattr(llm.model_runner, "hybrid_swap_manager", None)
        if manager is not None and sequence.status is SequenceStatus.SWAPPING_OUT:
            event["checkpoint_bytes"] = manager.checkpoint_bytes(sequence.seq_id, sequence.swap_generation)
            event["host_pool"] = {
                **manager.host_pool_stats(),
                "leased_bytes": manager.leased_host_bytes,
                "leased_pages": manager.leased_page_count,
            }
        if arm == "C":
            # 同步对照：checkpoint 与 restore 全程在关键路径上，不与任何模型计算重叠。
            blocked_from = perf_counter()
            while sequence.status in (SequenceStatus.SWAPPING_OUT, SequenceStatus.SWAPPED, SequenceStatus.RESTORING):
                torch.cuda.synchronize()
                scheduler.poll_hybrid_transfers()
                scheduler._start_one_hybrid_restore()
            event["blocking_wait_s"] = perf_counter() - blocked_from
        return event

    started_at = perf_counter()
    steps = 0
    empty_steps = 0
    try_fire(0)
    while not llm.is_finished():
        step_outputs, _, _ = llm.step()
        steps += 1
        if not step_outputs:
            empty_steps += 1
        now = perf_counter()
        for seq_id, delta, _finish in step_outputs:
            outputs[seq_id].extend(delta)
        for event in fired_events:
            if event["resume_ready_s"] is None:
                event["_steps"] += 1
        observe(now)
        try_fire(steps)
    wall_s = perf_counter() - started_at

    requests = []
    for index, sequence in enumerate(sequences):
        token_ids = outputs[sequence.seq_id]
        ttft = first_token_at.get(sequence.seq_id, started_at) - started_at
        e2e = finished_at.get(sequence.seq_id, started_at) - started_at
        tpot = (e2e - ttft) / max(1, len(token_ids) - 1)
        requests.append(
            {
                "index": index,
                "seq_id": sequence.seq_id,
                "prompt_tokens": sequence.num_prompt_tokens,
                "output_token_ids": token_ids,
                "output_sha256": output_fingerprint(token_ids),
                "ttft_s": ttft,
                "e2e_s": e2e,
                "tpot_s": tpot,
            }
        )
    for event in fired_events:
        event.pop("fired_at")
        event.pop("_steps")
    stats_after = _snapshot_stats(scheduler.stats)
    return {
        "arm": arm,
        "arm_label": ARM_LABELS[arm],
        "status": "ok",
        "steps": steps,
        "empty_transfer_poll_steps": empty_steps,
        "wall_s": wall_s,
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
        "requests": requests,
        "events": fired_events,
        "stats": {
            key: (value if key == "swapped_requests_peak" else value - stats_before[key])
            for key, value in stats_after.items()
        },
    }


def op_hybrid_swap_cell(req) -> dict:
    """子进程入口：一次建模跑完同一 recovery 配置下的各档。"""
    import torch

    from myvllm import LLM, SamplingParams
    from tests.benchmarks.serving_common import warmup_shapes

    cfg = req.config
    context = cfg["context"]
    decode_tokens = cfg.get("decode_tokens", DECODE_TOKENS)
    kv_dtype = req.kvcache_dtype
    profile = KV_PROFILES[kv_dtype]
    prompts = make_prompts(context)
    base = {
        "weights": cfg["weights"],
        "kvcache_dtype": kv_dtype,
        "context": context,
        "decode_tokens": decode_tokens,
        "preemption_recovery": cfg["preemption_recovery"],
        "hybrid_swap_host_bytes": cfg.get("hybrid_swap_host_bytes"),
        "prompt_fingerprint": prompt_fingerprint(prompts),
    }
    oom_errors = (torch.cuda.OutOfMemoryError, RuntimeError, AssertionError, MemoryError)
    try:
        llm = LLM(
            req.model_path,
            enforce_eager=True,
            tensor_parallel_size=1,
            enable_prefix_cache=False,
            attention_backend=profile["attention_backend"],
            kvcache_dtype=kv_dtype,
            kvcache_block_size=profile["kvcache_block_size"],
            gpu_memory_utilization=cfg.get("gpu_memory_utilization", 0.85),
            max_model_len=context + decode_tokens + 64,
            max_num_batched_tokens=max(256, context // 2),
            max_num_seqs=2,
            preemption_recovery=cfg["preemption_recovery"],
            hybrid_swap_max_checkpoints=cfg.get("hybrid_swap_max_checkpoints", 2),
            hybrid_swap_overflow="reject",
            hybrid_swap_host_bytes=cfg.get("hybrid_swap_host_bytes"),
            w8a8_producer_fusion="W8A8" not in req.model_path,
        )
    except oom_errors as error:
        return {**base, "cells": [{**base, "arm": arm, "status": f"engine_error:{error!r}"[:300]} for arm in cfg["arms"]]}

    try:
        capacity = {
            "kv_blocks": llm.config.num_kvcache_blocks,
            "kvcache_block_size": llm.config.kvcache_block_size,
            "max_num_batched_tokens": llm.config.max_num_batched_tokens,
        }
        # 先按 prompt 长度与 batch 预热常规 M，再把**每一档的整条 trace**空跑一遍。
        # 只预热 prompt 长度是不够的：chunked prefill 的分块 M、恢复后未缓存后缀的 M
        # 都不等于 prompt 长度，W8A8 的 int8 GEMM 每遇到一个新 M 就跑约两秒自动调优，
        # 它会整段落进某一档的某一次抢占恢复里（实测可把该档抬高一个数量级）。
        warmup_shapes(
            llm,
            lambda n: SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=n),
            context,
            2,
        )
        cells = []
        warmup_passes = cfg.get("warmup_passes", 1)
        for arm in cfg["arms"]:
            try:
                for _ in range(warmup_passes):
                    _run_arm(llm, arm, prompts, decode_tokens)
                cells.append(
                    {**base, **capacity, "warmup_passes": warmup_passes, **_run_arm(llm, arm, prompts, decode_tokens)}
                )
            except oom_errors as error:
                cells.append({**base, **capacity, "arm": arm, "status": f"arm_error:{error!r}"[:300]})
                torch.cuda.empty_cache()
        return {**base, "cells": cells}
    finally:
        llm.exit()


def render_report(cells: list[dict], contexts: list[int], equality: list[dict]) -> str:
    """把已落盘的原始 cells 渲染成 Markdown；结果文件才是事实源，表由它生成。"""
    return "\n".join(
        [
            format_wall_table(cells, contexts),
            format_resume_table(cells, contexts, "decode_mid"),
            format_resume_table(cells, contexts, "prefill_mid"),
            format_transfer_table(cells, contexts),
            format_bytes_table(cells),
            format_equality_table(equality),
        ]
    )


# --- 父进程编排 -------------------------------------------------------------------


def main() -> int:
    from tests.benchmarks.protocol import artifact_lineage, write_result_document
    from tests.benchmarks.subprocess_quant import WorkerRequest, run_worker

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-root", default="~/huggingface", help="本地 checkpoint 根目录")
    parser.add_argument("--contexts", default=None, help="逗号分隔 prompt 长度")
    parser.add_argument("--kv", default="fp16", help="逗号分隔 KV 精度")
    parser.add_argument("--weights", default="bf16", help=f"逗号分隔权重档：{','.join(WEIGHT_DIRS)}")
    parser.add_argument("--arms", default="A,B,C,D")
    parser.add_argument("--decode-tokens", type=int, default=DECODE_TOKENS)
    parser.add_argument("--warmup-passes", type=int, default=1, help="每档测量前空跑整条 trace 的次数")
    parser.add_argument(
        "--hybrid-swap-host-bytes",
        type=int,
        default=None,
        help="C/D 档必填：KV 与 GDN 共用的 pinned host 总字节预算",
    )
    parser.add_argument("--json", default=None, help="结果落盘路径")
    parser.add_argument("--render-json", default=None, help="只渲染已落盘的结果，不跑引擎")
    args = parser.parse_args()

    contexts = [int(x) for x in args.contexts.split(",")] if args.contexts else list(DEFAULT_CONTEXTS)
    kv_dtypes = args.kv.split(",")
    weights = args.weights.split(",")
    arms = args.arms.split(",")
    for kv_dtype in kv_dtypes:
        if kv_dtype not in KV_PROFILES:
            raise SystemExit(f"未知 KV 精度：{kv_dtype}")
    for weight in weights:
        if weight not in WEIGHT_DIRS:
            raise SystemExit(f"未知权重档：{weight}")
    for arm in arms:
        if arm not in ARM_LABELS:
            raise SystemExit(f"未知档位：{arm}")
    if args.render_json:
        with open(args.render_json, encoding="utf-8") as handle:
            payload = json.load(handle)
        rendered_contexts = sorted({cell["context"] for cell in payload["cells"]})
        print(render_report(payload["cells"], rendered_contexts, payload["equality"]))
        return 0

    if any(ARM_RECOVERY[arm] == "hybrid_swap" for arm in arms):
        if args.hybrid_swap_host_bytes is None or args.hybrid_swap_host_bytes < 1:
            parser.error("C/D 档必须显式设置正数 --hybrid-swap-host-bytes")

    models_root = Path(os.path.expanduser(args.models_root))
    groups = expand_groups(contexts, kv_dtypes, weights, arms)
    cells: list[dict] = []
    with tempfile.TemporaryDirectory() as workroot:
        for index, group in enumerate(groups):
            model_path = str(models_root / WEIGHT_DIRS[group["weights"]])
            request = WorkerRequest(
                operation="hybrid_swap_cell",
                model_path=model_path,
                quantization=None,
                kvcache_dtype=group["kvcache_dtype"],
                config={
                    **group,
                    "decode_tokens": args.decode_tokens,
                    "warmup_passes": args.warmup_passes,
                    "hybrid_swap_host_bytes": args.hybrid_swap_host_bytes,
                },
            )
            print(
                f"[{index + 1}/{len(groups)}] {group['weights']} / {group['kvcache_dtype']} / "
                f"context={group['context']} / arms={','.join(group['arms'])}",
                flush=True,
            )
            result = run_worker(request, os.path.join(workroot, f"cell{index}"))
            cells.extend(result["cells"])

    equality = equality_matrix(cells)
    payload = {
        "schema": "qwen35_hybrid_swap_trace_v1",
        "trace_events": trace_events(args.decode_tokens),
        "arms": {arm: ARM_LABELS[arm] for arm in arms},
        "cells": cells,
        "equality": equality,
    }
    print(render_report(cells, contexts, equality))
    if args.json:
        # 一次运行可能同时跑三份权重，manifest 的 artifact_path 只能记一份身份；按
        # protocol.artifact_lineage 的约定，把每一档的量化血缘写进 config 参与指纹，
        # 结果表因此说得清 INT8（int-quantized）与 FP8（float-quantized）是两份产物。
        config = {
            "contexts": contexts,
            "kv": kv_dtypes,
            "weights": weights,
            "weight_lineage": {
                weight: artifact_lineage(models_root / WEIGHT_DIRS[weight]) for weight in weights
            },
            "arms": arms,
            "decode_tokens": args.decode_tokens,
            "warmup_passes": args.warmup_passes,
            "hybrid_swap_host_bytes": args.hybrid_swap_host_bytes,
            "seed": PROMPT_SEED,
            "trace_events": trace_events(args.decode_tokens),
            "models_root": str(models_root),
        }
        result_path, manifest_path = write_result_document(
            args.json,
            payload,
            config=config,
            dataset_fingerprint=prompt_fingerprint(make_prompts(max(contexts))),
            warmup=args.warmup_passes,
            repeats=1,
        )
        print(f"\n结果：{result_path}\nmanifest：{manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
