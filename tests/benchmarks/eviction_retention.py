"""长上下文 needle-retrieval：在高并发 serving 形状下测 critical reclaim 的质量代价。"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_MODES = ("full", "score")
_FILLER_MARKER = "__NANO_VLLM_FILLER_MARKER__"
_FILLER_TEXT = " The archive contains routine background details with no retrieval code."


def parse_positive_int_list(text: str, *, name: str) -> list[int]:
    """解析逗号分隔的正整数，拒绝重复值以免覆盖结果格。"""
    try:
        values = [int(item) for item in text.split(",") if item]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{name} 必须是逗号分隔整数：{text!r}") from exc
    if not values or any(value <= 0 for value in values) or len(set(values)) != len(values):
        raise argparse.ArgumentTypeError(f"{name} 必须是无重复的正整数列表：{text!r}")
    return values


def needle_secret(index: int, *, seed: int = 0) -> str:
    """为每条请求按 seed 与下标派生稳定的六位 retrieval code。"""
    digest = hashlib.sha256(f"nano-vllm-eviction-retention:{seed}:{index}".encode()).digest()
    return f"{100_000 + int.from_bytes(digest[:4], 'big') % 900_000:06d}"


def _render_prompt_parts(tokenizer, secret: str) -> tuple[str, str]:
    content = (
        "Read the document and answer the final question.\n\n"
        "DOCUMENT START\n"
        f"The document retrieval code is {secret}. Remember this code exactly.\n"
        f"{_FILLER_MARKER}"
        "\nDOCUMENT END\n\n"
        "Question: What is the document retrieval code? Reply with only the six-digit code."
    )
    rendered = tokenizer.apply_chat_template(
        [{"role": "system", "content": "Answer the user's question exactly."}, {"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prefix, marker, suffix = rendered.partition(_FILLER_MARKER)
    if not marker or _FILLER_MARKER in suffix:
        raise ValueError("chat template 未保留唯一 filler marker，无法构造精确长度 prompt")
    return prefix, suffix


def build_needle_prompt(tokenizer, *, secret: str, prompt_tokens: int) -> list[int]:
    """构造精确 token 长度的 chat-formatted needle-retrieval prompt。

    needle 固定在文档开头，问题留在末尾；因此预填充收口后仍需从已保留的早期 KV
    取回答案。中间只填充无数字的中性文本，避免答案解析把 distractor 当作 code。
    """
    prefix, suffix = _render_prompt_parts(tokenizer, secret)
    prefix_ids = list(tokenizer.encode(prefix))
    suffix_ids = list(tokenizer.encode(suffix))
    filler_ids = list(tokenizer.encode(_FILLER_TEXT))
    if not filler_ids:
        raise ValueError("tokenizer 未能编码 filler 文本")
    room = prompt_tokens - len(prefix_ids) - len(suffix_ids)
    if room < 0:
        raise ValueError(f"prompt_tokens={prompt_tokens} 小于 chat 模板和问题所需的 {len(prefix_ids) + len(suffix_ids)}")
    return prefix_ids + (filler_ids * ((room + len(filler_ids) - 1) // len(filler_ids)))[:room] + suffix_ids


def build_needle_prompts(
    tokenizer, *, num_prompts: int, prompt_tokens: int, seed: int = 0
) -> tuple[list[list[int]], list[str]]:
    """生成固定长度、不同 code 的请求，返回 token IDs 与对应金标。"""
    if num_prompts <= 0:
        raise ValueError(f"num_prompts 必须为正，实际 {num_prompts}")
    secrets = [needle_secret(index, seed=seed) for index in range(num_prompts)]
    prompts = [build_needle_prompt(tokenizer, secret=secret, prompt_tokens=prompt_tokens) for secret in secrets]
    return prompts, secrets


def extract_needle_secret(text: str) -> str | None:
    """取生成内容中最后一个独立六位数，要求模型最终答案落在该格式内。"""
    matches = re.findall(r"(?<!\d)(\d{6})(?!\d)", text)
    return matches[-1] if matches else None


def retention_records(outputs: Sequence[dict[str, Any]], secrets: Sequence[str], *, prompt_tokens: int) -> list[dict[str, Any]]:
    """把原始生成与逐请求 exact-match 保留到结果中，供失败案例回查。"""
    records = []
    for index, (output, secret) in enumerate(zip(outputs, secrets, strict=True)):
        text = str(output["text"])
        predicted = extract_needle_secret(text)
        token_ids = output.get("token_ids", [])
        records.append(
            {
                "id": f"needle:{index:04d}",
                "gold": secret,
                "predicted": predicted,
                "correct": predicted == secret,
                "generated_text": text,
                "num_prompt_tokens": prompt_tokens,
                "num_generated_tokens": len(token_ids),
            }
        )
    return records


def engine_kwargs_for(mode: str, min_retained_tokens: int | None, recent_window: int) -> dict[str, Any]:
    """full 不启用有损回收；score 显式携带 retention floor。"""
    if mode == "full":
        return {}
    if mode not in _MODES:
        raise ValueError(f"未知 mode：{mode}")
    if min_retained_tokens is None:
        raise ValueError(f"{mode} 必须提供 min_retained_tokens")
    return {
        "kv_eviction_min_retained_tokens": min_retained_tokens,
        "kv_eviction_strategy": "score",
        "kv_eviction_recent_window": recent_window,
    }


def op_retention_cell(req) -> dict[str, Any]:
    """子进程：执行一个 (mode, retention floor) 长上下文 retrieval cell。"""
    import torch

    from myvllm import LLM, SamplingParams

    cfg = req.config
    mode = str(cfg["mode"])
    min_retained_tokens = cfg.get("min_retained_tokens")
    prompt_tokens = int(cfg["prompt_tokens"])
    output_tokens = int(cfg["output_tokens"])
    num_prompts = int(cfg["num_prompts"])
    recent_window = int(cfg["recent_window"])
    seed = int(cfg["seed"])
    engine_kwargs = {
        "attention_backend": str(cfg["attention_backend"]),
        **engine_kwargs_for(mode, min_retained_tokens, recent_window),
    }
    llm = LLM(
        req.model_path,
        quantization=req.quantization,
        kvcache_dtype=req.kvcache_dtype,
        enforce_eager=bool(cfg["enforce_eager"]),
        tensor_parallel_size=1,
        gpu_memory_utilization=float(cfg["gpu_memory_utilization"]),
        max_model_len=int(cfg["max_model_len"]),
        max_num_batched_tokens=int(cfg["max_num_batched_tokens"]),
        max_num_seqs=int(cfg["max_num_seqs"]),
        kvcache_block_size=int(cfg["kvcache_block_size"]),
        **engine_kwargs,
    )
    prompts, secrets = build_needle_prompts(
        llm.tokenizer, num_prompts=num_prompts, prompt_tokens=prompt_tokens, seed=seed
    )
    if any(len(prompt) != prompt_tokens for prompt in prompts):
        raise AssertionError("needle prompt 长度漂移")
    params = [SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=output_tokens) for _ in prompts]
    torch.cuda.synchronize()
    outputs = llm.generate(prompts, params, use_tqdm=bool(cfg.get("show_progress", True)))
    torch.cuda.synchronize()
    records = retention_records(outputs, secrets, prompt_tokens=prompt_tokens)
    stats = llm.eviction.stats if llm.eviction is not None else None
    return {
        "cell": {
            "mode": mode,
            "min_retained_tokens": min_retained_tokens,
            "recent_window": recent_window if mode != "full" else None,
            "prompt_tokens": prompt_tokens,
            "output_tokens": output_tokens,
            "num_prompts": num_prompts,
            "exact_match": sum(record["correct"] for record in records) / len(records),
            "num_correct": sum(record["correct"] for record in records),
            "eviction_status": "off" if stats is None else ("triggered" if stats.evicted_blocks else "no-op"),
            "evicted_blocks": stats.evicted_blocks if stats else 0,
            "freed_blocks": stats.freed_blocks if stats else 0,
            "preemptions": stats.preemptions if stats else 0,
            "recomputed_prefill_tokens": stats.recomputed_prefill_tokens if stats else 0,
            "preemptions_avoided": stats.preemptions_avoided if stats else 0,
            "records": records,
        }
    }


def format_report(rows: Sequence[dict[str, Any]]) -> str:
    """渲染 retention/quality 点；full 的保留率为完整 prompt。"""
    lines = [
        "\n## Long-context needle retention",
        "| 策略 | retention floor | floor/prompt | EM | n | 驱逐状态 | 逐出块 | 回收块 |",
        "|---|---:|---:|---:|--:|---|--:|--:|",
    ]
    for row in rows:
        min_retained_tokens = row.get("min_retained_tokens")
        prompt_tokens = row.get("prompt_tokens")
        ratio = 1.0 if min_retained_tokens is None else min_retained_tokens / prompt_tokens
        lines.append(
            f"| {row.get('mode')} | {'—' if min_retained_tokens is None else min_retained_tokens} | {ratio:.0%} "
            f"| {row.get('exact_match', 0):.1%} | {row.get('num_prompts')} | {row.get('eviction_status')} "
            f"| {row.get('evicted_blocks')} | {row.get('freed_blocks')} |"
        )
    lines.append(
        "\n每条请求均为 chat-formatted 8K 级文档：检索 code 位于文档开头、问题位于末尾；"
        "中间为无数字 distractor。该指标测的是长上下文**保留能力**，不替代真实语料上的通用质量评测。"
    )
    return "\n".join(lines)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--quantization", default="w8a8", choices=("none", "int8", "w8a8", "w8a8_fp8", "w4a16"))
    parser.add_argument("--kvcache-dtype", default="int8_per_token_head")
    parser.add_argument("--attention-backend", default="cuda", choices=("triton", "cuda"))
    parser.add_argument("--modes", default="full,score")
    parser.add_argument("--min-retained-tokens", default="2048", help="active eviction 的 context retention floor")
    parser.add_argument("--prompt-tokens", type=int, default=8192)
    parser.add_argument("--output-tokens", type=int, default=256)
    parser.add_argument("--num-prompts", type=int, default=32)
    parser.add_argument("--recent-window", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--max-num-batched-tokens", type=int, default=8192)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--kvcache-block-size", type=int, default=16)
    parser.add_argument("--enforce-eager", choices=("0", "1"), default="1")
    parser.add_argument("--json", default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    from tests.benchmarks.protocol import fingerprint_dataset, write_result_document
    from tests.benchmarks.subprocess_quant import WorkerRequest, run_worker

    args = _parser().parse_args(argv)
    modes = tuple(mode.strip() for mode in args.modes.split(",") if mode.strip())
    if not modes or any(mode not in _MODES for mode in modes) or len(set(modes)) != len(modes):
        raise SystemExit(f"--modes 必须是无重复的 {', '.join(_MODES)} 子集")
    floors = parse_positive_int_list(args.min_retained_tokens, name="min-retained-tokens")
    if args.prompt_tokens <= 0 or args.output_tokens <= 0 or args.num_prompts <= 0:
        raise SystemExit("--prompt-tokens、--output-tokens 与 --num-prompts 必须为正")
    if any(floor > args.prompt_tokens for floor in floors):
        raise SystemExit("--min-retained-tokens 不能超过 --prompt-tokens")
    max_model_len = args.max_model_len or (args.prompt_tokens + args.output_tokens + args.kvcache_block_size)
    if max_model_len < args.prompt_tokens + args.output_tokens:
        raise SystemExit("--max-model-len 装不下 prompt + output")

    cells = [("full", None)] if "full" in modes else []
    cells.extend((mode, floor) for mode in modes if mode != "full" for floor in floors)
    rows = []
    quantization = None if args.quantization == "none" else args.quantization
    with tempfile.TemporaryDirectory() as droot:
        for index, (mode, floor) in enumerate(cells):
            cfg = {
                "mode": mode,
                "min_retained_tokens": floor,
                "recent_window": args.recent_window,
                "attention_backend": args.attention_backend,
                "seed": args.seed,
                "prompt_tokens": args.prompt_tokens,
                "output_tokens": args.output_tokens,
                "num_prompts": args.num_prompts,
                "gpu_memory_utilization": args.gpu_memory_utilization,
                "max_num_seqs": args.max_num_seqs,
                "max_num_batched_tokens": args.max_num_batched_tokens,
                "max_model_len": max_model_len,
                "kvcache_block_size": args.kvcache_block_size,
                "enforce_eager": args.enforce_eager == "1",
                "show_progress": True,
            }
            request = WorkerRequest("retention_cell", args.model, quantization, cfg, kvcache_dtype=args.kvcache_dtype)
            row = run_worker(request, os.path.join(droot, f"{index}-{mode}-{floor}"), stream_output=True)["cell"]
            rows.append(row)
            print(
                f"# mode={mode} min_retained={floor}: EM={row['exact_match']:.1%} "
                f"evicted={row['evicted_blocks']} freed={row['freed_blocks']}",
                flush=True,
            )

    print(format_report(rows))
    if args.json:
        fingerprint = fingerprint_dataset(
            [
                {
                    "benchmark": "eviction_retention",
                    "prompt_tokens": args.prompt_tokens,
                    "output_tokens": args.output_tokens,
                    "num_prompts": args.num_prompts,
                    "seed": args.seed,
                    "needle_generator": "sha256(nano-vllm-eviction-retention:seed:index)",
                    "filler": _FILLER_TEXT,
                }
            ]
        )
        config = {
            "benchmark": "eviction_retention",
            "model": args.model,
            "quantization": quantization,
            "kvcache_dtype": args.kvcache_dtype,
            "attention_backend": args.attention_backend,
            "modes": modes,
            "min_retained_tokens": floors,
            "prompt_tokens": args.prompt_tokens,
            "output_tokens": args.output_tokens,
            "num_prompts": args.num_prompts,
            "recent_window": args.recent_window,
            "seed": args.seed,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "max_num_seqs": args.max_num_seqs,
            "max_num_batched_tokens": args.max_num_batched_tokens,
            "max_model_len": max_model_len,
            "kvcache_block_size": args.kvcache_block_size,
            "enforce_eager": args.enforce_eager == "1",
        }
        artifact_path = args.model if quantization in ("w8a8", "w8a8_fp8") else None
        result, manifest = write_result_document(
            args.json,
            rows,
            config=config,
            artifact_path=artifact_path,
            dataset_fingerprint=fingerprint,
            repeats=1,
        )
        print(f"# 结果 {result}")
        print(f"# manifest {manifest}")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(_REPO_ROOT))
    raise SystemExit(main())
