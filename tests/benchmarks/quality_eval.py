"""量化质量门禁通过真实 `LLM.generate()` 评估 GSM8K 与 C-Eval，覆盖量化 KV 的 decode 读路径。结果保留原始生成与解析结果，并以公开数据和 protocol alignment 为可复现边界，不要求复现未公开评测的逐位数值。"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import statistics
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DATA_DIR = Path(__file__).resolve().parent


# --- 纯函数：数据加载 -----------------------------------------------------------


def load_jsonl(path: Path | str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_json(path: Path | str) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# --- 纯函数：GSM8K --------------------------------------------------------------


_GSM8K_SYSTEM_INSTRUCTION = (
    "Solve the following math problem step by step. "
    "End your response with a new line in the exact form '#### <final numeric answer>'."
)
GSM8K_DATASET_ID = "openai/gsm8k"
GSM8K_DATASET_CONFIG = "main"
GSM8K_DATASET_SPLIT = "test"
GSM8K_DATASET_REVISION = "740312add88f781978c0658806c59bc2815b9866"
GSM8K_SOURCE_REVISION = "openai/grade-school-math@3101c7d5072418e28b9008a6636bde82a006892c"
GSM8K_SOURCE_SHA256 = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
GSM8K_EXPECTED_TEST_SIZE = 1319


def build_gsm8k_messages(
    fewshot: Sequence[Mapping[str, Any]], question: str
) -> list[dict[str, str]]:
    """few-shot-as-multiturn：每个示例是一轮 user/assistant，对齐 lm-eval
    `--apply_chat_template --fewshot_as_multiturn` 的构造方式，而不是把示例塞进
    单条 user 消息——后者会被 Instruct 模型当成引用文本而不是要模仿的对话轮次。
    """
    messages = [{"role": "system", "content": _GSM8K_SYSTEM_INSTRUCTION}]
    for ex in fewshot:
        messages.append({"role": "user", "content": ex["question"]})
        messages.append({"role": "assistant", "content": ex["full_answer"]})
    messages.append({"role": "user", "content": question})
    return messages


def truncate_at_next_question(text: str) -> str:
    """裁掉模型把下一题也接着编出来的部分。

    引擎的 `SamplingParams` 没有 stop-string，只能生成后在客户端裁剪——
    与 lm-eval `generation_kwargs.until=["Question:"]` 效果一致，只是挪到了调用方。
    """
    for marker in ("\nQuestion:", "\nQ:"):
        idx = text.find(marker)
        if idx != -1:
            text = text[:idx]
    return text


def extract_gsm8k_answer(generated_text: str) -> str | None:
    """flexible-extract：取生成文本里最后一个数字，对齐 lm-eval 的
    `group_select: -1` + `(-?[$0-9.,]{2,})|(-?[0-9]+)`。"""
    text = truncate_at_next_question(generated_text)
    matches = re.findall(r"-?[$0-9.,]{2,}|-?[0-9]+", text)
    if not matches:
        return None
    return matches[-1].strip().rstrip(".").replace(",", "").replace("$", "")


def gsm8k_exact_match(predicted: str | None, gold: str) -> bool:
    if predicted is None:
        return False
    try:
        return float(predicted) == float(gold)
    except ValueError:
        return predicted == gold


# --- 纯函数：C-Eval --------------------------------------------------------------

_CEVAL_CHOICES = ("A", "B", "C", "D")
_CEVAL_JSON_INSTRUCTION = (
    'Please show your choice in the `answer` field with only the choice letter, '
    'e.g., {"answer": "C"}.'
)
CEVAL_DATASET_ID = "ceval/ceval-exam"
CEVAL_DATASET_REVISION = "617524a00b307ff6f9933702f724131fe12ca7ce"
CEVAL_EXPECTED_SUBJECTS = frozenset(
    {
        "accountant",
        "advanced_mathematics",
        "art_studies",
        "basic_medicine",
        "business_administration",
        "chinese_language_and_literature",
        "civil_servant",
        "clinical_medicine",
        "college_chemistry",
        "college_economics",
        "college_physics",
        "college_programming",
        "computer_architecture",
        "computer_network",
        "discrete_mathematics",
        "education_science",
        "electrical_engineer",
        "environmental_impact_assessment_engineer",
        "fire_engineer",
        "high_school_biology",
        "high_school_chemistry",
        "high_school_chinese",
        "high_school_geography",
        "high_school_history",
        "high_school_mathematics",
        "high_school_physics",
        "high_school_politics",
        "ideological_and_moral_cultivation",
        "law",
        "legal_professional",
        "logic",
        "mao_zedong_thought",
        "marxism",
        "metrology_engineer",
        "middle_school_biology",
        "middle_school_chemistry",
        "middle_school_geography",
        "middle_school_history",
        "middle_school_mathematics",
        "middle_school_physics",
        "middle_school_politics",
        "modern_chinese_history",
        "operating_system",
        "physician",
        "plant_protection",
        "probability_and_statistics",
        "professional_tour_guide",
        "sports_science",
        "tax_accountant",
        "teacher_qualification",
        "urban_and_rural_planner",
        "veterinary_medicine",
    }
)


def build_ceval_messages(sample: Mapping[str, Any]) -> list[dict[str, str]]:
    """构造 Qwen3 non-thinking multiple-choice 的零样本单轮消息。"""
    lines = [sample["question"], ""]
    for choice in _CEVAL_CHOICES:
        lines.append(f"{choice}. {sample[choice]}")
    lines.extend(("", _CEVAL_JSON_INSTRUCTION))
    return [{"role": "user", "content": "\n".join(lines)}]


def _process_before_ceval_extraction(
    generated_text: str, question: str, choice_dict: Mapping[str, str]
) -> str:
    """移植自官方 `process_before_extraction`：把模型复述的选项原文换成字母、
    把复述的题干换成"答案是"，让下面的字母抽取正则能命中更多真实输出。"""
    stem_parts = question.rstrip("。").split("。")[-1].split("_")
    gen = generated_text
    if len(stem_parts[0].strip()) > 4:
        gen = gen.replace(stem_parts[0], "答案是")
    if len(stem_parts[-1].strip()) > 4:
        gen = gen.replace(stem_parts[-1], "")
    for key, val in sorted(choice_dict.items(), key=lambda kv: len(kv[1]), reverse=True):
        gen = gen.replace(val.rstrip("。"), key)
    return gen


# 四级级联，逐级放宽，移植自官方 `extract_choice`：从"答案是 A"这类明确表述，
# 退到"A 正确"这类表述，再退到行首字母，最后退到任意孤立字母。
_CEVAL_ANSWER_PATTERNS = [
    re.compile(
        r"(?:(?:选|选择|选定)[：:]?\s*|(?:(?:答案|选项)"
        r"(?![^ABCD]{0,10}?(?:不|非)[^ABCD]{0,10}?(?:是|选|为|：|:|】))"
        r"[^ABCD]{0,10}?(?:是|选|为|：|:|】))[^ABCD]{0,10}?)"
        r"(A|B|C|D)(?:选项)?(?:\)|。|\.|，|,|．|、|A|B|C|D|$|：|:|\)|）)"
    ),
    re.compile(
        r"(A|B|C|D)(?:选?项)?(?![^ABCD]{0,4}?(?:不|非)[^ABCD]{0,4}?(?:正确|对[的，。：]|符合))"
        r"[^ABCD]{0,4}?(?:正确|对[的，。：]|符合)"
    ),
    re.compile(r"^[\(（]?(A|B|C|D)(?:。|\)|）|\.|，|,|．|：|:|$)"),
    re.compile(r"(?<![a-zA-Z])(A|B|C|D)(?![a-zA-Z=])"),
]


def extract_ceval_choice(generated_text: str, sample: Mapping[str, Any]) -> str | None:
    """优先解析 Qwen3 推荐的 answer 字段，再按旧 Qwen Chat C-Eval 规则兜底。"""
    structured = re.findall(
        r"[\"']?answer[\"']?\s*[:：]\s*[\"']?([ABCD])[\"']?",
        generated_text,
        flags=re.IGNORECASE,
    )
    if structured:
        return structured[-1].upper()

    choice_dict = {c: sample[c] for c in _CEVAL_CHOICES}
    gen = _process_before_ceval_extraction(generated_text, sample["question"], choice_dict)
    for pattern in _CEVAL_ANSWER_PATTERNS:
        match = pattern.search(gen)
        if match:
            return match.group(1)
    choice_texts = [sample[c] for c in _CEVAL_CHOICES]
    best = difflib.get_close_matches(gen, choice_texts, n=1, cutoff=0.0)
    if not best:
        return None
    return _CEVAL_CHOICES[choice_texts.index(best[0])]


def ceval_accuracy_by_subject(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """按学科聚合 acc，同时给出 macro（学科间等权）与最差学科——不能只报总平均。"""
    by_subject: dict[str, list[bool]] = {}
    for r in records:
        by_subject.setdefault(r["subject"], []).append(r["correct"])
    per_subject = {subj: sum(hits) / len(hits) for subj, hits in by_subject.items()}
    overall_hits = [r["correct"] for r in records]
    return {
        "per_subject": per_subject,
        "overall_acc": sum(overall_hits) / len(overall_hits) if overall_hits else None,
        "macro_acc": statistics.mean(per_subject.values()) if per_subject else None,
        "worst_subject": min(per_subject, key=per_subject.get) if per_subject else None,
        "worst_subject_acc": min(per_subject.values()) if per_subject else None,
        "num_samples": len(records),
    }


# --- 子进程 op ------------------------------------------------------------------


def _warm_ceval_sampling_runtime(llm, max_num_seqs: int) -> None:
    """在正式设 seed 前编译 C-Eval filtered-sampling shape。

    ``Sampler.forward`` 含随机 Gumbel 采样并由 ``torch.compile`` 包装；若第一次编译
    发生在正式请求内，cold/warm Inductor cache 可能消耗不同的 RNG 状态。预跑本机
    continuous-batching 会出现的 batch shape 后再设实验 seed，使编译缓存只影响耗时。
    """
    import torch

    vocab_size = int(llm.config.hf_config.vocab_size)
    batch_sizes = list(range(1, min(max_num_seqs, 8) + 1))
    if max_num_seqs > 8:
        batch_sizes.append(max_num_seqs)
    with torch.inference_mode():
        for batch_size in batch_sizes:
            logits = torch.zeros((batch_size, vocab_size), dtype=torch.float32, device="cuda")
            temperatures = torch.full((batch_size,), 0.7, dtype=torch.float32, device="cuda")
            top_ps = torch.full((batch_size,), 0.8, dtype=torch.float32, device="cuda")
            top_ks = torch.full((batch_size,), 20, dtype=torch.int64, device="cuda")
            min_ps = torch.zeros(batch_size, dtype=torch.float32, device="cuda")
            llm.model_runner.sampler(logits, temperatures, top_ps, top_ks, min_ps)
    torch.cuda.synchronize()


def max_sequence_tokens(result: Mapping[str, Any]) -> int | None:
    """实测最长序列长度（prompt + 生成）。

    驱逐没触发时，它是唯一能把「预算大于整条序列」和「驱逐路径没接上」分开的证据；
    质量任务逐题长度不同，这个数只能跑完后从记录里取，不能像固定 workload 那样预估。
    """
    lengths = [
        record["num_prompt_tokens"] + record["num_generated_tokens"]
        for task in result.values()
        if isinstance(task, Mapping)
        for record in task.get("records", ())
    ]
    return max(lengths) if lengths else None


def op_quality_eval(req) -> dict:
    """子进程：建一份 LLM，跑 GSM8K + C-Eval，返回结果。"""
    from myvllm import LLM, SamplingParams

    cfg = req.config
    tasks = cfg["tasks"]
    limit = cfg.get("limit")

    engine_kwargs = dict(cfg.get("engine_kwargs", {}))
    llm = LLM(
        req.model_path,
        quantization=req.quantization,
        kvcache_dtype=req.kvcache_dtype,
        enforce_eager=bool(cfg["enforce_eager"]),
        tensor_parallel_size=1,
        gpu_memory_utilization=float(cfg.get("gpu_memory_utilization", 0.9)),
        max_model_len=int(cfg["max_model_len"]),
        max_num_batched_tokens=int(cfg["max_num_batched_tokens"]),
        # 官方推荐用 vLLM/EvalScope 并发提交；本机 12GB 上固定为显式的小并发，
        # 既让 scheduler 做 continuous batching，又避免 FP16 GSM8K 长上下文挤爆 KV。
        max_num_seqs=int(cfg["max_num_seqs"]),
        **engine_kwargs,
    )
    tok = llm.tokenizer
    seed = int(cfg["seed"])
    show_progress = bool(cfg.get("show_progress", True))
    if "ceval" in tasks:
        _warm_ceval_sampling_runtime(llm, int(cfg["max_num_seqs"]))

    result: dict[str, Any] = {}

    if "gsm8k" in tasks:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        fewshot = load_json(cfg["gsm8k_fewshot_path"])
        samples = load_jsonl(cfg["gsm8k_samples_path"])
        if cfg.get("require_full_gsm8k"):
            ids = [sample.get("id") for sample in samples]
            if len(samples) != GSM8K_EXPECTED_TEST_SIZE or len(set(ids)) != len(ids):
                raise ValueError(
                    "默认 GSM8K 必须是官方 main/test 全量："
                    f"期望 {GSM8K_EXPECTED_TEST_SIZE} 题且 ID 唯一，实际 {len(samples)} 题"
                )
        if limit:
            samples = samples[:limit]
        prompts = []
        params = []
        prompt_tokens_by_sample = []
        for sample in samples:
            messages = build_gsm8k_messages(fewshot, sample["question"])
            # enable_thinking=False：C-Eval 的怪癖不适用于 generate_until 任务——
            # 这里必须走 chat template，且必须显式关闭 thinking，否则思考痕迹会在
            # `max_tokens` 预算内把真正的答案挤出去（模块 docstring 有出处）。
            prompt = tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            prompts.append(prompt)
            prompt_tokens_by_sample.append(len(tok.encode(prompt)))
            params.append(SamplingParams(temperature=0.0, max_tokens=768))
        # 一次提交整个离线 workload；引擎按 max_num_seqs/KV 容量持续调度，避免逐题
        # generate 把 continuous batching 退化成 batch=1。返回顺序与输入顺序一致。
        outputs = llm.generate(prompts, params, use_tqdm=show_progress) if prompts else []
        records = []
        for sample, output, num_prompt_tokens in zip(
            samples, outputs, prompt_tokens_by_sample, strict=True
        ):
            # `generate()` 实际返回 `[{"text": ..., "token_ids": ...}]`，与其
            # `-> list[str]` 标注不符（myvllm 既有行为，非本脚本引入）。
            predicted = extract_gsm8k_answer(output["text"])
            correct = gsm8k_exact_match(predicted, sample["answer"])
            records.append(
                {
                    "id": sample.get("id"),
                    "question": sample["question"],
                    "gold": sample["answer"],
                    "predicted": predicted,
                    "correct": correct,
                    "generated_text": output["text"],
                    "num_prompt_tokens": num_prompt_tokens,
                    "num_generated_tokens": len(output["token_ids"]),
                    "max_tokens": 768,
                    "hit_max_tokens": len(output["token_ids"]) >= 768,
                }
            )
        em = sum(r["correct"] for r in records) / len(records) if records else None
        result["gsm8k"] = {
            "exact_match": em,
            "num_samples": len(records),
            "dataset_id": GSM8K_DATASET_ID,
            "dataset_config": GSM8K_DATASET_CONFIG,
            "dataset_split": GSM8K_DATASET_SPLIT,
            "dataset_revision": GSM8K_DATASET_REVISION,
            "source_revision": GSM8K_SOURCE_REVISION,
            "source_sha256": GSM8K_SOURCE_SHA256,
            "protocol": "lm_eval_gsm8k_cot_chat_template",
            "records": records,
        }

    if "ceval" in tasks:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        samples = load_jsonl(cfg["ceval_samples_path"])
        if cfg.get("require_full_ceval"):
            subjects = {sample["subject"] for sample in samples}
            if subjects != CEVAL_EXPECTED_SUBJECTS or len(samples) != 1346:
                raise ValueError(
                    "默认 C-Eval 必须是公开 val 全量："
                    f"期望 52 学科/1346 题，实际 {len(subjects)} 学科/{len(samples)} 题"
                )
        if limit:
            samples = samples[:limit]
        prompts = []
        params = []
        max_tokens_by_sample = []
        prompt_tokens_by_sample = []
        for sample in samples:
            messages = build_ceval_messages(sample)
            prompt = tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            prompt_tokens = len(tok.encode(prompt))
            max_tokens = min(32768, int(cfg["max_model_len"]) - prompt_tokens)
            if max_tokens < 1:
                raise ValueError(f"C-Eval prompt 长度 {prompt_tokens} 超过 max_model_len")
            prompts.append(prompt)
            params.append(
                SamplingParams(
                    temperature=0.7,
                    top_p=0.8,
                    top_k=20,
                    min_p=0.0,
                    presence_penalty=1.5,
                    max_tokens=max_tokens,
                )
            )
            max_tokens_by_sample.append(max_tokens)
            prompt_tokens_by_sample.append(prompt_tokens)
        outputs = llm.generate(prompts, params, use_tqdm=show_progress) if prompts else []
        records = []
        for index, (sample, output, max_tokens, num_prompt_tokens) in enumerate(
            zip(samples, outputs, max_tokens_by_sample, prompt_tokens_by_sample, strict=True)
        ):
            predicted = extract_ceval_choice(output["text"], sample)
            correct = predicted == sample["answer"]
            records.append(
                {
                    "id": sample.get("id", f"{sample['subject']}:{index:04d}"),
                    "subject": sample["subject"],
                    "gold": sample["answer"],
                    "predicted": predicted,
                    "correct": correct,
                    "generated_text": output["text"],
                    "num_prompt_tokens": num_prompt_tokens,
                    "num_generated_tokens": len(output["token_ids"]),
                    "max_tokens": max_tokens,
                    "hit_max_tokens": len(output["token_ids"]) >= max_tokens,
                }
            )
        result["ceval"] = {
            **ceval_accuracy_by_subject(records),
            "dataset_id": CEVAL_DATASET_ID,
            "dataset_revision": CEVAL_DATASET_REVISION,
            "protocol": "qwen3_non_thinking_report",
            "execution": {
                "submission": "offline_continuous_batching",
                "max_num_seqs": int(cfg["max_num_seqs"]),
                "max_num_batched_tokens": int(cfg["max_num_batched_tokens"]),
                "enforce_eager": bool(cfg["enforce_eager"]),
                "sampler_precompiled_before_seed": True,
            },
            "sampling": {
                "temperature": 0.7,
                "top_p": 0.8,
                "top_k": 20,
                "min_p": 0.0,
                "presence_penalty": 1.5,
                "requested_max_tokens": 32768,
            },
            "records": records,
        }

    # 能否触发只认实测计数：没有形成 CRITICAL pressure 的质量结果不能冒充
    # active eviction 的有损质量结论。
    min_retained_tokens = llm.config.kv_eviction_min_retained_tokens
    if min_retained_tokens is None:
        result["eviction"] = {"status": "off", "min_retained_tokens": None}
    else:
        stats = llm.eviction.stats
        result["eviction"] = {
            "status": "triggered" if stats.evicted_blocks > 0 else "no-op:no_evictions_observed",
            "min_retained_tokens": min_retained_tokens,
            "strategy": llm.config.kv_eviction_strategy,
            "recent_window": llm.config.kv_eviction_recent_window,
            "block_size": llm.config.kvcache_block_size,
            "evicted_blocks": stats.evicted_blocks,
            "freed_blocks": stats.freed_blocks,
            "critical_entries": stats.critical_entries,
            "lossy_reclaim_attempts": stats.lossy_reclaim_attempts,
            "lossy_reclaim_successes": stats.lossy_reclaim_successes,
            "preemptions": stats.preemptions,
            "recomputed_prefill_tokens": stats.recomputed_prefill_tokens,
            "max_sequence_tokens_observed": max_sequence_tokens(result),
        }

    return {"cell": result}


# --- 父进程 CLI ------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--quantization",
        default="none",
        choices=("none", "int8", "w8a8", "w8a8_fp8", "w4a16"),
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
    )
    parser.add_argument("--tasks", default="gsm8k,ceval")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--gsm8k-samples", default=str(_DATA_DIR / "gsm8k_test.jsonl"))
    parser.add_argument("--gsm8k-fewshot", default=str(_DATA_DIR / "gsm8k_fewshot.json"))
    parser.add_argument("--ceval-samples", default=str(_DATA_DIR / "ceval_val.jsonl"))
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--max-model-len", type=int, default=40960)
    parser.add_argument("--max-num-batched-tokens", type=int, default=4096)
    parser.add_argument(
        "--max-num-seqs",
        type=int,
        default=8,
        help="引擎 continuous-batching 并发上限；默认按本机 12GB FP16+GSM8K KV 容量取 8",
    )
    parser.add_argument(
        "--enforce-eager",
        choices=("0", "1"),
        default="0",
        help="0=CUDA Graph decode（本机 12GB、并发 8 的 FP16/W8A8 默认）；1=eager 排障档",
    )
    parser.add_argument(
        "--kv-eviction-min-retained-tokens",
        type=int,
        default=None,
        help="active eviction 不可突破的 context retention floor；缺省关闭",
    )
    parser.add_argument("--kv-eviction-strategy", default="score", choices=("score",))
    parser.add_argument("--kv-eviction-recent-window", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", default=None)
    return parser


def format_report(cell: Mapping[str, Any]) -> str:
    lines = ["\n## Quality gate"]
    if "gsm8k" in cell:
        g = cell["gsm8k"]
        em = g.get("exact_match")
        lines.append(
            f"GSM8K flexible-extract exact_match: {em * 100:.1f}%（n={g.get('num_samples')}）"
            if em is not None
            else "GSM8K: 无样本"
        )
    if "ceval" in cell:
        c = cell["ceval"]
        lines.append(
            f"C-Eval macro acc（官方聚合口径）: {c['macro_acc'] * 100:.1f}%，"
            f"overall acc: {c['overall_acc'] * 100:.1f}%，"
            f"最差学科: {c['worst_subject']}（{c['worst_subject_acc'] * 100:.1f}%），"
            f"n={c['num_samples']}"
        )
        for subj, acc in sorted(c["per_subject"].items()):
            lines.append(f"  - {subj}: {acc * 100:.1f}%")
    ev = cell.get("eviction")
    if ev and ev.get("status") != "off":
        lines.append(
            f"驱逐 {ev['status']}：retention floor {ev['min_retained_tokens']} token／{ev['strategy']}／"
            f"窗口 {ev['recent_window']}，实测最长序列 {ev['max_sequence_tokens_observed']} token，"
            f"逐出 {ev['evicted_blocks']} 块（回收 {ev['freed_blocks']}）"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    from tests.benchmarks.protocol import fingerprint_dataset, write_result_document
    from tests.benchmarks.subprocess_quant import WorkerRequest, run_worker

    args = _parser().parse_args(argv)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    if not tasks:
        raise SystemExit("--tasks 不能为空")
    if args.max_num_seqs < 1:
        raise SystemExit("--max-num-seqs 必须 >= 1")

    quantization = None if args.quantization == "none" else args.quantization
    engine_kwargs: dict[str, Any] = {}
    if args.attention_backend != "triton":
        engine_kwargs["attention_backend"] = args.attention_backend
    if args.kv_eviction_min_retained_tokens is not None:
        engine_kwargs["kv_eviction_min_retained_tokens"] = args.kv_eviction_min_retained_tokens
        engine_kwargs["kv_eviction_strategy"] = args.kv_eviction_strategy
        engine_kwargs["kv_eviction_recent_window"] = args.kv_eviction_recent_window

    cfg = {
        "tasks": tasks,
        "limit": args.limit,
        "gsm8k_samples_path": args.gsm8k_samples,
        "gsm8k_fewshot_path": args.gsm8k_fewshot,
        "ceval_samples_path": args.ceval_samples,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_model_len": args.max_model_len,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "max_num_seqs": args.max_num_seqs,
        "enforce_eager": args.enforce_eager == "1",
        "show_progress": True,
        "engine_kwargs": engine_kwargs,
        "seed": args.seed,
        "require_full_gsm8k": (
            "gsm8k" in tasks
            and args.limit is None
            and Path(args.gsm8k_samples).resolve() == (_DATA_DIR / "gsm8k_test.jsonl").resolve()
        ),
        "require_full_ceval": (
            "ceval" in tasks
            and args.limit is None
            and Path(args.ceval_samples).resolve() == (_DATA_DIR / "ceval_val.jsonl").resolve()
        ),
    }
    req = WorkerRequest(
        "quality_eval",
        args.model,
        quantization,
        cfg,
        kvcache_dtype=args.kvcache_dtype,
    )
    import tempfile

    with tempfile.TemporaryDirectory() as droot:
        cell = run_worker(req, droot, stream_output=True)["cell"]

    print(format_report(cell))

    if args.json:
        fingerprint_records: list[dict[str, Any]] = []
        if "gsm8k" in tasks:
            fingerprint_records.extend(
                {"task": "gsm8k", "sample": sample}
                for sample in load_jsonl(args.gsm8k_samples)[: args.limit]
            )
            fingerprint_records.append(
                {"task": "gsm8k_fewshot", "samples": load_json(args.gsm8k_fewshot)}
            )
        if "ceval" in tasks:
            fingerprint_records.extend(
                {"task": "ceval", "sample": sample}
                for sample in load_jsonl(args.ceval_samples)[: args.limit]
            )
        dataset_fingerprint = fingerprint_dataset(fingerprint_records)
        config = {
            "benchmark": "quality_eval",
            "model": args.model,
            "quantization": quantization,
            "kvcache_dtype": args.kvcache_dtype,
            "attention_backend": args.attention_backend,
            "tasks": tasks,
            "limit": args.limit,
            "seed": args.seed,
            "max_model_len": args.max_model_len,
            "max_num_batched_tokens": args.max_num_batched_tokens,
            "max_num_seqs": args.max_num_seqs,
            "submission": "offline_continuous_batching",
            "enforce_eager": args.enforce_eager == "1",
            "sampler_precompiled_before_seed": "ceval" in tasks,
            "gsm8k_dataset_id": GSM8K_DATASET_ID if "gsm8k" in tasks else None,
            "gsm8k_dataset_config": GSM8K_DATASET_CONFIG if "gsm8k" in tasks else None,
            "gsm8k_dataset_split": GSM8K_DATASET_SPLIT if "gsm8k" in tasks else None,
            "gsm8k_dataset_revision": GSM8K_DATASET_REVISION if "gsm8k" in tasks else None,
            "gsm8k_source_revision": GSM8K_SOURCE_REVISION if "gsm8k" in tasks else None,
            "gsm8k_source_sha256": GSM8K_SOURCE_SHA256 if "gsm8k" in tasks else None,
            "ceval_sampling": (
                {
                    "temperature": 0.7,
                    "top_p": 0.8,
                    "top_k": 20,
                    "min_p": 0.0,
                    "presence_penalty": 1.5,
                    "requested_max_tokens": 32768,
                }
                if "ceval" in tasks
                else None
            ),
            "ceval_dataset_id": CEVAL_DATASET_ID if "ceval" in tasks else None,
            "ceval_dataset_revision": CEVAL_DATASET_REVISION if "ceval" in tasks else None,
            "kv_eviction_min_retained_tokens": args.kv_eviction_min_retained_tokens,
            "kv_eviction_strategy": args.kv_eviction_strategy,
            "kv_eviction_recent_window": args.kv_eviction_recent_window,
        }
        artifact_path = args.model if quantization in ("w8a8", "w8a8_fp8") else None
        result, manifest = write_result_document(
            args.json,
            cell,
            config=config,
            artifact_path=artifact_path,
            dataset_fingerprint=dataset_fingerprint,
        )
        print(f"# 结果 {result}")
        print(f"# manifest {manifest}")

    eviction = cell.get("eviction", {})
    if str(eviction.get("status", "off")).startswith("no-op"):
        raise SystemExit(
            f"retention floor {eviction['min_retained_tokens']} token 下没有 active reclaim："
            f"实测最长序列 {eviction['max_sequence_tokens_observed']} token。"
            "本次 workload 未形成可归因的 CRITICAL pressure，不能作为驱逐质量证据"
        )
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(_REPO_ROOT))
    raise SystemExit(main())
