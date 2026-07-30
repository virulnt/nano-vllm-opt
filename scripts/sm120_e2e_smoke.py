"""PRO 6000（sm_120）上 Qwen3.5-27B 的端到端冒烟：补算子对拍覆盖不到的三块。

- 整模型正确性：短对话贪心生成 + 长上下文检索（答案可自动判定）；
- bf16 臂走第三方 flash-attn（block 256），fp8 臂走 W8A8 FP8 + FP8 KV + 默认融合栈；
- fp8 臂开 prefix cache：同一长前缀先后两个请求，第二个应命中 KV 前缀与 GDN INT8 状态快照
  （prefill 时经 chunk export 的 INT8 导出分支写入），答案仍须正确。

每个臂单独一个进程（27B 两份权重不同时驻留）；``--compare`` 只读两臂落盘结果，不需要 GPU。

    uv run --with ninja python scripts/sm120_e2e_smoke.py --arm fp8     # 主线，必跑
    uv run --with ninja python scripts/sm120_e2e_smoke.py --arm bf16    # 可选：只为覆盖第三方 flash-attn
    uv run python scripts/sm120_e2e_smoke.py --compare bf16 fp8
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MODELS = {
    "bf16": "/root/autodl-tmp/models/Qwen3.5-27B",
    "fp8": "/root/autodl-tmp/models/Qwen3.5-27B-W8A8-FP8",
    "fp8_native": "/root/autodl-tmp/models/Qwen3.5-27B-W8A8-FP8",
    "fp8_fp32state": "/root/autodl-tmp/models/Qwen3.5-27B-W8A8-FP8",
}
# 与 benchmark/config.py 的 bf16_fp16kv / w8a8_fp8kv 臂同一组 backend；融合开关取 Config 默认（生产栈）。
ARM_KWARGS = {
    "bf16": {
        "kvcache_dtype": "fp16",
        "attention_backend": "flash_attn",
        "kvcache_block_size": 256,
        "operator_backend": "cutlass",
        "enable_prefix_cache": False,
    },
    "fp8": {
        "quantization": "w8a8_fp8",
        "kvcache_dtype": "fp8_per_token_head",
        "attention_backend": "cuda",
        "kvcache_block_size": 16,
        "operator_backend": "cutlass",
        "w8a8_fp8_producer_backend": "cuda",
        "w8a8_fp8_gemm_backend": "cutlass",
        "enable_prefix_cache": True,
    },
}
# fp8 臂的 prefill 消费端取 Config 默认（auto → flash_attn，分页 prefill 先反量化成 256-token 页）；
# fp8_native 钉回 native CUDA kernel 作对照。第二个检索请求命中前缀，两臂都覆盖分页 prefill。
ARM_KWARGS["fp8_native"] = {**ARM_KWARGS["fp8"], "quantized_prefill_backend": "native"}
# fp8 臂的 GDN 活动递归状态取 Config 默认（Qwen3.5 → INT8）；fp8_fp32state 钉回 FP32 作对照。
ARM_KWARGS["fp8_fp32state"] = {**ARM_KWARGS["fp8"], "hybrid_state_active_dtype": "fp32"}
COMMON_KWARGS = {
    "max_num_seqs": 4,
    "max_model_len": 8192,
    "max_num_batched_tokens": 2048,
    "gpu_memory_utilization": 0.9,
}
# 第二条是长生成：GDN 活动态逐步量化时误差是否随步数累积，看它与对照臂从第几个 token 分叉。
CHAT_PROMPTS = [("用三句话解释什么是 KV Cache。", 64), ("详细介绍一下长江流域的地理、气候与主要城市。", 512)]
CITIES = [
    "哈尔滨",
    "乌鲁木齐",
    "拉萨",
    "昆明",
    "厦门",
    "青岛",
    "兰州",
    "贵阳",
    "南宁",
    "呼和浩特",
    "西宁",
    "银川",
    "海口",
    "长春",
    "沈阳",
    "太原",
    "石家庄",
    "合肥",
    "南昌",
    "福州",
]
# 两个问题的答案不同（合肥 / 银川），且都不是表里出现最多的城市，排除「猜高频答案」蒙对。
NUM_FACTS, QUERY_A, QUERY_B = 300, 37, 261
RESULT_DIR = Path("logs/sm120-e2e")


def build_context() -> tuple[str, dict[int, str]]:
    """约 4k token 的编号事实表；检索答案由固定种子决定，可自动判对错。"""
    rng = random.Random(20260929)
    facts = {i: rng.choice(CITIES) for i in range(1, NUM_FACTS + 1)}
    lines = [f"档案第 {i} 号记录的登记城市是{city}。" for i, city in facts.items()]
    return "以下是一份档案登记表，请仔细阅读。\n" + "\n".join(lines), facts


def chat_ids(tokenizer, text: str) -> list[int]:
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    return tokenizer.encode(prompt, add_special_tokens=False)


def run_one(llm, prompt_ids: list[int], max_tokens: int) -> dict:
    """单请求同步生成，额外统计本请求实际 prefill 的 token 数（prefix 命中时应远小于 prompt 长度）。"""
    from myvllm import SamplingParams

    llm.add_request(prompt_ids, SamplingParams(temperature=0.0, max_tokens=max_tokens))
    tokens: list[int] = []
    prefilled = 0
    start = time.perf_counter()
    while not llm.is_finished():
        output, prefill_tokens, _ = llm.step()
        prefilled += prefill_tokens
        for _, delta, _ in output:
            tokens.extend(delta)
    return {
        "prompt_tokens": len(prompt_ids),
        "prefilled_tokens": prefilled,
        "token_ids": tokens,
        "text": llm.tokenizer.decode(tokens),
        "seconds": round(time.perf_counter() - start, 2),
    }


def run_arm(arm: str) -> int:
    from myvllm import LLM

    llm = LLM(MODELS[arm], **ARM_KWARGS[arm], **COMMON_KWARGS)
    tokenizer = llm.tokenizer
    results: dict = {"arm": arm, "chat": [], "retrieval": []}
    failures = []

    for text, max_tokens in CHAT_PROMPTS:
        record = run_one(llm, chat_ids(tokenizer, text), max_tokens)
        results["chat"].append(record)
        print(f"\n[chat] {text}\n{record['text'][:400]}\n", flush=True)
        if not record["text"].strip():
            failures.append(f"chat 空输出：{text}")

    context, facts = build_context()
    for index in (QUERY_A, QUERY_B):
        question = f"{context}\n\n问题：档案第 {index} 号记录的登记城市是哪里？只回答城市名。"
        record = run_one(llm, chat_ids(tokenizer, question), 16)
        record.update(index=index, expected=facts[index], correct=facts[index] in record["text"])
        results["retrieval"].append(record)
        print(
            f"[retrieval] #{index} 期望={facts[index]} 输出={record['text'].strip()!r} "
            f"prompt={record['prompt_tokens']} 实际prefill={record['prefilled_tokens']} {record['seconds']}s",
            flush=True,
        )
        if not record["correct"]:
            failures.append(f"检索 #{index} 答错：{record['text'].strip()!r}，期望 {facts[index]}")

    if ARM_KWARGS[arm]["enable_prefix_cache"]:
        first, *later = results["retrieval"]
        # 第二个请求与第一个共享约 4k token 的上下文前缀，命中后只需 prefill 问题尾部。
        for record in later:
            if record["prefilled_tokens"] > first["prompt_tokens"] // 2:
                failures.append(
                    f"prefix cache 未命中：#{record['index']} 实际 prefill {record['prefilled_tokens']} / "
                    f"prompt {record['prompt_tokens']}"
                )

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    (RESULT_DIR / f"{arm}.json").write_text(json.dumps(results, ensure_ascii=False, indent=1))
    llm.exit()
    print(f"\n{arm}: {'PASS' if not failures else 'FAIL'}")
    for failure in failures:
        print(f"  - {failure}")
    return 1 if failures else 0


def compare(base: str, other: str) -> int:
    """两臂同 prompt 的贪心输出从第几个 token 开始分叉；不同精度不要求逐 token 一致，只作参考。"""
    runs = {arm: json.loads((RESULT_DIR / f"{arm}.json").read_text()) for arm in (base, other)}
    for i, (text, _) in enumerate(CHAT_PROMPTS):
        a = runs[base]["chat"][i]["token_ids"]
        b = runs[other]["chat"][i]["token_ids"]
        same = next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        print(f"[compare] chat{i} 前 {same} 个 token 一致（{base} {len(a)} / {other} {len(b)}）：{text}")
    for arm, run in runs.items():
        correct = sum(r["correct"] for r in run["retrieval"])
        print(f"[compare] {arm} 检索 {correct}/{len(run['retrieval'])} 正确")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--arm", choices=sorted(ARM_KWARGS))
    group.add_argument("--compare", nargs=2, metavar=("BASE", "OTHER"), help="对比两臂落盘结果，如 bf16 fp8")
    args = parser.parse_args()
    return compare(*args.compare) if args.compare else run_arm(args.arm)


if __name__ == "__main__":
    sys.exit(main())
