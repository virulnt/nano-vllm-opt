"""MTP draft 词表子集：用目标模型自己的生成统计输出 token 频率，导出前 N 个高频 token id。

draft 每个位置都要算一次整词表 lm_head；限制到高频子集后 draft 只在子集上取 argmax。验证仍用
整词表，输出分布不变，子集只影响接受率。语料来自目标模型（非投机）在给定 prompt 上的生成，
prompt 文件是 JSONL，每行 ``{"prompt": 文本}``，按 chat template（关闭 thinking）包装。

产物 ``draft_vocab_<N>.json``：``{"token_ids": [...按频率降序], "source": {...}}``；不足 N 个
已见 token 时只写已见的部分，并在 ``source.distinct_tokens`` 里记录。
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def build_counts(llm, prompts: list[str], *, max_tokens: int, seed: int) -> Counter:
    import torch

    from myvllm.sampling_params import SamplingParams

    torch.manual_seed(seed)
    tokenizer = llm.tokenizer
    encoded = [
        tokenizer.encode(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        )
        for prompt in prompts
    ]
    # 与 Qwen 非思考模式推荐采样一致，避免贪心把语料收窄到少数模板化续写。
    params = SamplingParams(temperature=0.7, top_p=0.8, top_k=20, max_tokens=max_tokens)
    counts: Counter = Counter()
    for output in llm.generate(encoded, params, use_tqdm=True):
        counts.update(output["token_ids"])
    return counts


def write_subsets(counts: Counter, sizes: list[int], out_dir: Path, source: dict) -> list[Path]:
    ranked = [token for token, _ in counts.most_common()]
    total = sum(counts.values())
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for size in sizes:
        token_ids = ranked[:size]
        covered = sum(counts[token] for token in token_ids)
        doc = {
            "token_ids": token_ids,
            "source": {
                **source,
                "requested_size": size,
                "distinct_tokens": len(ranked),
                "generated_tokens": total,
                "coverage": covered / total if total else 0.0,
            },
        }
        path = out_dir / f"draft_vocab_{size}.json"
        path.write_text(json.dumps(doc), encoding="utf-8")
        paths.append(path)
    return paths


def load_draft_vocab(path: str | Path, vocab_size: int) -> list[int]:
    """读取并校验 draft 词表：非空、无重复、全部落在 ``[0, vocab_size)``。"""
    token_ids = json.loads(Path(path).read_text(encoding="utf-8")).get("token_ids")
    if not isinstance(token_ids, list) or not token_ids:
        raise ValueError(f"{path} 缺少非空的 token_ids 列表")
    if any(type(token) is not int or not 0 <= token < vocab_size for token in token_ids):
        raise ValueError(f"{path} 的 token_ids 必须是 [0, {vocab_size}) 内的整数")
    if len(set(token_ids)) != len(token_ids):
        raise ValueError(f"{path} 的 token_ids 有重复")
    return token_ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="目标模型产物目录")
    parser.add_argument("--prompts", required=True, help='JSONL，每行 {"prompt": 文本}')
    parser.add_argument("--sizes", default="8192,16384,32768")
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--max-num-seqs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    from myvllm.llm import LLM

    prompts_path = Path(args.prompts)
    prompts = [json.loads(line)["prompt"] for line in prompts_path.read_text(encoding="utf-8").splitlines() if line]
    llm = LLM(
        args.model,
        quantization="w8a8_fp8",
        kvcache_dtype="fp8_per_token_head",
        attention_backend="cuda",
        max_num_seqs=args.max_num_seqs,
        max_model_len=4096,
        enable_prefix_cache=False,
    )
    counts = build_counts(llm, prompts, max_tokens=args.max_tokens, seed=args.seed)
    source = {
        "model": args.model,
        "prompts": str(prompts_path),
        "prompts_sha256": hashlib.sha256(prompts_path.read_bytes()).hexdigest(),
        "num_prompts": len(prompts),
        "max_tokens": args.max_tokens,
        "sampling": "temperature=0.7 top_p=0.8 top_k=20",
        "seed": args.seed,
    }
    for path in write_subsets(counts, [int(size) for size in args.sizes.split(",")], Path(args.out), source):
        doc = json.loads(path.read_text(encoding="utf-8"))["source"]
        print(f"{path}: {len(json.loads(path.read_text())['token_ids'])} ids, coverage {doc['coverage']:.4f}")


if __name__ == "__main__":
    main()
