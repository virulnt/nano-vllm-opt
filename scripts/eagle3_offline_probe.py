"""离线探测 EAGLE-3 chain draft 的接受长度和 top-1 一致率。

脚本刻意绕开 Scheduler：它只验证 Stage B 门禁所需的 target/draft 配对、
accept-length 和 teacher-forcing 一致率，不声明引擎已经支持 EAGLE-3。

示例：
    uv run python scripts/eagle3_offline_probe.py \
        --model ~/huggingface/Qwen3-4B \
        --eagle3-model ~/huggingface/Qwen3-4B_eagle3 \
        --metric accept --method both --temperature 0 --prompt-set both \
        --num-prompts 6 --max-tokens 128 --output /tmp/eagle3-greedy.json

    uv run python scripts/eagle3_offline_probe.py \
        --model ~/huggingface/Qwen3-4B \
        --eagle3-model ~/huggingface/Qwen3-4B_eagle3 \
        --metric top1 --prompt-set both --num-prompts 6
"""

import argparse
import json
import os
import random
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from benchmarks.protocol import fingerprint_dataset, write_result_document
from myvllm.config import Config
from myvllm.engine.block_manager import BlockManager
from myvllm.engine.model_runner import ModelRunner
from myvllm.engine.sequence import Sequence
from myvllm.engine.speculative import NgramProposer, rejection_verify
from myvllm.models.eagle3 import load_eagle3_checkpoint
from myvllm.sampling_params import SamplingParams
from myvllm.utils.context import get_context, reset_context

_REPETITIVE_PROMPT = "The quick brown fox jumps over the lazy dog. " * 5
_WIKITEXT_SAMPLE = (
    Path(__file__).resolve().parents[1] / "benchmarks" / "wikitext_sample.txt"
)
_DATASET_CACHE = Path(__file__).resolve().parents[1] / "cache"


def _parse_tap_indices(raw: str | None, num_layers: int) -> tuple[int, int, int] | None:
    """解析 T4b 实验用层号；正常探测仍走模型内固定的 Stage A tap。"""
    if raw is None:
        return None
    try:
        indices = tuple(int(value) for value in raw.split(","))
    except ValueError as exc:
        raise ValueError("--tap-indices 必须是逗号分隔的三个整数") from exc
    if len(indices) != 3 or tuple(sorted(indices)) != indices or len(set(indices)) != 3:
        raise ValueError("--tap-indices 必须是三个严格递增的层号")
    if indices[0] <= 0 or indices[-1] >= num_layers:
        raise ValueError(f"--tap-indices 必须在 [1, {num_layers - 1}] 内")
    return indices


def _run_forward(
    model_runner: ModelRunner,
    seq: Sequence,
    return_eagle_features: bool,
    tap_indices: tuple[int, int, int] | None = None,
    tap_source: str = "input",
    tap_representation: str = "residual",
):
    """执行一次变长 prefill 前向并返回 query 位置的 logits 与融合特征。

    ``tap_indices`` 仅供 T4b 排障扫描：``input`` 用前一层的输出 hook 复现
    「进入指定层前的完整残差流」，``output`` 则取指定层输出。表示可为完整残差流、
    delta 或下一层 input layernorm 输出；不改写生产模型的固定 Stage A tap。
    """
    input_ids, positions = model_runner.prepare_prefill([seq])
    q = seq.num_scheduled_tokens
    get_context().logits_indices = torch.arange(q, device=input_ids.device)
    hooks = []
    captured: dict[int, torch.Tensor] = {}
    try:
        if tap_indices is not None:
            layers = model_runner.model.model.layers
            for index in tap_indices:
                hook_layer = index - 1 if tap_source == "input" else index

                def capture(_, __, output, *, tap_index=index):
                    hidden_states, residual = output
                    if tap_representation == "residual":
                        captured[tap_index] = (
                            hidden_states + residual
                            if residual is not None
                            else hidden_states
                        )
                    elif tap_representation == "hidden":
                        captured[tap_index] = hidden_states
                    else:
                        normalized = layers[tap_index].input_layernorm(
                            hidden_states, residual
                        )
                        captured[tap_index] = (
                            normalized[0] if residual is not None else normalized
                        )

                hooks.append(layers[hook_layer].register_forward_hook(capture))
        with torch.inference_mode():
            out = model_runner.model(
                input_ids, positions, return_eagle_features and tap_indices is None
            )
            if tap_indices is None:
                hidden_states, fused = out if return_eagle_features else (out, None)
            else:
                hidden_states = out
                if len(captured) != len(tap_indices):
                    raise RuntimeError("T4b tap hook 未捕获全部指定层的特征")
                fused = torch.cat([captured[index] for index in tap_indices], dim=-1)
            return model_runner.model.compute_logits(hidden_states), fused
    finally:
        for hook in hooks:
            hook.remove()
        reset_context()


def _prompt_record(prompt_id: str, text: str, tokenizer) -> dict:
    token_ids = tokenizer.encode(text)
    if len(token_ids) < 3:
        raise ValueError(
            f"{prompt_id} 只有 {len(token_ids)} 个 token，top-1 指标至少需要 3 个"
        )
    return {"id": prompt_id, "text": text, "token_ids": token_ids}


def _load_wikitext_prompts(tokenizer, num_prompts: int) -> list[dict]:
    """从仓库固定 wikitext 样本分句取不重叠 prompt，保持离线可复现。"""
    text = _WIKITEXT_SAMPLE.read_text(encoding="utf-8").strip()
    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", text)
        if sentence.strip()
    ]
    if num_prompts > len(sentences):
        raise ValueError(
            f"wikitext 固定样本只有 {len(sentences)} 条句子，不能提供 {num_prompts} 条不重叠 prompt；"
            "请降低 --num-prompts 或使用 --prompts-file。"
        )
    return [
        _prompt_record(f"wikitext-{i}", sentence, tokenizer)
        for i, sentence in enumerate(sentences[:num_prompts])
    ]


def _load_gsm8k_prompts(tokenizer, num_prompts: int, seed: int) -> list[dict]:
    """按固定 seed 从 GSM8K test 集抽题，不混入答案或重复模板。"""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "GSM8K 探测需要 datasets；请安装包含该依赖的评测环境。"
        ) from exc

    dataset = load_dataset(
        "openai/gsm8k", "main", split="test", cache_dir=str(_DATASET_CACHE)
    )
    if num_prompts > len(dataset):
        raise ValueError(
            f"GSM8K test 只有 {len(dataset)} 条，不能抽取 {num_prompts} 条"
        )
    indices = random.Random(seed).sample(range(len(dataset)), num_prompts)
    return [
        _prompt_record(
            f"gsm8k-{index}",
            f"Question: {dataset[index]['question']}\nAnswer:",
            tokenizer,
        )
        for index in indices
    ]


def load_prompts(args, tokenizer) -> list[dict]:
    """加载中性样本；重复文本只能经显式 ``repetitive`` 档进入。"""
    if args.prompts_file:
        lines = Path(args.prompts_file).read_text(encoding="utf-8").splitlines()
        prompts = [line for line in lines if line.strip()]
        if not prompts:
            raise ValueError(f"{args.prompts_file} 没有非空 prompt")
        return [
            _prompt_record(f"file-{i}", prompt, tokenizer)
            for i, prompt in enumerate(prompts)
        ]
    if args.prompt_set == "repetitive":
        return [_prompt_record("repetitive-0", _REPETITIVE_PROMPT, tokenizer)]
    if args.prompt_set == "wikitext":
        return _load_wikitext_prompts(tokenizer, args.num_prompts)
    if args.prompt_set == "gsm8k":
        return _load_gsm8k_prompts(tokenizer, args.num_prompts, args.seed)
    return [
        *_load_wikitext_prompts(tokenizer, args.num_prompts),
        *_load_gsm8k_prompts(tokenizer, args.num_prompts, args.seed),
    ]


def run_probe(
    model_runner: ModelRunner,
    block_manager: BlockManager,
    prompt: dict,
    method: str,
    k: int,
    max_tokens: int,
    temperature: float,
    ngram_proposer: NgramProposer | None = None,
    eagle_model=None,
) -> list[int]:
    """返回单条 prompt 的每步 accept length；prefill 本身不计入结果。"""
    return_eagle = method == "eagle3"
    sp = SamplingParams(temperature=temperature, max_tokens=max_tokens, ignore_eos=True)
    seq = Sequence(prompt["token_ids"], sp)
    seq.is_prefill = True
    seq.num_scheduled_tokens = seq.num_tokens
    if len(block_manager.free_block_ids) < seq.num_blocks:
        raise RuntimeError(
            f"KV block 不足：需 {seq.num_blocks}，剩 {len(block_manager.free_block_ids)}"
        )
    block_manager.allocate(seq, 0)

    accept_lengths: list[int] = []
    fused_features = None
    eagle_kv = None
    try:
        while seq.num_completion_tokens < max_tokens:
            if seq.is_prefill:
                draft: list[int] = []
            elif method == "ngram":
                assert ngram_proposer is not None
                draft = ngram_proposer.propose(seq.token_ids)
            else:
                assert eagle_model is not None
                draft, eagle_kv = eagle_model.forward_chain(
                    fused_features,
                    seq.last_token,
                    k,
                    start_position=seq.num_tokens - 1,
                    kv_cache=eagle_kv,
                )
            if draft:
                seq.stage_drafts(draft)
                if not block_manager.can_append(seq):
                    seq.drop_drafts()
            seq.num_scheduled_tokens = 1 + len(seq.draft_tokens)
            block_manager.may_append(seq)

            logits, fused = _run_forward(model_runner, seq, return_eagle)
            d = len(seq.draft_tokens)
            rows = logits if d > 0 else logits[-1:]
            if temperature == 0:
                accepted = rejection_verify(
                    seq.draft_tokens, rows, model_runner.sampler, temperature=0
                )
            else:
                temps = torch.full(
                    (rows.size(0),),
                    temperature,
                    dtype=torch.float32,
                    device=rows.device,
                )
                probs = model_runner.sampler.probs(rows, temps)
                accepted = rejection_verify(
                    seq.draft_tokens,
                    probs,
                    model_runner.sampler,
                    temperature=temperature,
                )

            if seq.is_prefill:
                block_manager.hash_blocks(seq)
                seq.num_cached_tokens += seq.num_scheduled_tokens
                seq.num_scheduled_tokens = 0
                if return_eagle:
                    n = fused.size(0)
                    eagle_kv = eagle_model.prime(
                        fused[: n - 1],
                        seq.token_ids[1:n],
                        start_position=1,
                        kv_cache=None,
                    )
                    fused_features = fused[-1:]
                seq.append_token(accepted[0])
                seq.is_prefill = False
                continue

            accept_lengths.append(len(accepted))
            seq.commit_verified(accepted)
            if return_eagle and len(accepted) > 1:
                eagle_kv = eagle_model.prime(
                    fused[: len(accepted) - 1],
                    accepted[: len(accepted) - 1],
                    start_position=seq.num_cached_tokens + 1,
                    kv_cache=eagle_kv,
                )
            seq.num_scheduled_tokens = len(accepted)
            block_manager.hash_blocks(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            if return_eagle:
                fused_features = fused[len(accepted) - 1 : len(accepted)]
    finally:
        block_manager.deallocate(seq)
    return accept_lengths


def run_top1_probe(
    model_runner: ModelRunner,
    block_manager: BlockManager,
    prompt: dict,
    eagle_model,
    tap_indices: tuple[int, int, int] | None,
    tap_source: str,
    tap_representation: str,
) -> dict:
    """teacher forcing 下逐位置比较 EAGLE draft 与 target 的真实词表 top-1。"""
    seq = Sequence(prompt["token_ids"])
    seq.is_prefill = True
    seq.num_scheduled_tokens = seq.num_tokens
    if len(block_manager.free_block_ids) < seq.num_blocks:
        raise RuntimeError(
            f"KV block 不足：需 {seq.num_blocks}，剩 {len(block_manager.free_block_ids)}"
        )
    block_manager.allocate(seq, 0)
    try:
        logits, fused = _run_forward(
            model_runner,
            seq,
            return_eagle_features=True,
            tap_indices=tap_indices,
            tap_source=tap_source,
            tap_representation=tap_representation,
        )
    finally:
        block_manager.deallocate(seq)

    matches = 0
    buckets: dict[str, list[int]] = {"1-31": [0, 0], "32-127": [0, 0], "128+": [0, 0]}
    kv_cache = None
    token_ids = prompt["token_ids"]
    # fused[p - 1] 与 token[p] 是 draft 预测 token[p + 1] 的一对输入；target 的
    # logits[p] 也正是 token[p + 1] 的预测分布。kv_cache 只包含已经 teacher-force
    # 的真实位置，避免未来 token 泄漏进 draft。
    for position in range(1, len(token_ids) - 1):
        draft, kv_cache = eagle_model.forward_chain(
            fused[position - 1 : position],
            token_ids[position],
            k=1,
            start_position=position,
            kv_cache=kv_cache,
        )
        target = int(logits[position].argmax())
        bucket = "1-31" if position < 32 else "32-127" if position < 128 else "128+"
        buckets[bucket][1] += 1
        if draft[0] == target:
            matches += 1
            buckets[bucket][0] += 1
    total = len(token_ids) - 2
    return {
        "prompt_id": prompt["id"],
        "positions": total,
        "matches": matches,
        "rate": matches / total,
        "position_buckets": {
            name: {
                "matches": counts[0],
                "positions": counts[1],
                "rate": counts[0] / counts[1] if counts[1] else None,
            }
            for name, counts in buckets.items()
        },
    }


def _accept_result(
    method: str, temperature: float, results: list[tuple[dict, list[int]]]
) -> dict:
    flat = [length for _, lengths in results for length in lengths]
    if not flat:
        raise RuntimeError(f"{method} 没有有效 decode 步")
    return {
        "metric": "accept",
        "method": method,
        "temperature": temperature,
        "steps": len(flat),
        "mean_accept_len": statistics.mean(flat),
        "median_accept_len": statistics.median(flat),
        "min_accept_len": min(flat),
        "max_accept_len": max(flat),
        "prompts": [
            {
                "prompt_id": prompt["id"],
                "steps": len(lengths),
                "mean_accept_len": statistics.mean(lengths) if lengths else None,
                "accept_lengths": lengths,
            }
            for prompt, lengths in results
        ],
    }


def _top1_result(results: list[dict]) -> dict:
    matches = sum(result["matches"] for result in results)
    positions = sum(result["positions"] for result in results)
    buckets: dict[str, list[int]] = {"1-31": [0, 0], "32-127": [0, 0], "128+": [0, 0]}
    for result in results:
        for name, values in result["position_buckets"].items():
            buckets[name][0] += values["matches"]
            buckets[name][1] += values["positions"]
    return {
        "metric": "top1",
        "method": "eagle3",
        "positions": positions,
        "matches": matches,
        "rate": matches / positions,
        "position_buckets": {
            name: {
                "matches": counts[0],
                "positions": counts[1],
                "rate": counts[0] / counts[1] if counts[1] else None,
            }
            for name, counts in buckets.items()
        },
        "prompts": results,
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", default=os.path.expanduser("~/huggingface/Qwen3-4B"))
    parser.add_argument(
        "--eagle3-model", default=os.path.expanduser("~/huggingface/Qwen3-4B_eagle3")
    )
    parser.add_argument("--metric", choices=["accept", "top1"], default="accept")
    parser.add_argument("--method", choices=["ngram", "eagle3", "both"], default="both")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--k", type=int, default=4, help="num_speculative_tokens")
    parser.add_argument("--ngram-max", type=int, default=3)
    parser.add_argument("--ngram-min", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument(
        "--prompt-set",
        choices=["wikitext", "gsm8k", "both", "repetitive"],
        default="both",
    )
    parser.add_argument(
        "--num-prompts", type=int, default=6, help="每个中性数据集的 prompt 数"
    )
    parser.add_argument(
        "--prompts-file", default=None, help="每行一个自定义 prompt；覆盖 --prompt-set"
    )
    parser.add_argument(
        "--tap-indices",
        default=None,
        help="T4b 诊断用三层号，如 1,17,32；默认使用 Stage A 固定层",
    )
    parser.add_argument(
        "--tap-source",
        choices=["input", "output"],
        default="input",
        help="T4b 的 tap 取层输入残差流或该层输出；仅与 --tap-indices 一起使用",
    )
    parser.add_argument(
        "--tap-representation",
        choices=["residual", "hidden", "input_norm"],
        default="residual",
        help="T4b 的 tap 表示；仅与 --tap-indices 一起使用",
    )
    parser.add_argument("--output", default=None, help="将完整逐 prompt 数据写为 JSON")
    args = parser.parse_args()
    if args.temperature < 0:
        parser.error("--temperature 必须 >= 0")
    if args.k < 1 or args.max_tokens < 1 or args.num_prompts < 1:
        parser.error("--k、--max-tokens 与 --num-prompts 必须 >= 1")

    config = Config(
        args.model,
        enforce_eager=True,
        speculative=False,
        tensor_parallel_size=1,
        max_num_seqs=1,
        max_num_batched_tokens=2048,
        max_model_len=2048,
    )
    tap_indices = _parse_tap_indices(
        args.tap_indices, config.hf_config.num_hidden_layers
    )
    if (
        args.tap_source != "input" or args.tap_representation != "residual"
    ) and tap_indices is None:
        parser.error(
            "--tap-source 或 --tap-representation 的非默认值需要 --tap-indices"
        )
    model_runner = ModelRunner(config, 0, [])
    block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
    Sequence.block_size = config.kvcache_block_size
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
        prompts = load_prompts(args, tokenizer)
        metadata = {
            "model": args.model,
            "eagle3_model": args.eagle3_model,
            "prompt_set": args.prompt_set if not args.prompts_file else "file",
            "prompt_count": len(prompts),
            "k": args.k,
            "seed": args.seed,
            "tap_indices": tap_indices,
            "tap_source": args.tap_source if tap_indices is not None else None,
            "tap_representation": (
                args.tap_representation if tap_indices is not None else None
            ),
        }
        if args.metric == "top1":
            eagle_model = load_eagle3_checkpoint(
                args.eagle3_model,
                config.hf_config,
                model_runner.model.model.embed_tokens,
            ).to(
                device=next(model_runner.model.parameters()).device,
                dtype=config.hf_config.dtype,
            )
            records = [
                _top1_result(
                    [
                        run_top1_probe(
                            model_runner,
                            block_manager,
                            prompt,
                            eagle_model,
                            tap_indices,
                            args.tap_source,
                            args.tap_representation,
                        )
                        for prompt in prompts
                    ]
                )
            ]
        else:
            records = []
            if args.method in ("ngram", "both"):
                torch.manual_seed(args.seed)
                proposer = NgramProposer(args.k, args.ngram_max, args.ngram_min)
                records.append(
                    _accept_result(
                        "ngram",
                        args.temperature,
                        [
                            (
                                prompt,
                                run_probe(
                                    model_runner,
                                    block_manager,
                                    prompt,
                                    "ngram",
                                    args.k,
                                    args.max_tokens,
                                    args.temperature,
                                    ngram_proposer=proposer,
                                ),
                            )
                            for prompt in prompts
                        ],
                    )
                )
            if args.method in ("eagle3", "both"):
                eagle_model = load_eagle3_checkpoint(
                    args.eagle3_model,
                    config.hf_config,
                    model_runner.model.model.embed_tokens,
                ).to(
                    device=next(model_runner.model.parameters()).device,
                    dtype=config.hf_config.dtype,
                )
                torch.manual_seed(args.seed)
                records.append(
                    _accept_result(
                        "eagle3",
                        args.temperature,
                        [
                            (
                                prompt,
                                run_probe(
                                    model_runner,
                                    block_manager,
                                    prompt,
                                    "eagle3",
                                    args.k,
                                    args.max_tokens,
                                    args.temperature,
                                    eagle_model=eagle_model,
                                ),
                            )
                            for prompt in prompts
                        ],
                    )
                )
        report = {"metadata": metadata, "results": records}
    finally:
        model_runner.exit()

    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.output:
        write_result_document(
            args.output,
            report,
            config={
                **metadata,
                "metric": args.metric,
                "method": args.method,
                "temperature": args.temperature,
                "max_tokens": args.max_tokens,
                "ngram_max": args.ngram_max,
                "ngram_min": args.ngram_min,
            },
            dataset_fingerprint=fingerprint_dataset(
                {"id": prompt["id"], "token_ids": prompt["token_ids"]}
                for prompt in prompts
            ),
            warmup=0,
            repeats=1,
        )


if __name__ == "__main__":
    main()
