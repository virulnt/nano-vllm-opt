"""离线 accept-length 探测：chain-mode EAGLE-3 vs. ngram（Stage A 交付物）。

单序列、非分页调度：绕开 ``Scheduler`` 的批处理与提案分发逻辑，直接持有一个
``Sequence`` 并调用 ``BlockManager``/``ModelRunner`` 的底层方法自己推进——
这是 Stage A 明确的约束（不改 ``myvllm/engine/{scheduler,model_runner,
sequence}.py``），因为当前 ``ModelRunner.run``/``run_speculative`` 都不支持
``return_eagle_features``，只有绕开它们直接调用 ``model_runner.model(...)``
才能同时拿到 EAGLE-3 需要的融合特征。"KV 分配"本身仍复用现有
``BlockManager.allocate``/``can_append``/``may_append``/``hash_blocks``——
"绕开 Scheduler" 指不使用调度决策与批处理，不是绕开分页 KV 本身。

验证逻辑与生产路径完全一致：每一步都调用未改动的
``myvllm.engine.speculative.rejection_verify``；prompt 刚结束的第一步用空
draft 列表跑一次（等价 bonus token 语义），之后每步按 method 生成 draft 再验证，
与 ``model_runner.run_speculative``/``verify_seq`` 的逻辑一致，只是搬到脚本
里手动驱动。

用法：
    uv run python scripts/eagle3_offline_probe.py \\
        --model ~/huggingface/Qwen3-4B --eagle3-model ~/huggingface/Qwen3-4B_eagle3 \\
        --method both --k 4 --max-tokens 64

本脚本本次只交付"可运行、逻辑自洽"的骨架；真实 accept-length 数据需要在有
GPU 的环境实际运行后回填到 results/（.claude/rules/docs-results.md 的硬约束：
没有实际运行不得声称任何数值结论）。
"""
import argparse
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from myvllm.config import Config
from myvllm.engine.block_manager import BlockManager
from myvllm.engine.model_runner import ModelRunner
from myvllm.engine.ngram import NgramProposer
from myvllm.engine.sequence import Sequence
from myvllm.engine.speculative import rejection_verify
from myvllm.models.eagle3 import load_eagle3_checkpoint
from myvllm.sampling_params import SamplingParams
from myvllm.utils.context import get_context, reset_context

DEFAULT_PROMPTS = [
    "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)\n\n# 重复调用几次看看效果\nfor i in range(10):\n    print(fibonacci(i))\n",
    "北京是中国的首都，也是政治、文化和国际交流中心。请介绍一下北京的历史沿革，包括各个朝代的建都情况和城市变迁。",
    "The quick brown fox jumps over the lazy dog. " * 5,
]


def _run_forward(model_runner: ModelRunner, seq: Sequence, return_eagle_features: bool):
    """跑一次变长 prefill 前向（``run_speculative`` 的同一模式，规避 CUDA
    graph 路径），返回该序列每个 query 位置的 logits 与（可选）融合特征。"""
    input_ids, positions = model_runner.prepare_prefill([seq])
    q = seq.num_scheduled_tokens
    get_context().logits_indices = torch.arange(q, device=input_ids.device)
    with torch.inference_mode():
        out = model_runner.model(input_ids, positions, return_eagle_features)
        hidden_states, fused = out if return_eagle_features else (out, None)
        logits = model_runner.model.compute_logits(hidden_states)
    reset_context()
    return logits, fused


def run_probe(
    model_runner: ModelRunner,
    block_manager: BlockManager,
    tokenizer,
    prompt: str,
    method: str,
    k: int,
    max_tokens: int,
    ngram_proposer: NgramProposer | None = None,
    eagle_model=None,
) -> list[int]:
    """单个 prompt 的每步 accept length 列表（长度 = decode 步数）。"""
    return_eagle = method == "eagle3"
    token_ids = tokenizer.encode(prompt)
    sp = SamplingParams(temperature=1.0, max_tokens=max_tokens, ignore_eos=True)
    seq = Sequence(token_ids, sp)
    seq.is_prefill = True
    seq.num_scheduled_tokens = seq.num_tokens
    if len(block_manager.free_block_ids) < seq.num_blocks:
        raise RuntimeError(f"KV block 不足：需 {seq.num_blocks}，剩 {len(block_manager.free_block_ids)}")
    block_manager.allocate(seq, 0)

    accept_lengths: list[int] = []
    fused_features = None
    eagle_kv = None  # draft 持久 KV：普通 Python 局部变量，不进 BlockManager 生命周期
    try:
        while seq.num_completion_tokens < max_tokens:
            if seq.is_prefill:
                draft: list[int] = []  # prompt 尚未跑完，不投机
            elif method == "ngram":
                draft = ngram_proposer.propose(seq.token_ids)
            else:
                draft, eagle_kv = eagle_model.forward_chain(
                    fused_features, seq.last_token, k,
                    start_position=seq.num_tokens - 1, kv_cache=eagle_kv,
                )
            if draft:
                seq.stage_drafts(draft)
                if not block_manager.can_append(seq):  # draft 需要的块不够，退回不投机
                    seq.drop_drafts()
            seq.num_scheduled_tokens = 1 + len(seq.draft_tokens)
            block_manager.may_append(seq)

            logits, fused = _run_forward(model_runner, seq, return_eagle)
            d = len(seq.draft_tokens)
            rows = logits if d > 0 else logits[-1:]
            temps = torch.full((rows.size(0),), seq.temperature, dtype=torch.float32, device=rows.device)
            probs = model_runner.sampler.probs(rows, temps)
            accepted = rejection_verify(seq.draft_tokens, probs, model_runner.sampler)

            if seq.is_prefill:
                block_manager.hash_blocks(seq)
                seq.num_cached_tokens += seq.num_scheduled_tokens
                seq.num_scheduled_tokens = 0
                if return_eagle:
                    # 根因修复（见 docs/findings/eagle3-chain-mode-stage-a-probe.md）：
                    # draft 的单层 self-attention 若每次调用都从空 kv_cache 起步，
                    # 永远看不到 seed 位置之前的任何真实历史。用整段 prompt
                    # （除最后一个位置——那个位置留给下面的 seed）prime 一次持久
                    # kv_cache。fused[p] 是"处理完位置 p 之后"的 tap，天然与位置
                    # p+1 的真实 token 配对（预测关系，而非同位置），与 forward_chain
                    # 自身 fused_features/last_token_id 的既有配对约定一致——
                    # 这也是为什么 start_position=1（配 token_ids[1]）而不是 0。
                    n = fused.size(0)
                    eagle_kv = eagle_model.prime(
                        fused[: n - 1], seq.token_ids[1:n], start_position=1, kv_cache=None,
                    )
                    fused_features = fused[-1:]  # 最后一个 prompt 位置对应的融合特征
                seq.append_token(accepted[0])
                seq.is_prefill = False
                continue

            accept_lengths.append(len(accepted))
            seq.commit_verified(accepted)
            if return_eagle and len(accepted) > 1:
                # 本步验证覆盖多个真实位置（部分/全部 draft 被接受）；除最后一个
                # 位置外全部 prime 进持久 kv_cache，理由同上——最后一个留给下面
                # 的新 seed。fused 的行索引与 accepted 的对应关系见探测脚本
                # 顶部 docstring 的"验证逻辑与生产路径完全一致"说明：fused[m]
                # 是验证 accepted[m] 时用到的那次前向 tap，也正是 accepted[m]
                # 的"预测前"位置——与 prime() 的位置约定一致，start_position 用
                # accepted[0] 的真实绝对位置（未接受 draft 前的 num_cached_tokens+1）。
                eagle_kv = eagle_model.prime(
                    fused[: len(accepted) - 1], accepted[: len(accepted) - 1],
                    start_position=seq.num_cached_tokens + 1, kv_cache=eagle_kv,
                )
            seq.num_scheduled_tokens = len(accepted)
            block_manager.hash_blocks(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            if return_eagle:
                # 最后一个被保留位置对应的融合特征：与 target KV cache 的保留口径
                # 一致（见 spec 第 3 节关于 hidden-state 缓存时机的结论）。
                fused_features = fused[len(accepted) - 1: len(accepted)]
    finally:
        block_manager.deallocate(seq)
    return accept_lengths


def _summarize(name: str, accept_lengths_per_prompt: list[list[int]]) -> None:
    flat = [a for seq in accept_lengths_per_prompt for a in seq]
    if not flat:
        print(f"[{name}] 无有效 decode 步（prompt 太长或 max_tokens 太小）")
        return
    print(f"[{name}] steps={len(flat)} mean_accept_len={statistics.mean(flat):.3f} "
          f"median={statistics.median(flat)} max={max(flat)} min={min(flat)}")
    for i, lengths in enumerate(accept_lengths_per_prompt):
        if lengths:
            print(f"  prompt[{i}]: mean={statistics.mean(lengths):.3f} steps={lengths}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=os.path.expanduser("~/huggingface/Qwen3-4B"))
    parser.add_argument("--eagle3-model", default=os.path.expanduser("~/huggingface/Qwen3-4B_eagle3"))
    parser.add_argument("--method", choices=["ngram", "eagle3", "both"], default="both")
    parser.add_argument("--k", type=int, default=4, help="num_speculative_tokens")
    parser.add_argument("--ngram-max", type=int, default=3)
    parser.add_argument("--ngram-min", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--prompts-file", default=None, help="每行一个 prompt；不提供则用内置默认样本")
    args = parser.parse_args()

    prompts = DEFAULT_PROMPTS
    if args.prompts_file:
        with open(args.prompts_file, encoding="utf-8") as handle:
            prompts = [line.rstrip("\n") for line in handle if line.strip()]

    # 单序列离线探测，不需要大批量容量；本卡（12GB）默认 max_num_batched_tokens
    # 按更大显存card设计的 warmup 批次会直接吃满显存导致 num_kvcache_blocks<=0，
    # 缩到与探测场景匹配的规模。
    config = Config(
        args.model, enforce_eager=True, speculative=False, tensor_parallel_size=1,
        max_num_seqs=1, max_num_batched_tokens=2048, max_model_len=2048,
    )
    model_runner = ModelRunner(config, 0, [])
    block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
    Sequence.block_size = config.kvcache_block_size
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)

    try:
        if args.method in ("ngram", "both"):
            proposer = NgramProposer(args.k, args.ngram_max, args.ngram_min)
            results = [
                run_probe(model_runner, block_manager, tokenizer, p, "ngram", args.k, args.max_tokens,
                          ngram_proposer=proposer)
                for p in prompts
            ]
            _summarize("ngram", results)

        if args.method in ("eagle3", "both"):
            eagle_model = load_eagle3_checkpoint(
                args.eagle3_model, config.hf_config, model_runner.model.model.embed_tokens
            ).to(device=next(model_runner.model.parameters()).device, dtype=config.hf_config.dtype)
            results = [
                run_probe(model_runner, block_manager, tokenizer, p, "eagle3", args.k, args.max_tokens,
                          eagle_model=eagle_model)
                for p in prompts
            ]
            _summarize("eagle3 (chain)", results)
    finally:
        model_runner.exit()


if __name__ == "__main__":
    main()
