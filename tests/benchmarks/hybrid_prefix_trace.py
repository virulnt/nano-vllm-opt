"""V3-A P0 baseline：GPU-only 的 GDN 检查点复用 trace。

回答一个问题：**当前实现里，「KV 还命中着、但 GDN 检查点已经被挤掉」的量有多大。**
这是 V3-A 想回收的那一部分，必须先在改动之前量出来，否则 P6 拿不出对照。

四个量按 `myvllm/engine/hybrid_prefix.py` 的定义直接取自 `HybridStateIndexStats`：

- ``lookups_with_kv_prefix``：KV 侧至少命中一个块的请求数（即「有可复用内容」的分母）；
- ``reused_blocks``：被检查点兑现、真正跳过前向的块数，对应计划里的 GPU C；
- ``clamped_blocks``：KV 命中更长、却因为边界上没有检查点被丢弃的块数，对应 K − C；
- ``evictions`` / ``published``：HBM 检查点池的周转，即上面那笔损失的来源。

## workload 为什么长这样

`seed` 阶段先把 ``docs`` 篇互不相同的长文档各跑一遍，把 KV 块和 GDN 检查点都种下；
`revisit` 阶段再用「同一篇文档 + 各自不同的一个块」回访。KV 块池远大于检查点池
（前者按显存剩余算出成百上千块，后者是 ``hybrid_state_cache_slots`` 份 49.5 MiB），
所以回访时 KV 前缀几乎必然还在，而检查点大概率已被后来的文档挤掉——这正是
vLLM issue #45238 描述的失败模式，也是 V3-A 的目标场景。

所有 prompt 长度都是 block size 的整数倍，且 token 从大词表随机抽取、互不相同，
因此「哪几个块可复用」完全由 trace 决定，可以离线核对，不依赖模型输出。
`seed` 只决定 token 取值，不改变复用结构。
"""

import argparse
import hashlib
import json
import math
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from myvllm.engine.hybrid_state import hybrid_state_bytes
from tests.benchmarks.protocol import write_result_document

VOCAB_LOW = 1000
VOCAB_HIGH = 60000


def build_prompts(*, docs: int, doc_blocks: int, block_size: int, seed: int) -> tuple[list[list[int]], list[list[int]]]:
    """生成 seed / revisit 两阶段的 token prompt。

    revisit prompt = 同一篇文档 + 一个各不相同的尾块。尾块永远不参与跨序列共享，
    所以它保证了「KV 能命中前 doc_blocks 个块」而不是整条 prompt 命中。
    """
    import random

    rng = random.Random(seed)
    documents = [[rng.randint(VOCAB_LOW, VOCAB_HIGH) for _ in range(doc_blocks * block_size)] for _ in range(docs)]
    suffixes = [[rng.randint(VOCAB_LOW, VOCAB_HIGH) for _ in range(block_size)] for _ in range(docs)]
    revisits = [document + suffix for document, suffix in zip(documents, suffixes)]
    return documents, revisits


def fingerprint(prompts: list[list[int]]) -> str:
    digest = hashlib.sha256()
    for prompt in prompts:
        digest.update(json.dumps(prompt, separators=(",", ":")).encode())
    return digest.hexdigest()


def _percentile(values: list[float], fraction: float) -> float:
    """最近秩分位数。样本量小时它就是「第 k 大」，因此调用方必须一起报 n。"""
    if not values:
        return float("nan")
    if not 0 <= fraction <= 1:
        raise ValueError(f"fraction 必须在 [0, 1]，实际 {fraction}")
    ordered = sorted(values)
    rank = max(1, math.ceil(fraction * len(ordered)))
    return ordered[rank - 1]


def drive(llm, prompts, params) -> tuple[float, list[float], list[float], str]:
    """闭环提交一批请求并逐步驱动引擎，记录每条请求的首/末 token 时刻。

    **这是闭环批量提交，不是开环到达**：所有请求在 t=0 一起进队列，TTFT 因此包含
    排队时间，不能与开环 serving 的 TTFT 直接比较。用 `step()` 而不是 `generate()`
    是因为后者只在整批结束后返回，拿不到逐请求的时刻。

    输出指纹按**提交顺序**（seq_id 单调递增）取 token id，跨重放与跨进程都稳定；
    比对解码文本更严格，也不受 tokenizer 影响。
    """
    for prompt in prompts:
        llm.add_request(prompt, params)
    torch.cuda.synchronize()
    started = time.perf_counter()
    first_at: dict[int, float] = {}
    last_at: dict[int, float] = {}
    counts: dict[int, int] = {}
    tokens: dict[int, list[int]] = {}
    while not llm.is_finished():
        outputs, _, _ = llm.step()
        if not outputs:
            continue
        now = time.perf_counter()
        for seq_id, token_ids, _finish in outputs:
            if not token_ids:
                continue
            first_at.setdefault(seq_id, now)
            last_at[seq_id] = now
            counts[seq_id] = counts.get(seq_id, 0) + len(token_ids)
            tokens.setdefault(seq_id, []).extend(token_ids)
    torch.cuda.synchronize()
    wall = time.perf_counter() - started
    ttfts = [first_at[seq_id] - started for seq_id in sorted(first_at)]
    # 单 token 请求没有 inter-token 间隔，不参与 TPOT
    tpots = [
        (last_at[seq_id] - first_at[seq_id]) / (counts[seq_id] - 1)
        for seq_id in sorted(counts)
        if counts[seq_id] > 1
    ]
    ordered = [tokens[seq_id] for seq_id in sorted(tokens)]
    return wall, ttfts, tpots, hashlib.sha256(json.dumps(ordered).encode()).hexdigest()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="V3-A P0：GPU-only GDN 检查点复用基线")
    parser.add_argument("--model", default="~/huggingface/Qwen3.5-4B")
    parser.add_argument("--docs", type=int, default=6, help="互不相同的长文档数")
    parser.add_argument("--doc-blocks", type=int, default=8, help="每篇文档的完整块数")
    parser.add_argument("--interval", type=int, default=512, help="hybrid_state_cache_interval")
    parser.add_argument("--slots", type=int, default=2, help="hybrid_state_cache_slots（HBM 检查点份数）")
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--output-tokens", type=int, default=4)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--host-bytes", type=int, default=0, help="CPU 检查点层预算；0 关闭（默认基线）")
    parser.add_argument("--host-staging-slots", type=int, default=2)
    parser.add_argument("--max-num-seqs", type=int, default=2)
    parser.add_argument("--host-lookup", type=int, default=1, help="0 = 只 capture 不回填（B 臂）")
    parser.add_argument("--host-sync-restore", type=int, default=0, help="1 = 同步恢复对照（C 臂）")
    parser.add_argument("--kvcache-dtype", default="fp16", choices=("fp16", "fp8_per_token_head"))
    parser.add_argument("--quantization", default=None)
    parser.add_argument("--arm", default="D", help="结果里的臂标签，仅作记录")
    parser.add_argument("--warmup", type=int, default=1, help="不计入统计的完整重放次数")
    parser.add_argument("--repeats", type=int, default=1, help="计入统计的完整重放次数")
    parser.add_argument("--seed", type=int, default=0, help="只决定 token 取值，不改变复用结构")
    parser.add_argument("--json", default=".pi/work/v3a-p0-gpu-only-baseline.json")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    from myvllm import LLM, SamplingParams

    documents, revisits = build_prompts(
        docs=args.docs,
        doc_blocks=args.doc_blocks,
        block_size=args.block_size,
        seed=args.seed,
    )
    prompt_tokens = args.doc_blocks * args.block_size
    # FP8 KV 只有 triton paged kernel 支持；这是 Config 的静态能力矩阵，不在这里兜底。
    attention_backend = "flash_attn" if args.kvcache_dtype == "fp16" else "triton"
    llm = LLM(
        str(Path(args.model).expanduser()),
        enforce_eager=True,
        tensor_parallel_size=1,
        enable_prefix_cache=True,
        attention_backend=attention_backend,
        kvcache_dtype=args.kvcache_dtype,
        quantization=args.quantization,
        kvcache_block_size=args.block_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=prompt_tokens + args.block_size + args.output_tokens + 64,
        max_num_batched_tokens=max(args.interval, 1024),
        max_num_seqs=args.max_num_seqs,
        hybrid_state_cache_slots=args.slots,
        hybrid_state_cache_interval=args.interval,
        hybrid_state_host_bytes=args.host_bytes,
        hybrid_state_host_staging_slots=args.host_staging_slots,
        hybrid_state_host_lookup=bool(args.host_lookup),
        hybrid_state_host_sync_restore=bool(args.host_sync_restore),
    )
    params = SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=args.output_tokens)
    index = llm.scheduler.hybrid_state_index
    assert index is not None, "模型不含 linear_attention，这份 baseline 无意义"
    host_index = llm.scheduler.hybrid_host_index

    def replay() -> dict:
        """跑一遍完整 seed→revisit，返回本次的各相统计与墙钟。

        每次重放前清空前缀缓存与两层目录，否则第二次的 seed 会命中第一次的内容，
        「冷种子 + 热回访」这个 workload 就不成立了。
        """
        llm.scheduler.block_manager.reset_prefix_cache()
        result = {}
        for name, prompts in (("seed", documents), ("revisit", revisits)):
            before = asdict(index.stats)
            host_before = asdict(host_index.stats) if host_index is not None else {}
            elapsed, ttfts, tpots, fingerprint = drive(llm, prompts, params)
            after = asdict(index.stats)
            host_after = asdict(host_index.stats) if host_index is not None else {}
            result[name] = {
                "requests": len(prompts),
                "prompt_tokens": len(prompts[0]),
                "wall_s": elapsed,
                "ttft_s": ttfts,
                "tpot_s": tpots,
                "delta": {key: after[key] - before[key] for key in after},
                "host_delta": {key: host_after[key] - host_before[key] for key in host_after},
                # 前缀复用必须是纯粹的性能优化：同一条 trace 换任何一档配置，贪心输出
                # 都必须逐 token 相同。指纹让两次运行可以直接对拍。
                "output_sha256": fingerprint,
            }
        return result

    # warmup 不计入：首次遇到的 GEMM 形状要跑 autotune，会整段落进第一次计时里。
    for _ in range(args.warmup):
        replay()
    replays = [replay() for _ in range(args.repeats)]
    phases = replays[-1]
    for name in ("seed", "revisit"):
        walls = sorted(replay[name]["wall_s"] for replay in replays)
        phases[name]["wall_s_median"] = statistics.median(walls)
        phases[name]["wall_s_min"] = walls[0]
        phases[name]["wall_s_max"] = walls[-1]
        phases[name]["wall_s_samples"] = walls
        fingerprints = {replay[name]["output_sha256"] for replay in replays}
        assert len(fingerprints) == 1, f"{name} 阶段跨重放输出不一致：{fingerprints}"
        # 逐请求延迟跨重放**汇总**再取分位：单次重放只有 docs 条样本，分位数没有意义。
        ttfts = [value for replay in replays for value in replay[name]["ttft_s"]]
        tpots = [value for replay in replays for value in replay[name]["tpot_s"]]
        phases[name]["ttft_samples"] = len(ttfts)
        phases[name]["ttft_median_s"] = statistics.median(ttfts) if ttfts else None
        phases[name]["ttft_p95_s"] = _percentile(ttfts, 0.95) if ttfts else None
        phases[name]["ttft_max_s"] = max(ttfts) if ttfts else None
        phases[name]["tpot_samples"] = len(tpots)
        phases[name]["tpot_median_s"] = statistics.median(tpots) if tpots else None
        phases[name]["tpot_p95_s"] = _percentile(tpots, 0.95) if tpots else None

    capacity = {
        "kv_blocks": llm.config.num_kvcache_blocks,
        "kvcache_block_size": llm.config.kvcache_block_size,
        "hybrid_state_cache_slots": llm.config.hybrid_state_cache_slots,
        "hybrid_state_cache_interval": llm.config.hybrid_state_cache_interval,
        "host_checkpoints": 0 if host_index is None else host_index.capacity,
        "max_num_batched_tokens": llm.config.max_num_batched_tokens,
    }
    revisit = phases["revisit"]["delta"]
    per_checkpoint = hybrid_state_bytes(llm.config.hf_config, 1)
    revisit_host = phases["revisit"]["host_delta"]
    payload = {
        "kind": "v3a_checkpoint_reuse_trace",
        "arm": args.arm,
        # D2H/H2D 的字节数就是份数乘以单份大小：一份检查点的字节数与它覆盖多少
        # token 无关，所以这里不需要另外埋点计量。
        "per_checkpoint_bytes": per_checkpoint,
        "revisit_d2h_bytes": revisit_host.get("published", 0) * per_checkpoint,
        "revisit_h2d_bytes": revisit_host.get("completed", 0) * per_checkpoint,
        "capacity": capacity,
        "phases": phases,
        "block_manager": asdict(llm.scheduler.block_manager.stats),
        # 回访阶段真正被稀疏保留吃掉的那一部分——V3-A 想回收的就是它。
        "revisit_clamped_blocks": revisit["clamped_blocks"],
        "revisit_reused_blocks": revisit["reused_blocks"],
        "revisit_kv_hit_requests": revisit["lookups_with_kv_prefix"],
    }
    config = {
        "model": str(Path(args.model).expanduser()),
        "docs": args.docs,
        "doc_blocks": args.doc_blocks,
        "block_size": args.block_size,
        "interval": args.interval,
        "slots": args.slots,
        "output_tokens": args.output_tokens,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "seed": args.seed,
        "max_num_seqs": args.max_num_seqs,
        "arm": args.arm,
        "host_lookup": bool(args.host_lookup),
        "host_sync_restore": bool(args.host_sync_restore),
        "kvcache_dtype": args.kvcache_dtype,
        "quantization": args.quantization,
        "hybrid_state_host_bytes": llm.config.hybrid_state_host_bytes,
        "hybrid_state_host_staging_slots": llm.config.hybrid_state_host_staging_slots,
        "seed_prompt_fingerprint": fingerprint(documents),
        "revisit_prompt_fingerprint": fingerprint(revisits),
    }
    result_path, manifest_path = write_result_document(
        args.json,
        payload,
        config=config,
        dataset_fingerprint=config["revisit_prompt_fingerprint"],
        warmup=args.warmup,
        repeats=args.repeats,
    )
    print(json.dumps(payload, indent=2, sort_keys=True))
    print(f"\n结果 {result_path}\nmanifest {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
