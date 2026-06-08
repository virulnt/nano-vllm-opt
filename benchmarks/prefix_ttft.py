"""阶段三冷/热首字延迟基准：同引擎串行两问同一文档，量化前缀命中的 TTFT 收益。

测法（spec `2026-07-25-stage3-prefix-reuse-convergence.md` 第三节 T3）：直接驱动
llm_engine 的请求加入 + step 循环（`benchmarks/steploop.py`），对每序列记录
「加入 → 首个输出 token」墙钟为首字延迟，命中 token 数在 `block_manager.allocate`
的分配瞬间抓取。零引擎改动；不用 `generate(max_tokens=1)` 整批墙钟近似——
它读不到逐序列时间戳与命中数。

冷/热构造：doc 为 seed(0) 随机 token；首问 doc+q1（冷），次问 doc+q2
（热，q2 ≠ q1，证明命中的是文档前缀而非整条 prompt 复用）。理论命中块数 =
doc_len // block_size（只有完整落在 doc 内的块可命中；含 q1 与生成 token 的
尾块与次问不同，命不中）。实际命中不足理论值时该格标注退化（块池回收）。

W8A8 的 int8 GEMM 挂 Triton autotune（key 含 M）：冷问 M = prompt_len、
热问 M = prompt_len − 命中 token 数、decode M = 1，三个 M 都必须预热，否则
首字延迟里裹着约两秒的配置扫描（详见 `steploop.warmup_shapes`）。

一进程一 LLM，每格单起子进程走既有 `subprocess_quant` 协议；构建或调度失败
按 OOM 记录原始断言 repr，不崩整轮。

运行：
    .venv/bin/python -m benchmarks.prefix_ttft --fp ~/huggingface/Qwen3-4B \
        --w8a8 ~/huggingface/w8a8-community/llmc-a0.8
"""
import argparse
import json
import os
import sys
import tempfile

# 单格负载：batch=1 的文档问答两连问。输出 32 token 让 TPOT 有样本又不拖长格。
DECODE_TOKENS = 32
# 次问与首问不同的问句长度（token 数）。
QUESTION_LEN = 16
# 提示词余量：doc 取 length − PROMPT_MARGIN，保证 doc+问句+生成不越 max_model_len。
PROMPT_MARGIN = 64
_OOM_ERRORS = (RuntimeError, AssertionError, MemoryError)
# 默认矩阵长度轴（spec：{4K, 8K, 16K}）。
LENGTHS = [4096, 8192, 16384]


def op_prefix_ttft(req) -> dict:
    """子进程：按本格长度精确配额建 LLM，先冷问后热问各测一次 TTFT。"""
    from random import randint, seed

    import torch

    from myvllm import LLM, SamplingParams
    from benchmarks.kv_budget import budget_cell, probe_kv_budget
    from benchmarks.steploop import run_with_latency, warmup_shapes

    cfg = req.config
    length = cfg["length"]
    decode_tokens = cfg.get("decode_tokens", DECODE_TOKENS)
    enforce_eager = cfg.get("enforce_eager", True)
    max_len = length + PROMPT_MARGIN
    oom_errors = (torch.cuda.OutOfMemoryError,) + _OOM_ERRORS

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
    doc_len = length - PROMPT_MARGIN
    prompt_len = doc_len + QUESTION_LEN
    theory_hit_blocks = doc_len // block_size
    hot_m = prompt_len - theory_hit_blocks * block_size

    seed(0)
    doc = [randint(0, 10000) for _ in range(doc_len)]
    q1 = [randint(20000, 30000) for _ in range(QUESTION_LEN)]
    q2 = [randint(40000, 50000) for _ in range(QUESTION_LEN)]

    def factory(n):
        return SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=n)

    try:
        # 预热冷问 M 与 decode M=1；再单独预热热问的 M（命中后剩余 token 数）。
        warmup_shapes(llm, factory, prompt_len, 1)
        if hot_m >= 1:
            llm.generate([[7] * hot_m], [factory(2)], use_tqdm=False)
        torch.cuda.synchronize()
        cold = run_with_latency(llm, [doc + q1], [factory(decode_tokens)])
        torch.cuda.synchronize()
        hot = run_with_latency(llm, [doc + q2], [factory(decode_tokens)])
        torch.cuda.synchronize()
    except oom_errors as e:
        return {"length": length, "status": f"oom:{e!r}"[:300],
                "kv_blocks": llm.config.num_kvcache_blocks}

    cold_seq, hot_seq = cold.seqs[0], hot.seqs[0]
    hit_tokens = hot_seq.num_cached_tokens
    return {
        "length": length,
        "status": "ok",
        "enforce_eager": enforce_eager,
        "prompt_len": prompt_len,
        "doc_len": doc_len,
        "block_size": block_size,
        "kv_blocks": llm.config.num_kvcache_blocks,
        **budget_cell(llm, budget_probe),
        "ttft_cold_s": cold_seq.ttft_s,
        "ttft_hot_s": hot_seq.ttft_s,
        "cached_tokens_cold": cold_seq.num_cached_tokens,
        "cached_tokens_hot": hit_tokens,
        "hit_blocks": hit_tokens // block_size,
        "theory_hit_blocks": theory_hit_blocks,
        "skipped_prefill_tokens": hit_tokens,
        "warm_ratio": (cold_seq.ttft_s / hot_seq.ttft_s
                       if cold_seq.ttft_s and hot_seq.ttft_s else None),
        "tpot_steady_mean_s": hot_seq.tpot_steady_mean_s,
    }


def format_table(matrix: dict, lengths: list[int]) -> str:
    """渲染 spec 要求的冷/热表；OOM 与命中退化格如实标注，不留空。"""
    lines = [
        "| 配置 | 长度 | 冷 TTFT (ms) | 热 TTFT (ms) | 命中块数（实/理） "
        "| 跳过的预填充 token | 热身比（冷÷热） |",
        "|---|---|--:|--:|:--:|--:|--:|",
    ]
    for label, cells in matrix.items():
        for length in lengths:
            cell = cells.get(str(length)) or cells.get(length)
            name = f"{length // 1024}K"
            if cell is None:
                lines.append(f"| {label} | {name} | — | — | — | — | — |")
                continue
            if cell.get("status") != "ok":
                lines.append(f"| {label} | {name} | OOM | OOM | — | — | — |")
                continue
            hit, theory = cell["hit_blocks"], cell["theory_hit_blocks"]
            hit_note = f"{hit}/{theory}"
            if hit < theory:
                hit_note += "（退化：块池回收）"
            lines.append(
                f"| {label} | {name} "
                f"| {cell['ttft_cold_s'] * 1000:.1f} "
                f"| {cell['ttft_hot_s'] * 1000:.1f} "
                f"| {hit_note} "
                f"| {cell['skipped_prefill_tokens']:,} "
                f"| {cell['warm_ratio']:.1f}× |"
            )
    return "\n".join(lines)


def main() -> int:
    from benchmarks.baselines import build_configs
    from benchmarks.subprocess_quant import WorkerRequest, run_worker

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fp", required=True, help="原精度基线模型路径")
    p.add_argument("--w8a8", required=True, help="compressed-tensors W8A8 产物路径")
    p.add_argument("--lengths", default=None,
                   help="逗号分隔的文档长度，默认 4K/8K/16K")
    p.add_argument("--labels", default=None, help="逗号分隔的基线标签子集")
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
                    "length": length,
                    "decode_tokens": args.decode_tokens,
                    "enforce_eager": args.enforce_eager == "1",
                }
                req = WorkerRequest(
                    "prefix_ttft", baseline.model_path, baseline.quantization, cfg,
                    kvcache_dtype=baseline.kvcache_dtype,
                )
                cells[length] = run_worker(
                    req, os.path.join(droot, f"{baseline.label}-{length}")
                )
                print(f"# {baseline.code} {baseline.label} @{length}: "
                      f"{cells[length].get('status')}", flush=True)
            matrix[baseline.label] = cells
    print("PREFIX_TTFT_RAW " + json.dumps(matrix, ensure_ascii=False))
    print(format_table(matrix, lengths))
    return 0


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    raise SystemExit(main())
