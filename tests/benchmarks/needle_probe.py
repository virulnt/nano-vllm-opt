"""长上下文 passkey needle 探针：合成长文本埋多 token 密钥，generate 取回判分。

只测 decode 期 INT8 KV 回读——fresh prefill 走 raw FP16，故密钥用多 token（10 位数），
令 exact-match 依赖 decode 逐步回读量化 KV。纯函数（构造/抽取/判分）与 IO（op_needle）分层。
"""
import json
import os
import random
import re
import sys

# 中性重复填充句；不含数字，避免污染 extract_passkey。
FILLER = (
    "The grass was green and the sky was clear as the travelers walked on."
)
QUESTION = "\nWhat is the passkey? The passkey is"
PASSKEY_DIGITS = 10


def build_passkey_prompt(
    tokenizer,
    context_tokens: int,
    depth_frac: float,
    passkey: str,
    filler: str = FILLER,
    question: str = QUESTION,
) -> str:
    """把上下文垫到约 context_tokens，在 depth_frac 处埋密钥，末尾追加提问。

    长度按 filler 句粒度对齐（tokenization 非可加，不追求逐 token 精确）。
    """
    needle = f"The passkey is {passkey}. Remember it."
    fixed = len(tokenizer.encode(needle)) + len(tokenizer.encode(question))
    filler_len = max(1, len(tokenizer.encode(filler)))
    n_filler = max(0, (context_tokens - fixed) // filler_len)
    n_before = int(round(depth_frac * n_filler))
    n_after = n_filler - n_before
    parts = [filler] * n_before + [needle] + [filler] * n_after
    return " ".join(parts) + question


def extract_passkey(text: str) -> str | None:
    """返回首个连续数字串；无数字返回 None。"""
    m = re.search(r"\d+", text)
    return m.group(0) if m else None


def score_retrieval(generated: str, passkey: str) -> bool:
    """exact-match：抽出的首个数字串等于密钥才算命中。"""
    return extract_passkey(generated) == passkey


DEPTHS = [0.1, 0.5, 0.9]
SAMPLES = 5


def aggregate_grid(results: dict) -> dict:
    """各配置 cells 并成准确率、``"oom"`` 或 ``"error"`` 的网格。

    只有 CUDA 的专用 OOM 异常才是容量失败。历史或外部结果中的其他非成功状态必须
    保持为 error，不能在聚合展示时改写成 OOM。
    """
    grid = {}
    for label, res in results.items():
        cells = {}
        for cell in res["cells"]:
            status = cell["status"]
            if status == "ok":
                result = cell["accuracy"]
            elif status.startswith("oom:OutOfMemoryError("):
                result = "oom"
            else:
                result = "error"
            cells[(cell["length"], cell["depth"])] = result
        grid[label] = cells
    return grid


def op_needle(req) -> dict:
    """单个 (配置, 长度) 一 LLM：按该长度精确配额显存，扫 depth 取回判分。

    12GB 卡上 fp16 权重就占 8GB，KV 池由 warmup 峰值后的余量决定；warmup 的
    seq_len=min(max_num_batched_tokens, max_model_len)（见 model_runner.warmup_model）。
    故必须把 max_model_len / max_num_batched_tokens 按本长度配额——若按最长长度配额，
    fp16 的 warmup 峰值会吃光 KV 池，使其在任何长度都无法调度（掩盖真实交叉点）。
    只有构建或调度的真实 CUDA OOM 才让本长度各 depth 记 oom；其他异常直接
    终止 worker，保留 traceback 以便修复后重跑，绝不伪装成容量结论。
    """
    import torch
    from transformers import AutoTokenizer
    from myvllm import LLM, SamplingParams

    cfg = req.config
    length = cfg["length"]
    depths = cfg.get("depths", DEPTHS)
    samples = cfg.get("samples", SAMPLES)
    max_len = length + 64  # 覆盖 ~length 的 prompt 加 16 token 生成与余量

    tokenizer = AutoTokenizer.from_pretrained(req.model_path)
    try:
        llm = LLM(
            req.model_path, enforce_eager=True, tensor_parallel_size=1,
            quantization=req.quantization, kvcache_dtype=req.kvcache_dtype,
            gpu_memory_utilization=0.9, max_model_len=max_len,
            max_num_batched_tokens=max_len,
            # 阶段四驱逐评测经此注入 kv_eviction_* 旋钮；默认空不改变旧行为
            **cfg.get("engine_kwargs", {}),
        )
    except torch.cuda.OutOfMemoryError as e:
        # 构建即失败（权重 + 本长度 warmup 峰值后 KV 池 ≤0 块）：本长度全 depth 记 oom。
        return {"cells": [
            {"length": length, "depth": d, "accuracy": None,
             "status": f"oom:{e!r}"[:200]}
            for d in depths
        ]}

    sp = SamplingParams(temperature=0.0, max_tokens=16)
    rng = random.Random(0)
    cells = []
    for d in depths:
        keys = [
            "".join(str(rng.randint(0, 9)) for _ in range(PASSKEY_DIGITS))
            for _ in range(samples)
        ]
        prompts = [build_passkey_prompt(tokenizer, length, d, k) for k in keys]
        try:
            outs = llm.generate(prompts, sp, use_tqdm=False)
            hits = sum(score_retrieval(o["text"], k) for o, k in zip(outs, keys))
            cells.append({"length": length, "depth": d,
                          "accuracy": hits / samples, "status": "ok"})
        except torch.cuda.OutOfMemoryError as e:
            cells.append({"length": length, "depth": d, "accuracy": None,
                          "status": f"oom:{e!r}"[:200]})
    return {"cells": cells}


def main() -> int:
    """父进程：四配置 × 各长度各起一子进程（一进程一 LLM），聚合网格并打印 JSON。"""
    import argparse
    import tempfile
    from tests.benchmarks.baselines import LENGTHS, build_configs
    from tests.benchmarks.subprocess_quant import WorkerRequest, run_worker

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fp", required=True)
    p.add_argument("--w8a8", required=True)
    p.add_argument("--samples", type=int, default=SAMPLES)
    p.add_argument("--lengths", default=None, help="逗号分隔长度，默认 2K…32K")
    p.add_argument("--labels", default=None, help="逗号分隔的基线标签子集")
    args = p.parse_args()

    lengths = [int(x) for x in args.lengths.split(",")] if args.lengths else LENGTHS
    configs = build_configs(
        args.fp, args.w8a8, args.labels.split(",") if args.labels else None
    )
    # 每 (label) 累积各长度子进程返回的 cells，供 aggregate_grid 与原始 status 观测。
    results = {b.label: {"cells": []} for b in configs}
    with tempfile.TemporaryDirectory() as droot:
        for baseline in configs:
            for length in lengths:
                cfg = {"length": length, "depths": DEPTHS, "samples": args.samples}
                req = WorkerRequest(
                    "needle", baseline.model_path, baseline.quantization, cfg,
                    kvcache_dtype=baseline.kvcache_dtype,
                )
                res = run_worker(
                    req, os.path.join(droot, f"{baseline.label}-{length}")
                )
                results[baseline.label]["cells"].extend(res["cells"])
                print(f"# {baseline.code} {baseline.label} @{length}: "
                      f"{[c['status'][:24] for c in res['cells']]}", flush=True)
    grid = aggregate_grid(results)
    printable = {lbl: {f"{L}x{d}": v for (L, d), v in cells.items()}
                 for lbl, cells in grid.items()}
    print("NEEDLE_JSON " + json.dumps(printable, ensure_ascii=False))
    # 原始 cells（含 status repr）单独打印，避免广 catch 把真实错误藏进 "oom"。
    print("NEEDLE_RAW " + json.dumps(results, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    raise SystemExit(main())
