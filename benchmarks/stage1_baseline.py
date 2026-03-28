"""Stage 1 baseline：fp16 vs int8 vs w4a16 的 PPL + batch=1 decode 延迟/吞吐 + 权重显存。

nano-vllm 每进程只能建一个 LLM（全局 process group / 固定 shm 名），故本脚本
以"每配置一个子进程"的方式跑，父进程汇总并写 docs/superpowers/results/stage1-baseline.md。

用法：python -m benchmarks.stage1_baseline
"""
import os
import sys
import json
import subprocess

# 三配置：(名称, 模型路径, quantization)
FP16_MODEL = os.path.expanduser("~/huggingface/Qwen3-4B")
W4A16_MODEL = os.path.expanduser("~/huggingface/Qwen3-4B-gptq-w4a16")
CONFIGS = [
    ("fp16", FP16_MODEL, None),
    ("int8", FP16_MODEL, "int8"),
    ("w4a16", W4A16_MODEL, "w4a16"),
]

RESULT_PREFIX = "RESULT_JSON "
RESULTS_DOC = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "docs", "superpowers", "results", "stage1-baseline.md",
)


def _weight_bytes(model) -> int:
    """模型权重（参数 + buffer）总字节数，作为权重显存口径（不含 KV cache）。"""
    total = 0
    for p in model.parameters():
        total += p.numel() * p.element_size()
    for b in model.buffers():
        total += b.numel() * b.element_size()
    return total


def run_child():
    """子进程：单配置，产 PPL + 延迟 + 权重显存，打印一行 JSON。"""
    import torch
    from myvllm import LLM
    from transformers import AutoTokenizer
    from benchmarks.eval_harness import compute_ppl, bench_latency

    name = os.environ["EVAL_QUANT"]
    path = os.environ["EVAL_MODEL"]
    quantization = None if name == "fp16" else name

    tok = AutoTokenizer.from_pretrained(path)
    sample = os.path.join(os.path.dirname(__file__), "wikitext_sample.txt")
    text = open(sample, encoding="utf-8").read()

    # fp16 4B 权重 ~8GB，12GB 卡上默认 warmup（max_num_batched_tokens=16384）会撑爆，
    # 缩小 warmup batch 并提高利用率才能塞下（其 peak 因此与量化配置不完全可比）。
    extra = {}
    if name == "fp16":
        extra = dict(gpu_memory_utilization=0.95, max_num_batched_tokens=2048, max_model_len=2048)

    torch.cuda.reset_peak_memory_stats()
    llm = LLM(path, enforce_eager=True, tensor_parallel_size=1, quantization=quantization, **extra)

    weight_gb = _weight_bytes(llm.model_runner.model) / (1024 ** 3)
    ppl = compute_ppl(llm, tok, text)
    lat = bench_latency(llm, tok, "解释一下量子计算的基本原理", max_tokens=128, runs=3)
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

    result = {
        "quant": name,
        "ppl": ppl,
        "tok_s": lat["tok_s"],
        "total_ms": lat["total_ms"],
        "gen_tokens": lat["gen_tokens"],
        "weight_gb": weight_gb,
        "peak_gb": peak_gb,
    }
    print(RESULT_PREFIX + json.dumps(result))


def run_parent():
    """父进程：逐配置起子进程，汇总并写结果文档。"""
    rows = []
    for name, path, _q in CONFIGS:
        if not os.path.exists(path):
            print(f"[跳过] {name}: 模型路径不存在 {path}")
            continue
        print(f"[跑] {name} ({path}) ...")
        env = dict(os.environ, EVAL_QUANT=name, EVAL_MODEL=path, STAGE1_CHILD="1")
        proc = subprocess.run(
            [sys.executable, "-m", "benchmarks.stage1_baseline"],
            env=env, capture_output=True, text=True,
        )
        line = next(
            (l for l in proc.stdout.splitlines() if l.startswith(RESULT_PREFIX)), None
        )
        if line is None:
            print(f"[失败] {name}: 未拿到结果\n{proc.stdout[-800:]}\n{proc.stderr[-800:]}")
            continue
        r = json.loads(line[len(RESULT_PREFIX):])
        rows.append(r)
        print(f"  PPL={r['ppl']:.4f} tok/s={r['tok_s']:.1f} "
              f"weight={r['weight_gb']:.2f}GB peak={r['peak_gb']:.2f}GB")

    if rows:
        _write_doc(rows)
        print(f"\n已写结果：{RESULTS_DOC}")


def _write_doc(rows):
    fp16 = next((r for r in rows if r["quant"] == "fp16"), None)
    lines = [
        "# Stage 1 baseline：fp16 vs int8 vs w4a16",
        "",
        "- 硬件：RTX 4070 SUPER (Ada sm_89, 12GB)；base=Qwen3-4B；`enforce_eager=True`, tp=1。",
        "- PPL 口径：`benchmarks/wikitext_sample.txt`（短样本，绝对值仅供三配置相对比较）。",
        "- 延迟/吞吐口径：batch=1，`max_tokens=128` 贪心，取 3 次最快。",
        "- 权重显存：模型参数 + buffer 字节（不含 KV cache）；峰值含 KV cache。",
        "- w4a16：GPTQ(Marlin) checkpoint；int8：在线 W8A8。",
        "",
        "| 配置 | PPL | PPL 掉点 | decode tok/s | 权重显存 | 峰值显存 |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        dppl = ""
        if fp16 and r["quant"] != "fp16":
            dppl = f"+{r['ppl'] - fp16['ppl']:.3f}"
        elif r["quant"] == "fp16":
            dppl = "—"
        lines.append(
            f"| {r['quant']} | {r['ppl']:.4f} | {dppl} | {r['tok_s']:.1f} | "
            f"{r['weight_gb']:.2f} GB | {r['peak_gb']:.2f} GB |"
        )
    lines.append("")
    os.makedirs(os.path.dirname(RESULTS_DOC), exist_ok=True)
    with open(RESULTS_DOC, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    if os.environ.get("STAGE1_CHILD") == "1":
        run_child()
    else:
        run_parent()
