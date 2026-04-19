"""W8A8 端到端精度 delta：同一批 prompt 下 fp16 vs int8 的输出一致性。

引擎的 dist 进程组每进程只能初始化一次，故两个模式各起一个子进程跑；
父进程收集 token_ids 做对比。用 enforce_eager 排除 CUDA graph 变量。

运行:
    python benchmarks/quant_accuracy.py --model ~/huggingface/Qwen3-0.6B/
"""
import argparse
import json
import os
import subprocess
import sys

PROMPTS = [
    "The capital of France is",
    "Explain gravity in one sentence:",
    "def fibonacci(n):",
]


def worker(model_path, quantization):
    import torch
    from myvllm import LLM, SamplingParams

    q = None if quantization == "none" else quantization
    llm = LLM(model_path, enforce_eager=True, max_model_len=4096, quantization=q)
    # 极小温度逼近 greedy；同种子播种使 Gumbel 噪声在两轮一致，
    # 两轮 prompt/步数相同 → 分歧只来自量化，可确定性对比。
    sp = SamplingParams(temperature=0.01, max_tokens=32, ignore_eos=True)
    torch.manual_seed(0)
    outs = llm.generate(PROMPTS, sp, use_tqdm=False)
    result = {"token_ids": [o["token_ids"] for o in outs],
              "text": [o["text"] for o in outs]}
    print("RESULT_JSON:" + json.dumps(result))


def run_subprocess(model_path, quantization):
    proc = subprocess.run(
        [sys.executable, __file__, "--_worker", quantization, "--model", model_path],
        capture_output=True, text=True,
    )
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT_JSON:"):
            return json.loads(line[len("RESULT_JSON:"):])
    print(proc.stdout)
    print(proc.stderr, file=sys.stderr)
    raise RuntimeError(f"worker({quantization}) 未返回结果")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="~/huggingface/Qwen3-0.6B/")
    parser.add_argument("--_worker", choices=["none", "int8"], default=None,
                        help="内部用：单模式子进程")
    args = parser.parse_args()
    path = os.path.expanduser(args.model)

    if args._worker is not None:
        worker(path, args._worker)
        return

    print(">>> fp16 baseline")
    fp16 = run_subprocess(path, "none")
    for t in fp16["text"]:
        print("   ", repr(t[:80]))
    print(">>> int8 W8A8")
    int8 = run_subprocess(path, "int8")
    for t in int8["text"]:
        print("   ", repr(t[:80]))

    total = matched = 0
    for a, b in zip(fp16["token_ids"], int8["token_ids"]):
        n = min(len(a), len(b))
        total += n
        matched += sum(x == y for x, y in zip(a[:n], b[:n]))
    print(f"\ngreedy token 一致率: {matched}/{total} = {matched/total:.1%}")
    print("（<90% 说明动态量化精度不足，需上 SmoothQuant 兜底；仅记录，本期不实现）")


if __name__ == "__main__":
    main()
