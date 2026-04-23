"""三配置性能列：fp16 / W8A8+fp16KV / W8A8+INT8KV 的 KV 池容量、峰值显存与吞吐。

引擎每进程只能建一个 LLM，故三配置各起一子进程（同 quant_accuracy.py 的隔离方式）。
固定工作负载（batch × 输入 × 输出）下测 decode 吞吐；KV 池容量取 config.num_kvcache_blocks
× block_size（直接反映 INT8 KV 相对 fp16 的容量翻倍）。TTFT/TPOT 未在本轮单独埋点，
留作后续；此处只报可干净测得的容量、峰值显存与吞吐，不臆造。
"""
import argparse
import json
import os
import subprocess
import sys

# 固定工作负载：适配 12GB 卡在 max_model_len=4096 下三配置都能建起。
NUM_SEQS = 16
INPUT_LEN = 512
OUTPUT_LEN = 128
MAX_MODEL_LEN = 4096


def worker(
    model_path: str, quantization: str | None, kvcache_dtype: str,
    enforce_eager: bool = True,
) -> None:
    """子进程：建 LLM、跑固定负载、打印 PERF_JSON。"""
    import time
    from random import randint, seed

    import torch
    from myvllm import LLM, SamplingParams

    seed(0)
    torch.cuda.reset_peak_memory_stats()
    q = None if quantization in (None, "none") else quantization
    llm = LLM(
        model_path, enforce_eager=enforce_eager, tensor_parallel_size=1,
        quantization=q, kvcache_dtype=kvcache_dtype,
        gpu_memory_utilization=0.9, max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=MAX_MODEL_LEN,
    )
    block_size = llm.config.kvcache_block_size
    kv_blocks = llm.config.num_kvcache_blocks
    # 注意：这是建好后的总占用（权重 + 已按 util 填满的 KV 池），非权重本身；
    # 三配置会被 util 顶到近似常数，权重差异体现在 kv_blocks 而非此值。
    total_mem_after_build_gb = torch.cuda.memory_allocated() / 1e9

    prompt_token_ids = [
        [randint(0, 10000) for _ in range(INPUT_LEN)] for _ in range(NUM_SEQS)
    ]
    sp = [
        SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=OUTPUT_LEN)
        for _ in range(NUM_SEQS)
    ]
    llm.generate([[0, 1, 2]], [SamplingParams(temperature=0.0, max_tokens=1)],
                 use_tqdm=False)  # warmup，排除首次编译
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    llm.generate(prompt_token_ids, sp, use_tqdm=False)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    decode_tokens = NUM_SEQS * OUTPUT_LEN
    result = {
        "kv_blocks": kv_blocks,
        "kv_tokens_capacity": kv_blocks * block_size,
        "total_mem_after_build_gb": round(total_mem_after_build_gb, 3),
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
        # 端到端输出吞吐：输出 token 数 / 整段 generate 墙钟（含 prefill），非纯 decode。
        "e2e_output_tok_s": round(decode_tokens / dt, 1),
        "enforce_eager": enforce_eager,
        "workload": {"num_seqs": NUM_SEQS, "input_len": INPUT_LEN,
                     "output_len": OUTPUT_LEN},
    }
    print("PERF_JSON:" + json.dumps(result, ensure_ascii=False))


def run_subprocess(
    model_path: str, quantization: str | None, kvcache_dtype: str,
    enforce_eager: bool,
) -> dict:
    """父进程：spawn 一子进程，解析其 PERF_JSON。"""
    proc = subprocess.run(
        [sys.executable, __file__, "--_worker",
         "--model", model_path,
         "--quantization", str(quantization),
         "--kvcache-dtype", kvcache_dtype,
         "--enforce-eager", "1" if enforce_eager else "0"],
        capture_output=True, text=True,
    )
    for line in proc.stdout.splitlines():
        if line.startswith("PERF_JSON:"):
            return json.loads(line[len("PERF_JSON:"):])
    raise RuntimeError(
        f"perf worker 失败 rc={proc.returncode}\n--- STDOUT ---\n{proc.stdout}\n"
        f"--- STDERR ---\n{proc.stderr}"
    )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--fp", help="fp16 基线模型路径")
    p.add_argument("--w8a8", help="compressed-tensors W8A8 产物路径")
    p.add_argument("--model")
    p.add_argument("--quantization")
    p.add_argument("--kvcache-dtype", default="fp16")
    p.add_argument("--enforce-eager", default="1",
                   help="1=eager（默认）；0=启用 CUDA graph 捕获")
    args = p.parse_args()

    if args._worker:
        quant = None if args.quantization in ("None", "none") else args.quantization
        worker(args.model, quant, args.kvcache_dtype, args.enforce_eager == "1")
        return 0

    enforce_eager = args.enforce_eager == "1"
    configs = [
        ("fp16", args.fp, None, "fp16"),
        ("w8a8_fp16kv", args.w8a8, "w8a8", "fp16"),
        ("w8a8_int8kv", args.w8a8, "w8a8", "int8"),
    ]
    matrix = {}
    for label, path, quant, kv in configs:
        matrix[label] = run_subprocess(path, quant, kv, enforce_eager)
    print("PERF_MATRIX " + json.dumps(matrix, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    raise SystemExit(main())
