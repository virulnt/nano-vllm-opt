"""端到端吞吐 benchmark

分别以两个 decode attention 后端跑同一负载，对比整机 TPS：
    python benchmark_tps.py --backend flash_attn
    python benchmark_tps.py --backend triton

注：dist 进程组端口限制，同一进程只能起一个 LLM 实例，
因此两个后端需分两次进程运行。
"""
import argparse
import os
import time
from random import randint, seed

from myvllm import LLM, SamplingParams


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["flash_attn", "triton"], default="flash_attn")
    parser.add_argument("--model", default="~/huggingface/Qwen3-0.6B/")
    parser.add_argument("--num-seqs", type=int, default=128)
    parser.add_argument("--max-input-len", type=int, default=512)
    parser.add_argument("--max-output-len", type=int, default=512)
    args = parser.parse_args()

    seed(0)  # 两次运行负载完全一致
    path = os.path.expanduser(args.model)
    llm = LLM(path, enforce_eager=False, max_model_len=4096,
              attention_backend=args.backend)

    prompt_token_ids = [
        [randint(0, 10000) for _ in range(randint(100, args.max_input_len))]
        for _ in range(args.num_seqs)
    ]
    sampling_params = [
        SamplingParams(temperature=0.6, ignore_eos=True,
                       max_tokens=randint(100, args.max_output_len))
        for _ in range(args.num_seqs)
    ]

    llm.generate(["Benchmark: "], SamplingParams())  # 预热（含 kernel JIT 编译）
    t = time.time()
    llm.generate(prompt_token_ids, sampling_params, use_tqdm=False)
    t = time.time() - t
    total_tokens = sum(sp.max_tokens for sp in sampling_params)
    print(f"[{args.backend}] Total: {total_tokens}tok, Time: {t:.2f}s, "
          f"Throughput: {total_tokens / t:.2f}tok/s")


if __name__ == "__main__":
    main()
