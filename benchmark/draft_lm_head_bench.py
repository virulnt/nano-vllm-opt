"""RTX 5090 Draft LM Head microbenchmark (GEMM + quant producer + argmax).

This measures a synthetic projection, not MTP end-to-end speedup or acceptance.
Example: python -m benchmark.draft_lm_head_bench --batch-sizes 1 8 16
         python -m benchmark.draft_lm_head_bench --subset 16384 --batch-sizes 1 8 16
"""

import argparse
import json
import statistics

import torch

from myvllm.engine.draft_lm_head import DraftLMHead


def measure(head: DraftLMHead, hidden: torch.Tensor, repeats: int) -> float:
    for _ in range(3):
        head.argmax(hidden)
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        head.argmax(hidden)
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0)
    return statistics.median(samples)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vocab-size", type=int, default=248320)
    parser.add_argument("--hidden-size", type=int, default=4096)
    parser.add_argument("--subset", type=int, default=0, help="0=full vocabulary")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 16])
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
        raise RuntimeError("requires a CUDA SM89+ GPU")
    if args.vocab_size < 1 or args.hidden_size < 1 or args.repeats < 1:
        raise ValueError("vocab-size, hidden-size and repeats must be positive")
    if args.subset < 0 or args.subset > args.vocab_size:
        raise ValueError("subset must be in [0, vocab-size]")
    if any(m < 1 for m in args.batch_sizes):
        raise ValueError("batch sizes must be positive")
    torch.manual_seed(0)
    device = torch.device("cuda")
    weight = torch.randn(args.vocab_size, args.hidden_size, device=device, dtype=torch.bfloat16) * 0.02
    ids = torch.arange(args.subset, device=device, dtype=torch.int64) if args.subset else None
    heads = {
        dtype: DraftLMHead(weight, dtype=dtype, vocab_ids=ids)
        for dtype in ("bf16", "fp8")
    }
    results = []
    for m in args.batch_sizes:
        hidden = torch.randn(m, args.hidden_size, device=device, dtype=torch.bfloat16)
        us = {dtype: measure(head, hidden, args.repeats) for dtype, head in heads.items()}
        results.append({"batch": m, "latency_us": us, "speedup_fp8_vs_bf16": us["bf16"] / us["fp8"]})
    print(json.dumps({
        "gpu": torch.cuda.get_device_name(),
        "vocab_size": args.vocab_size,
        "hidden_size": args.hidden_size,
        "draft_vocab_size": args.subset or args.vocab_size,
        "repeats": args.repeats,
        "scope": "synthetic draft head forward + argmax; not MTP acceptance or throughput",
        "results": results,
    }, indent=2))


if __name__ == "__main__":
    main()
