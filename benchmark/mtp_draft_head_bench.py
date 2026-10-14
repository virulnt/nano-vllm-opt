"""同 BF16 权重及输入下，draft head 的 Torch vs CuTe MMA + tile argmax。"""

import argparse
import random
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F

from benchmark.mtp_gemm_sm89_bench import capture, timings
from benchmark.protocol import write_result_document
from operators.gemm.bf16.cute import bf16_draft_argmax


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--vocab", nargs="+", type=int, default=[16384, 248320])
    p.add_argument("--batches", nargs="+", type=int, default=[1, 4])
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--rounds", type=int, default=9)
    p.add_argument("--seed", type=int, default=17)
    args = p.parse_args()
    k = 2560
    rng = random.Random(args.seed)
    gen = torch.Generator(device="cuda").manual_seed(args.seed)
    rows = []
    config = vars(args) | {"out": str(args.out), "k": k, "weights": "seeded_synthetic_bf16"}
    for vocab in args.vocab:
        weight = torch.randn(vocab, k, device="cuda", dtype=torch.bfloat16, generator=gen)
        for b in args.batches:
            hidden = [torch.randn(b, k, device="cuda", dtype=weight.dtype, generator=gen) for _ in range(8)]
            paths = {"torch": lambda x, w=weight: F.linear(x, w).argmax(dim=-1),
                     "cute": lambda x, w=weight: bf16_draft_argmax(x, w)}
            graphs = {}
            for name, fn in paths.items():
                fn(hidden[0])
                graphs[name] = capture(fn, (hidden[i % len(hidden)] for i in range(args.steps)))
            matches = sum((paths["torch"](x) == paths["cute"](x)).sum().item() for x in hidden)
            samples = timings(graphs, args.steps, args.rounds, rng)
            med = {name: statistics.median(vals) for name, vals in samples.items()}
            rows.append({"vocab": vocab, "batch": b, "matches": matches, "total_ids": 8 * b,
                         "samples_us": samples, "median_us": med})
            print(vocab, b, med, f"matched {matches}/{8 * b}", flush=True)
            write_result_document(args.out, rows, config=config, warmup=1, repeats=args.rounds)


if __name__ == "__main__":
    main()
