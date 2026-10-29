"""MTP verify 的 FP8 GEMM：SM89、4B 真实投影形状，CUDA Graph 交错 A/B。"""

import argparse
import random
import statistics
from pathlib import Path

import torch

from benchmark.protocol import write_result_document
from operators.gemm.fp8 import dispatch

# GDN qkvz / b+a / out，attention q / k / v / out，MLP gate+up / down。
SHAPES = ((12288, 2560), (64, 2560), (2560, 4096), (8192, 2560), (1024, 2560),
          (18432, 2560), (2560, 9216))
CANDIDATES = {
    "trial_m16_k64": (16, 64, 64, 4, 1, 2),
    "trial_m16n32": (16, 32, 128, 4, 1, 1),
    "trial_m16n128": (16, 128, 128, 4, 1, 4),
    "trial_m16n128_k64": (16, 128, 64, 4, 1, 4),
    "trial_m32n128": (32, 128, 128, 4, 2, 2),
}


def capture(fn, inputs):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for value in inputs:
            fn(value)
    return graph


def timings(graphs, steps, rounds, rng, *, prepare_replay=None):
    samples = {name: [] for name in graphs}
    for graph in graphs.values():
        if prepare_replay is not None:
            prepare_replay()
        graph.replay()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    names = list(graphs)
    for _ in range(rounds):
        rng.shuffle(names)
        for name in names:
            if prepare_replay is not None:
                prepare_replay()
            start.record()
            graphs[name].replay()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) * 1000 / steps)
    return samples


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rows", nargs="+", type=int, default=[1, 3, 5, 10, 16, 17, 20, 32])
    p.add_argument("--steps", type=int, default=48)
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("--seed", type=int, default=17)
    args = p.parse_args()
    if torch.cuda.get_device_capability() != (8, 9):
        p.error("本地 SM89 sweep 不应直接用于其他架构")
    dispatch._TILES.update(CANDIDATES)
    rng = random.Random(args.seed)
    gen = torch.Generator(device="cuda").manual_seed(args.seed)
    cases = []
    config = vars(args) | {"out": str(args.out), "shape_nk": SHAPES, "candidates": CANDIDATES, "weight_copies": 4}
    for n, k in SHAPES:
        for m in args.rows:
            a = torch.randn(m, k, device="cuda", generator=gen).to(torch.float8_e4m3fn)
            b = [torch.randn(n, k, device="cuda", generator=gen).to(a.dtype) for _ in range(4)]
            sa = torch.rand(m, device="cuda", generator=gen) * 0.03 + 0.001
            sb = torch.rand(n, device="cuda", generator=gen) * 0.03 + 0.001
            ref = (a.float() @ b[0].float().T * sa[:, None] * sb).bfloat16()
            candidates = [(None, None), ("m16", 1), ("m32", 1), *((tile, 1) for tile in CANDIDATES)]
            if n <= 4096:
                candidates += [(tile, split) for tile in ("m16", "m32", "trial_m16n32") for split in (2, 4, 8)]
            graphs, failures, relative_l2 = {}, {}, {}
            for tile, split in candidates:
                name = f"{tile}/{split}" if tile else "auto"

                def call(weight, a=a, sa=sa, sb=sb, *, tile=tile, split=split):
                    return dispatch._fp8_gemm(a, weight, sa, sb, torch.bfloat16, tile, version="sm80", splits=split)

                try:
                    first = call(b[0])
                    error = (first.float() - ref.float()).norm() / ref.float().norm()
                    relative_l2[name] = error.item()
                    # FP8 Tensor Core 的内部累加误差在接近零的长 K 输出会被逐点相对误差放大。
                    assert error.item() < 0.003, f"FP8 relative L2 = {error.item()}"
                    graph = capture(call, (b[i % len(b)] for i in range(args.steps)))
                    for _ in range(2):
                        graph.replay()
                    torch.cuda.synchronize()
                    torch.testing.assert_close(call(b[0]), first, rtol=0, atol=0)
                    graphs[name] = graph
                except (RuntimeError, ValueError, AssertionError) as exc:
                    failures[name] = str(exc)
                    # 保留长 K baseline 未通过门限的格；其他候选仍测，不生成该格的加速比。
            samples = timings(graphs, args.steps, args.rounds, rng)
            row = {"m": m, "n": n, "k": k, "samples_us": samples, "failures": failures, "relative_l2": relative_l2}
            cases.append(row)
            med = {name: statistics.median(vals) for name, vals in samples.items()}
            best = min(med, key=med.get) if med else None
            print((m, n, k), f"auto={med.get('auto')} us; best={best} {med.get(best)} us; {len(failures)} failures",
                  flush=True)
            write_result_document(args.out, cases, config=config, warmup=2, repeats=args.rounds)


if __name__ == "__main__":
    main()
