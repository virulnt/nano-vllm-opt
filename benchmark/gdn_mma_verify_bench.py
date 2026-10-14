"""BF16 GDN verify：CuTe warp MMA raw 与当前 CUDA gated-norm / CuTe 单步 raw 对照。"""

import argparse
import random
import statistics
from functools import partial
from pathlib import Path

import torch

from benchmark.mtp_gemm_sm89_bench import capture, timings
from benchmark.protocol import write_result_document
from operators.recurrent.gdn.cuda import gdn_decode_core_gated_norm_multi_packed
from operators.recurrent.gdn.cute import gdn_decode_core_mma_multi_packed, gdn_decode_core_packed
from operators.recurrent.gdn.cute.mma_epilogue import gated_norm

_SLOT_GROUPS = 4


def run_case(lengths, rand, graph_steps, rounds, rng):
    batch, rows, steps = len(lengths), sum(lengths), max(lengths)
    qkv, ba, z = rand(rows, 8192), rand(rows, 64), rand(rows, 32, 128)
    a_log, bias, norm = rand(32, dtype=torch.float32), rand(32), rand(128)
    # 每次轮换槽组；T>1 的初始槽独立保存，避免重复 replay 改变初态。
    start = batch * steps * _SLOT_GROUPS
    pool = rand(start + _SLOT_GROUPS * batch, 32, 128, 128) * 0.1
    writes = torch.arange(start, device="cuda").view(_SLOT_GROUPS, batch, steps)
    slots = torch.arange(start, start + _SLOT_GROUPS * batch, device="cuda").view(_SLOT_GROUPS, batch)
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], device="cuda")
    raw, gated = torch.empty_like(z), torch.empty_like(z)

    def cuda_gated(i):
        return gdn_decode_core_gated_norm_multi_packed(
            qkv, ba, z, a_log, bias, pool, slots[i], writes[i], cu, norm, num_key_heads=16,
        )

    def mma_raw(i, *, warps):
        dst = writes[i] if steps > 1 else slots[i].view(batch, 1)
        return gdn_decode_core_mma_multi_packed(qkv, ba, a_log, bias, pool, slots[i], dst, cu, out=raw, warps=warps)

    def mma_gated(i, *, warps):
        mma_raw(i, warps=warps)
        return gated_norm(raw, z, norm, out=gated)

    def simt_raw_inplace(i):
        return gdn_decode_core_packed(qkv, ba, a_log, bias, pool, slots[i], out=raw)

    paths = {"cuda_gated": cuda_gated}
    # T=1 下两条 raw 路径都原地写回；cuda_gated 测的是另一份算子契约。
    label = "mma_raw" if steps > 1 else "mma_raw_inplace"
    paths.update({f"{label}_w{warps}": partial(mma_raw, warps=warps) for warps in (1, 2, 4, 8)})
    if steps == 1:
        paths["simt_raw_inplace"] = simt_raw_inplace
    else:
        ref = cuda_gated(0)
        actual = mma_gated(0, warps=1)
        error = (actual.float() - ref.float()).norm() / ref.float().norm()
        assert error.item() < 0.002, f"gated port relative L2 = {error.item()}"
        paths.update({f"mma_gated_w{warps}": partial(mma_gated, warps=warps) for warps in (1, 2, 4, 8)})

    graphs = {}
    for name, fn in paths.items():
        fn(0)
        graphs[name] = capture(fn, (i % _SLOT_GROUPS for i in range(graph_steps)))
    samples = timings(graphs, graph_steps, rounds, rng)
    med = {name: round(statistics.median(vals), 2) for name, vals in samples.items()}
    print(lengths, med, flush=True)
    return {"lengths": lengths, "samples_us": samples, "median_us": med}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--rounds", type=int, default=9)
    p.add_argument("--seed", type=int, default=17)
    args = p.parse_args()
    rng = random.Random(args.seed)
    gen = torch.Generator(device="cuda").manual_seed(args.seed)

    def rand(*shape, dtype=torch.bfloat16):
        return torch.randn(shape, device="cuda", dtype=dtype, generator=gen)

    results = []
    for lengths in ((1,), (5,), (5, 5, 5, 5), (5, 1, 3, 2), (5,) * 16):
        results.append(run_case(lengths, rand, args.steps, args.rounds, rng))
        write_result_document(args.out, results, config=vars(args) | {"out": str(args.out), "slot_groups": _SLOT_GROUPS},
                              warmup=1, repeats=args.rounds)


if __name__ == "__main__":
    main()
