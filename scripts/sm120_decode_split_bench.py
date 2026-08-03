"""sm_120 上量化 paged decode（FP8 KV、D=256）的 split-K 数扫描，决定 wave 对齐要不要扩到 sm_120。

现行路由：``auto_quantized_decode_num_splits`` 给出 neutral split 数，CUDA 侧只在 sm_89/D=256 上按
「每 SM 驻留 4 个 CTA」把 CTA 总数向下贴到完整 wave（``operators/attention/cuda/kernel.py``）。
sm_120 上这一步被跳过。本脚本对每个 (batch, context) 扫全部 1..16 的显式 split 数，冷 L2 计时，
并列出 neutral 路由与按驻留数 R=3..6 对齐后的耗时，用来判断：

- sm_120 上是否存在稳定的尾 wave 损失（oracle 明显快于 neutral）；
- 若存在，哪一个驻留数 R 的对齐规则能拿到大部分收益、且没有档位变慢。

几何默认取 Qwen3.5-9B full attention（Q/KV heads 16/4、head_dim 256），block 16。
batch 与 context 覆盖 graph 捕获口径（split 数按 ``max_model_len`` 决定）与 eager 口径。

    python scripts/sm120_decode_split_bench.py
    python scripts/sm120_decode_split_bench.py --q-heads 24 --batch 1 8 32   # 27B 几何
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

FLUSH_BYTES = 256 * 1024 * 1024
BLOCK_SIZE = 16
MAX_SPLITS = 16
RESULT_DIR = Path("logs/sm120-decode-split")


def wave_align(num_splits: int, *, batch: int, num_q_heads: int, sm_count: int, resident: int) -> int:
    """与 ``_wave_align_quantized_decode_splits`` 同一公式，只把驻留数作为参数。"""
    ctas_per_split = batch * num_q_heads
    ctas_per_wave = sm_count * resident
    full_waves = ctas_per_split * num_splits // ctas_per_wave
    if full_waves == 0:
        return num_splits
    return max(1, min(num_splits, full_waves * ctas_per_wave // ctas_per_split))


def make_case(batch: int, context: int, q_heads: int, kv_heads: int, head_dim: int):
    blocks_per_seq = math.ceil(context / BLOCK_SIZE)
    total_blocks = batch * blocks_per_seq
    shape = (total_blocks, BLOCK_SIZE, kv_heads, head_dim)
    k = (torch.randn(shape, device="cuda", dtype=torch.bfloat16)).to(torch.float8_e4m3fn)
    v = (torch.randn(shape, device="cuda", dtype=torch.bfloat16)).to(torch.float8_e4m3fn)
    ks = torch.rand(total_blocks, BLOCK_SIZE, kv_heads, device="cuda") * 0.02 + 1e-3
    vs = torch.rand_like(ks) * 0.02 + 1e-3
    # 乱序块表，避免顺序访存让 L2 预取把差异抹平。
    table = torch.randperm(total_blocks, device="cuda", dtype=torch.int32).reshape(batch, blocks_per_seq)
    q = torch.randn(batch, q_heads, head_dim, device="cuda", dtype=torch.bfloat16)
    lens = torch.full((batch,), context, device="cuda", dtype=torch.int32)
    return q, k, v, ks, vs, table, lens


def measure_us(fn, flush: torch.Tensor, warmup: int, repeats: int) -> float:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        flush.zero_()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000.0)
    return statistics.median(times)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--q-heads", type=int, default=16)
    parser.add_argument("--kv-heads", type=int, default=4)
    parser.add_argument("--head-dim", type=int, default=256)
    parser.add_argument("--batch", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128])
    parser.add_argument("--context", type=int, nargs="+", default=[1024, 4096, 16384])
    parser.add_argument("--residents", type=int, nargs="+", default=[3, 4, 5, 6])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--max-kv-gib", type=float, default=8.0, help="跳过 KV 超过此体积的档")
    args = parser.parse_args()

    from operators.attention.cuda.kernel import paged_decode_quantized_fp8_cuda_auto
    from operators.attention.decode_tuning import auto_quantized_decode_num_splits

    props = torch.cuda.get_device_properties(0)
    sm_count = props.multi_processor_count
    print(f"device={props.name} sm_{props.major}{props.minor} SMs={sm_count} "
          f"geometry={args.q_heads}/{args.kv_heads}/{args.head_dim}", flush=True)
    flush = torch.empty(FLUSH_BYTES, dtype=torch.int8, device="cuda")
    rows = []
    for context in args.context:
        for batch in args.batch:
            kv_gib = 2 * batch * context * args.kv_heads * args.head_dim / 2**30
            if kv_gib > args.max_kv_gib:
                continue
            case = make_case(batch, context, args.q_heads, args.kv_heads, args.head_dim)
            neutral = auto_quantized_decode_num_splits(context, args.q_heads, batch, sm_count=sm_count)
            timings = {}
            reference = None
            for splits in range(1, MAX_SPLITS + 1):
                fn = lambda _s=splits: paged_decode_quantized_fp8_cuda_auto(  # noqa: E731
                    *case, max_context_len=context, num_splits=_s)
                out = fn()
                # split 只改归并顺序；差太大说明 kernel 有问题，计时就没有意义。
                if reference is None:
                    reference = out.float()
                else:
                    err = (out.float() - reference).abs().max().item()
                    if err > 2e-2:
                        raise RuntimeError(f"batch={batch} ctx={context} splits={splits} 与 split=1 偏差 {err}")
                timings[splits] = measure_us(fn, flush, args.warmup, args.repeats)
            best = min(timings, key=timings.get)
            aligned = {r: wave_align(neutral, batch=batch, num_q_heads=args.q_heads, sm_count=sm_count,
                                     resident=r) for r in args.residents}
            row = {"batch": batch, "context": context, "neutral": neutral, "best": best,
                   "aligned": aligned, "us": timings}
            rows.append(row)
            print(f"ctx={context:6d} B={batch:4d} neutral={neutral:2d} {timings[neutral]:8.1f}us "
                  f"best={best:2d} {timings[best]:8.1f}us oracle_gain={timings[neutral] / timings[best]:.3f} "
                  + " ".join(f"R{r}->{s}:{timings[neutral] / timings[s]:.3f}" for r, s in aligned.items()),
                  flush=True)
            del case
            torch.cuda.empty_cache()

    print("\n各对齐规则相对 neutral 的耗时比（>1 表示更快）：几何平均 / 最差档")
    for r in args.residents:
        ratios = [row["us"][row["neutral"]] / row["us"][row["aligned"][r]] for row in rows]
        print(f"  R={r}: geomean={math.exp(statistics.fmean(math.log(x) for x in ratios)):.4f} "
              f"min={min(ratios):.4f} changed={sum(row['aligned'][r] != row['neutral'] for row in rows)}/{len(rows)}")
    oracle = [row["us"][row["neutral"]] / row["us"][row["best"]] for row in rows]
    print(f"  oracle: geomean={math.exp(statistics.fmean(math.log(x) for x in oracle)):.4f}")

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULT_DIR / f"splits-q{args.q_heads}-d{args.head_dim}.json"
    out.write_text(json.dumps({"gpu": props.name, "sm_count": sm_count, "cold_l2": True,
                               "flush_bytes": FLUSH_BYTES, "repeats": args.repeats, "rows": rows},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n写入 {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
