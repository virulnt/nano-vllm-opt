"""PRO 6000（sm_120）上决定要不要写 sm_120 FP8 GEMM backend 的两项测量。

- ``micro``：27B 的 7 个投影形状 × M 阶梯，冷 L2，对比生产 CUTLASS Sm89（自动分档）与
  ``torch._scaled_mm``（cuBLASLt 的 sm_120 原生 kernel）。后者只当「换原生路径能拿到多少」的参考
  上界，不是生产候选（独立 graph replay 曾随机挂死，见 myvllm/quant/backend.py 的选择逻辑）。
- ``tiles``：同一组形状在 M=48–1024 上扫 CUTLASS 的全部显式 tile，给出每个 (形状, M) 的最快 tile
  与现行自动分档的差距，用来重定 sm_120 上 M<=512 的分档阈值（现行阈值来自 sm_89）。
- ``prefill``：单请求 TTFT 与 prefill 的 kernel 分类 profile，四个臂拆开 prefix cache / 状态快照导出
  方式 / FP8 与 BF16 的影响。
- ``decode``：加载 27B FP8 生产栈，profiler 记录若干个纯 decode step，按 kernel 名归类，给出
  FP8 GEMM 在一步 GPU 时间里的占比。

判据：两者差距在 10% 以内，或 decode 里 FP8 GEMM 占比低，就不移植。

不导入 tests/（未必同步到服务器）；冷 L2 计时与 tests/benchmarks/timing.py 同一口径。

    uv run --with ninja python scripts/sm120_gemm_bench.py micro
    uv run --with ninja python scripts/sm120_gemm_bench.py tiles
    uv run --with ninja python scripts/sm120_gemm_bench.py decode --batch 1 8 32
    uv run --with ninja python scripts/sm120_gemm_bench.py prefill --arm fp8_pc_inkernel_flash
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

GEMM_SHAPES_27B = (
    ("attn_q_proj", 12288, 5120),
    ("attn_o_proj", 5120, 6144),
    ("gdn_in_proj_qkvz", 16384, 5120),
    ("gdn_in_proj_ba", 96, 5120),
    ("gate_up_proj", 34816, 5120),
    ("down_proj", 5120, 17408),
    ("gdn_out_proj", 5120, 6144),
)
M_LADDER = (1, 8, 16, 32, 64, 128, 512, 2048)
# 覆盖现行 m32→wide 边界（64）两侧到 M>512 的大 M 分档起点。
TILE_M_LADDER = (48, 64, 80, 96, 128, 192, 256, 384, 512, 768, 1024)
SMALL_M_LADDER = (1, 4, 8, 16, 32, 48, 64, 96, 128)
CUTLASS_TILES = ("m16", "m32", "wide", "vllm_n4k", "vllm_big", "vllm_n8k", "vllm_n4k_streamk")
# 每个形状在 27B 里出现的层数（48 层 GDN + 16 层 full attention，MLP 每层都有），用于按模型加权汇总。
SHAPE_LAYERS = {
    "attn_q_proj": 16,
    "attn_o_proj": 16,
    "gdn_in_proj_qkvz": 48,
    "gdn_in_proj_ba": 48,
    "gate_up_proj": 64,
    "down_proj": 64,
    "gdn_out_proj": 48,
}
# 9B（RTX 5090）：8 层 full attention（q 带输出门，k/v 各一个 N=1024 投影）、24 层 GDN、32 层 MLP。
GEMM_SHAPES_9B = (
    ("attn_q_proj", 8192, 4096),
    ("attn_kv_proj", 1024, 4096),
    ("attn_o_proj", 4096, 4096),
    ("gdn_in_proj_qkvz", 12288, 4096),
    ("gdn_in_proj_ba", 64, 4096),
    ("gate_up_proj", 24576, 4096),
    ("down_proj", 4096, 12288),
    ("gdn_out_proj", 4096, 4096),
)
SHAPE_LAYERS_9B = {
    "attn_q_proj": 8,
    "attn_kv_proj": 16,
    "attn_o_proj": 8,
    "gdn_in_proj_qkvz": 24,
    "gdn_in_proj_ba": 24,
    "gate_up_proj": 32,
    "down_proj": 32,
    "gdn_out_proj": 24,
}
SHAPE_SETS = {"27b": (GEMM_SHAPES_27B, SHAPE_LAYERS), "9b": (GEMM_SHAPES_9B, SHAPE_LAYERS_9B)}
# PRO 6000 L2 为 128 MB；刷 256 MB 保证挤掉最大的 gate_up 权重（178 MB 的一部分已放不下 L2）。
FLUSH_BYTES = 256 * 1024 * 1024
MODEL = "/root/autodl-tmp/models/Qwen3.5-27B-W8A8-FP8"
BF16_MODEL = "/root/autodl-tmp/models/Qwen3.5-27B"
# prefill 拆变量的四个臂。fp8_* 与 decode 同一套 backend；bf16 臂与 sm120_e2e_smoke 的 bf16 臂一致。
FP8_KWARGS = {
    "quantization": "w8a8_fp8",
    "kvcache_dtype": "fp8_per_token_head",
    "attention_backend": "cuda",
    "kvcache_block_size": 16,
    "operator_backend": "cutlass",
    "w8a8_fp8_producer_backend": "cuda",
    "w8a8_fp8_gemm_backend": "cutlass",
}
PREFILL_ARMS = {
    # 生产默认：prefix cache 开，auto 解析为 in_kernel 导出 + INT8 状态快照；prefill 消费端 auto 解析为
    # flash_attn。*_native 臂显式钉回 native CUDA kernel 作对照。
    "fp8_pc_inkernel_native": (
        MODEL,
        {**FP8_KWARGS, "enable_prefix_cache": True, "quantized_prefill_backend": "native"},
    ),
    "fp8_pc_stepend_native": (
        MODEL,
        {
            **FP8_KWARGS,
            "enable_prefix_cache": True,
            "hybrid_state_materialization": "step_end",
            "quantized_prefill_backend": "native",
        },
    ),
    "fp8_nopc_native": (MODEL, {**FP8_KWARGS, "enable_prefix_cache": False, "quantized_prefill_backend": "native"}),
    "fp8_pc_inkernel_flash": (
        MODEL,
        {**FP8_KWARGS, "enable_prefix_cache": True, "quantized_prefill_backend": "flash_attn"},
    ),
    "fp8_nopc_flash": (MODEL, {**FP8_KWARGS, "enable_prefix_cache": False, "quantized_prefill_backend": "flash_attn"}),
    "bf16_nopc": (
        BF16_MODEL,
        {
            "kvcache_dtype": "fp16",
            "attention_backend": "flash_attn",
            "kvcache_block_size": 256,
            "operator_backend": "cutlass",
            "enable_prefix_cache": False,
        },
    ),
}
RESULT_DIR = Path("logs/sm120-gemm")


def measure_us(fn, *, warmup: int, repeats: int, flush: torch.Tensor | None) -> tuple[float, float]:
    """每样本一对 CUDA Event；刷写排在 start event 之前、不进计时窗口。返回 (median, p90)。"""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    pairs = []
    for _ in range(repeats):
        if flush is not None:
            flush.zero_()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        pairs.append((start, end))
    torch.cuda.synchronize()
    samples = sorted(s.elapsed_time(e) * 1_000.0 for s, e in pairs)
    return statistics.median(samples), samples[max(0, -(-9 * len(samples) // 10) - 1)]


def run_micro(args) -> int:
    from operators.gemm.fp8.cutlass import fp8_gemm, select_tile
    from operators.gemm.fp8.pytorch import fp8_gemm_scaled_mm

    flush = None if args.hot_l2 else torch.empty(FLUSH_BYTES, dtype=torch.int8, device="cuda")
    backends = {
        "cutlass_sm89": lambda a, b, sa, sb: fp8_gemm(a, b, sa, sb, out_dtype=torch.bfloat16),
        "scaled_mm": lambda a, b, sa, sb: fp8_gemm_scaled_mm(a, b, sa, sb, out_dtype=torch.bfloat16),
    }
    rows = []
    for layer, n, k in GEMM_SHAPES_27B:
        b = (torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 2.0).to(torch.float8_e4m3fn)
        sb = torch.rand(n, device="cuda") * 0.02 + 1e-3
        for m in M_LADDER:
            a = (torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 2.0).to(torch.float8_e4m3fn)
            sa = torch.rand(m, device="cuda") * 0.02 + 1e-3
            # 两个 backend 先对一次数，避免拿错的结果比快慢。
            ref = backends["scaled_mm"](a, b, sa, sb).float()
            got = backends["cutlass_sm89"](a, b, sa, sb).float()
            rel = ((got - ref).norm() / ref.norm().clamp_min(1e-12)).item()
            row = {"layer": layer, "n": n, "k": k, "m": m, "tile": select_tile(m, n, k), "rel_diff": rel}
            for name, fn in backends.items():
                med, p90 = measure_us(
                    lambda _f=fn: _f(a, b, sa, sb), warmup=args.warmup, repeats=args.repeats, flush=flush
                )
                row[f"{name}_us"] = med
                row[f"{name}_p90_us"] = p90
                row[f"{name}_weight_gbps"] = n * k / (med * 1e-6) / 1e9
                row[f"{name}_tflops"] = 2 * m * n * k / (med * 1e-6) / 1e12
            row["cutlass_over_scaled_mm"] = row["cutlass_sm89_us"] / row["scaled_mm_us"]
            rows.append(row)
            print(
                f"{layer:18s} M={m:5d} tile={row['tile']:18s} cutlass={row['cutlass_sm89_us']:8.1f}us "
                f"scaled_mm={row['scaled_mm_us']:8.1f}us ratio={row['cutlass_over_scaled_mm']:.3f} "
                f"cutlass_bw={row['cutlass_sm89_weight_gbps']:6.0f}GB/s rel={rel:.1e}",
                flush=True,
            )

    print("\n按 M 汇总（7 个形状耗时求和，即一层 dense+GDN 投影的近似总量，比值 >1 表示 CUTLASS 更慢）：")
    for m in M_LADDER:
        sel = [r for r in rows if r["m"] == m]
        c = sum(r["cutlass_sm89_us"] for r in sel)
        s = sum(r["scaled_mm_us"] for r in sel)
        print(f"  M={m:5d} cutlass={c:9.1f}us scaled_mm={s:9.1f}us ratio={c / s:.3f}")

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULT_DIR / f"micro{'-hotl2' if args.hot_l2 else ''}.json"
    payload = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cold_l2": not args.hot_l2,
        "flush_bytes": 0 if flush is None else FLUSH_BYTES,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "rows": rows,
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n写入 {out}")
    return 0


def run_tiles(args) -> int:
    from operators.gemm.fp8.cutlass import fp8_gemm, select_tile

    flush = torch.empty(FLUSH_BYTES, dtype=torch.int8, device="cuda")
    shapes, shape_layers = SHAPE_SETS[args.shapes]
    rows = []
    for layer, n, k in shapes:
        b = (torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 2.0).to(torch.float8_e4m3fn)
        sb = torch.rand(n, device="cuda") * 0.02 + 1e-3
        for m in (args.m or (SMALL_M_LADDER if args.small_m else TILE_M_LADDER)):
            a = (torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 2.0).to(torch.float8_e4m3fn)
            sa = torch.rand(m, device="cuda") * 0.02 + 1e-3
            auto = select_tile(m, n, k)
            timings = {}
            for tile in CUTLASS_TILES:
                med, _ = measure_us(
                    lambda _t=tile: fp8_gemm(a, b, sa, sb, out_dtype=torch.bfloat16, tile=_t),
                    warmup=args.warmup,
                    repeats=args.repeats,
                    flush=flush,
                )
                timings[tile] = med
            best = min(timings, key=timings.get)
            row = {"layer": layer, "n": n, "k": k, "m": m, "auto": auto, "best": best, "us": timings}
            rows.append(row)
            print(
                f"{layer:18s} M={m:5d} auto={auto:17s} {timings[auto]:8.1f}us best={best:17s} "
                f"{timings[best]:8.1f}us gain={timings[auto] / timings[best]:.3f}  "
                + " ".join(f"{t}={v:.0f}" for t, v in timings.items()),
                flush=True,
            )

    print(f"\n按 {args.shapes} 层数加权的每步总耗时（一次 forward 全部投影，us），auto 为现行分档：")
    header = f"  {'M':>5s} {'auto':>9s} {'oracle':>9s} " + " ".join(f"{t:>16s}" for t in CUTLASS_TILES)
    print(header)
    for m in sorted({r["m"] for r in rows}):
        sel = [r for r in rows if r["m"] == m]
        auto_total = sum(r["us"][r["auto"]] * shape_layers[r["layer"]] for r in sel)
        oracle_total = sum(r["us"][r["best"]] * shape_layers[r["layer"]] for r in sel)
        per_tile = [sum(r["us"][t] * shape_layers[r["layer"]] for r in sel) for t in CUTLASS_TILES]
        print(f"  {m:5d} {auto_total:9.0f} {oracle_total:9.0f} " + " ".join(f"{v:16.0f}" for v in per_tile))

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    ladder = "custom-m" if args.m else ("small-m" if args.small_m else "large-m")
    out = RESULT_DIR / (f"tiles-{args.shapes}-{ladder}{args.tag}.json")
    payload = {
        "gpu": torch.cuda.get_device_name(),
        "cold_l2": True,
        "flush_bytes": FLUSH_BYTES,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "shape_layers": shape_layers,
        "shapes": args.shapes,
        "rows": rows,
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n写入 {out}")
    return 0


def classify(name: str) -> str:
    """按 kernel 名粗分；归类依据随 JSON 里的 top kernel 列表一起落盘，可人工复核。"""
    low = name.lower()
    # 本仓库 attention kernel（mfa:: 命名空间）的模板参数带 cutlass::bfloat16_t，FP8 KV 版本还带 e4m3，
    # 必须先于 GEMM 认出来。生产 FP8 GEMM 是 CUTLASS 模板（名字带 cutlass::float_e4m3_t）；cuBLAS 的
    # bf16 kernel 名也可能带 cutlass，所以两个条件同时满足才算 FP8 GEMM。
    if any(t in low for t in ("mfa::", "attn", "attention", "paged", "flash", "fmha")):
        return "attention"
    if "cutlass" in low and "e4m3" in low:
        return "fp8_gemm"
    if any(t in low for t in ("gemv", "gemm", "xmma", "cublas", "sm90_", "sm80_", "cutlass")):
        return "other_gemm(lm_head/bf16)"
    if "checkpoint" in low:
        return "gdn_checkpoint"
    if any(t in low for t in ("gdn", "gated_delta", "recurrent", "conv", "chunk", "solve_tril", "wy_", "kkt")):
        return "gdn"
    if any(t in low for t in ("quant", "rmsnorm", "silu", "norm")):
        return "norm/act/quant"
    if "memcpy" in low or "memset" in low:
        return "memcpy/memset"
    return "other"


def kernel_breakdown(prof, steps: int) -> dict:
    """profiler 里 GPU 侧事件按 kernel 名与类别汇总，时间折算到每 step。"""
    per_kernel: dict[str, float] = defaultdict(float)
    launches: dict[str, int] = defaultdict(int)
    for event in prof.profiler.kineto_results.events():
        if event.device_type().name != "CUDA" or event.is_user_annotation():
            continue
        per_kernel[event.name()] += event.duration_ns() / 1_000.0
        launches[event.name()] += 1
    gpu_total = sum(per_kernel.values())
    per_cat: dict[str, float] = defaultdict(float)
    for name, us in per_kernel.items():
        per_cat[classify(name)] += us
    top = sorted(per_kernel.items(), key=lambda kv: -kv[1])[:25]
    return {
        "steps": steps,
        "gpu_kernel_ms_per_step": gpu_total / steps / 1e3,
        "category_share": {c: us / gpu_total for c, us in sorted(per_cat.items(), key=lambda kv: -kv[1])},
        "category_ms_per_step": {c: us / steps / 1e3 for c, us in per_cat.items()},
        "top_kernels": [
            {
                "name": n,
                "ms_per_step": us / steps / 1e3,
                "share": us / gpu_total,
                "launches_per_step": launches[n] / steps,
                "us_per_launch": us / launches[n],
                "class": classify(n),
            }
            for n, us in top
        ],
    }


def print_breakdown(record: dict, unit: str) -> None:
    for cat, share in record["category_share"].items():
        print(f"  {cat:28s} {share * 100:5.1f}%  {record['category_ms_per_step'][cat]:.3f} ms/{unit}")
    print("  top kernels:")
    for item in record["top_kernels"][:15]:
        print(
            f"    {item['share'] * 100:5.1f}% {item['launches_per_step']:6.0f}x {item['us_per_launch']:8.1f}us "
            f"[{item['class']}] {item['name'][:90]}"
        )


def run_decode(args) -> int:
    from torch.profiler import ProfilerActivity, profile

    from myvllm import LLM, SamplingParams

    llm = LLM(
        MODEL,
        quantization="w8a8_fp8",
        kvcache_dtype="fp8_per_token_head",
        attention_backend="cuda",
        kvcache_block_size=16,
        operator_backend="cutlass",
        w8a8_fp8_producer_backend="cuda",
        w8a8_fp8_gemm_backend="cutlass",
        enable_prefix_cache=False,
        hybrid_state_active_dtype=args.state_dtype,
        max_num_seqs=max(args.batch),
        max_model_len=4096,
        max_num_batched_tokens=8192,
        gpu_memory_utilization=0.9,
    )
    gen = torch.Generator().manual_seed(0)
    vocab = llm.tokenizer.vocab_size
    report = {"gpu": torch.cuda.get_device_name(), "prompt_len": args.prompt_len, "batches": {}}

    for batch in args.batch:
        total_steps = args.warmup_steps + args.steps
        for _ in range(batch):
            ids = torch.randint(100, vocab - 100, (args.prompt_len,), generator=gen).tolist()
            llm.add_request(ids, SamplingParams(temperature=0.0, max_tokens=total_steps + 8, ignore_eos=True))
        # 先把全部 prefill 跑完，再热身若干 decode step（graph capture 等一次性开销留在窗口外）。
        while True:
            _, prefill_tokens, _ = llm.step()
            if prefill_tokens == 0:
                break
        for _ in range(args.warmup_steps - 1):
            llm.step()
        torch.cuda.synchronize()

        step_wall = []
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(args.steps):
                t0 = time.perf_counter()
                _, prefill_tokens, _ = llm.step()
                torch.cuda.synchronize()
                step_wall.append((time.perf_counter() - t0) * 1e3)
                if prefill_tokens:
                    raise RuntimeError("profile 窗口内出现 prefill，调大 max_tokens 或检查调度")
        while not llm.is_finished():
            llm.step()

        record = kernel_breakdown(prof, args.steps)
        record["step_wall_ms_median"] = statistics.median(step_wall)
        report["batches"][batch] = record
        print(
            f"\n== B={batch}: step wall {record['step_wall_ms_median']:.2f} ms, "
            f"GPU kernel 合计 {record['gpu_kernel_ms_per_step']:.2f} ms/step"
        )
        print_breakdown(record, "step")

    llm.exit()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULT_DIR / f"decode-profile-{args.state_dtype}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n写入 {out}")
    return 0


def run_prefill(args) -> int:
    """单请求 prefill 的 TTFT（max_tokens=1）与一次最长 prompt 的 kernel 分类 profile。

    每个 prompt 都是新随机 token，prefix cache 开着也不会命中；每种长度先跑一次不计时的热身，
    把 Triton autotune、JIT 与 graph capture 留在计时之外。
    """
    from torch.profiler import ProfilerActivity, profile

    from myvllm import LLM, SamplingParams

    model, kwargs = PREFILL_ARMS[args.arm]
    llm = LLM(
        model,
        **kwargs,
        max_num_seqs=4,
        max_model_len=max(args.lens) + 16,
        max_num_batched_tokens=args.budget,
        gpu_memory_utilization=0.9,
    )
    gen = torch.Generator().manual_seed(1)
    vocab = llm.tokenizer.vocab_size

    def one_request(length: int) -> tuple[float, int]:
        ids = torch.randint(100, vocab - 100, (length,), generator=gen).tolist()
        llm.add_request(ids, SamplingParams(temperature=0.0, max_tokens=1))
        torch.cuda.synchronize()
        start = time.perf_counter()
        steps = 0
        while not llm.is_finished():
            llm.step()
            steps += 1
        torch.cuda.synchronize()
        return (time.perf_counter() - start) * 1e3, steps

    report = {"gpu": torch.cuda.get_device_name(), "arm": args.arm, "budget": args.budget, "ttft": {}}
    for length in args.lens:
        one_request(length)
        samples = [one_request(length) for _ in range(args.repeats)]
        ttft = [ms for ms, _ in samples]
        report["ttft"][length] = {"ms": ttft, "median_ms": statistics.median(ttft), "steps": samples[0][1]}
        print(
            f"[{args.arm}] len={length:6d} budget={args.budget} steps={samples[0][1]} "
            f"TTFT median={statistics.median(ttft):8.1f} ms  samples={[round(x, 1) for x in ttft]}",
            flush=True,
        )

    length = max(args.lens)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        wall_ms, _ = one_request(length)
    record = kernel_breakdown(prof, 1)
    record["wall_ms"] = wall_ms
    report["profile"] = {"len": length, **record}
    print(f"\n== {args.arm} len={length} 一次 prefill：wall {wall_ms:.1f} ms（profiler 开着），GPU kernel 合计 "
          f"{record['gpu_kernel_ms_per_step']:.1f} ms")
    print_breakdown(record, "request")

    llm.exit()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULT_DIR / f"prefill-{args.arm}-b{args.budget}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n写入 {out}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    micro = sub.add_parser("micro")
    micro.add_argument("--hot-l2", action="store_true")
    micro.add_argument("--warmup", type=int, default=10)
    micro.add_argument("--repeats", type=int, default=50)
    tiles = sub.add_parser("tiles")
    tiles.add_argument("--small-m", action="store_true", help="改扫 decode 区间 M=1–128")
    tiles.add_argument("--warmup", type=int, default=10)
    tiles.add_argument("--repeats", type=int, default=50)
    tiles.add_argument("--shapes", choices=sorted(SHAPE_SETS), default="27b", help="投影形状集")
    tiles.add_argument("--m", type=int, nargs="+", help="自定义 M 阶梯（覆盖 --small-m）")
    tiles.add_argument("--tag", default="", help="结果文件名后缀，用于区分重复轮次")
    prefill = sub.add_parser("prefill")
    prefill.add_argument("--arm", choices=sorted(PREFILL_ARMS), required=True)
    prefill.add_argument("--lens", type=int, nargs="+", default=[2048, 8192])
    prefill.add_argument("--budget", type=int, default=2048, help="max_num_batched_tokens，即 prefill 分块上限")
    prefill.add_argument("--repeats", type=int, default=3)
    decode = sub.add_parser("decode")
    decode.add_argument("--batch", type=int, nargs="+", default=[1, 8, 32])
    decode.add_argument("--state-dtype", choices=("fp32", "int8"), default="fp32", help="GDN 活动递归状态格式")
    decode.add_argument("--prompt-len", type=int, default=512)
    decode.add_argument("--warmup-steps", type=int, default=8)
    decode.add_argument("--steps", type=int, default=20)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("需要 CUDA 设备")
    return {"micro": run_micro, "tiles": run_tiles, "decode": run_decode, "prefill": run_prefill}[args.mode](args)


if __name__ == "__main__":
    sys.exit(main())
