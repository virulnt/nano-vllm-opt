#!/usr/bin/env python3
"""attention operator 的独立微基准（可直接运行）。

    ./operators/mini_flash_attention/cuda/build.sh          # 先预编译，别把 nvcc 算进稳态
    uv run python operators/mini_flash_attention/benchmark.py
    uv run python operators/mini_flash_attention/benchmark.py --backends triton   # 无 CUTLASS 时

与 correctness 分开的入口，理由不只是整洁：`test.py` 会遍历大量小 shape 并反复触发
Triton 的 JIT 与 CuTe extension 的首次加载，混在同一个进程里计时必然把编译算进去。

本文件只**打印**结果，不写 `results/`。要落盘正式数字请走 `benchmarks/protocol.py`
的流程，并附上环境 manifest 与复现命令（见 `.claude/rules/docs-results.md`）。

PyTorch oracle 参与对照是为了给出"完全不融合"的参照点，不代表它是可用的生产实现——
它会物化完整 attention 矩阵，长上下文下显存和耗时都不具备可比性，超过阈值直接跳过。

``--plot`` 每个阶段各出一张图（prefill/paged-prefill/decode/int8-decode 的 x 轴、
facet 维度都不同，硬凑一张图会互相遮盖），渲染逻辑在
`operators._harness.plot_benchmark`（全部 operator 的 benchmark.py 共用一份）。
"""

from __future__ import annotations

import sys
from pathlib import Path

# 同 test.py：脚本目录下有名为 `triton` 的子包，留在 sys.path[0] 会遮蔽真正的 Triton。
sys.path[0] = str(Path(__file__).resolve().parents[2])

import torch  # noqa: E402

from operators._harness import (  # noqa: E402
    add_plot_arg, make_arg_parser, plot_benchmark, print_manifest, selected, time_op,
)
from operators.mini_flash_attention.pytorch import paged_decode_attention_ref, varlen_attention_ref  # noqa: E402
from operators.mini_flash_attention.triton import (  # noqa: E402
    paged_decode_quantized,
    paged_decode_triton,
    paged_flash_decode_triton,
    paged_prefill_triton,
    varlen_prefill_triton,
)

DEV = "cuda"
DTYPE = torch.float16
HEADS, KV_HEADS, HEAD_DIM = 16, 8, 128  # Qwen3-4B 的 GQA 配比
HERE = Path(__file__).resolve().parent

# PyTorch oracle 物化 [heads, sq, sk] 的注意力矩阵；超过这个规模不再参与对照，
# 免得基准变成显存压力测试。
ORACLE_MAX_ELEMENTS = 16 * 4096 * 4096


def _cu(lengths: list[int]) -> torch.Tensor:
    out = [0]
    for length in lengths:
        out.append(out[-1] + length)
    return torch.tensor(out, dtype=torch.int32, device=DEV)


def _block_table(lengths: list[int], page: int, num_blocks: int) -> torch.Tensor:
    max_blocks = max((length + page - 1) // page for length in lengths)
    perm = torch.randperm(num_blocks, device=DEV)[: max_blocks * len(lengths)].to(torch.int32)
    return perm.reshape(len(lengths), max_blocks).contiguous()


def _row(label: str, stats: dict[str, float], records: list[dict] | None = None,
         **fields) -> None:
    print(
        f"  {label:<58s} median={stats['median_ms']:8.3f} ms  "
        f"P90={stats['p90_ms']:8.3f} ms  n={int(stats['samples'])}"
    )
    if records is not None:
        records.append({**fields, "ms": stats["median_ms"]})


def bench_prefill(backends: set[str], warmup: int, repeat: int,
                  varlen_records: list[dict], paged_records: list[dict]) -> None:
    print("--- fresh varlen prefill（Q/K 等长，causal）---")
    for seqlen in (128, 512, 1024, 4096):
        lengths = [seqlen, seqlen]
        cu = _cu(lengths)
        total = sum(lengths)
        q = torch.randn(total, HEADS, HEAD_DIM, device=DEV, dtype=DTYPE)
        k = torch.randn(total, KV_HEADS, HEAD_DIM, device=DEV, dtype=DTYPE)
        v = torch.randn(total, KV_HEADS, HEAD_DIM, device=DEV, dtype=DTYPE)

        if "triton" in backends:
            _row(
                f"triton varlen s={seqlen}",
                time_op(lambda: varlen_prefill_triton(q, k, v, cu, cu, seqlen), warmup, repeat),
                varlen_records, backend="triton", seqlen=seqlen,
            )
        if "cuda" in backends:
            from operators.mini_flash_attention.cuda import flash_attn_varlen_func_cuda

            _row(
                f"cuda   varlen s={seqlen}",
                time_op(
                    lambda: flash_attn_varlen_func_cuda(q, k, v, cu, cu, seqlen, seqlen, True),
                    warmup,
                    repeat,
                ),
                varlen_records, backend="cuda", seqlen=seqlen,
            )
        if "pytorch" in backends and HEADS * seqlen * seqlen <= ORACLE_MAX_ELEMENTS:
            _row(
                f"pytorch oracle s={seqlen}",
                time_op(lambda: varlen_attention_ref(q, k, v, cu, cu, causal=True), warmup, max(repeat // 10, 3)),
                varlen_records, backend="pytorch", seqlen=seqlen,
            )

    print("\n--- paged prefix prefill（cached prefix，Q 短于 K）---")
    num_blocks = 4096
    for page in (16, 64):
        for cached_len in (512, 2048):
            cached = [cached_len, cached_len]
            new = [128, 128]
            k_lengths = [c + n for c, n in zip(cached, new)]
            bt = _block_table(k_lengths, page, num_blocks)
            kc = torch.randn(num_blocks, page, KV_HEADS, HEAD_DIM, device=DEV, dtype=DTYPE)
            vc = torch.randn(num_blocks, page, KV_HEADS, HEAD_DIM, device=DEV, dtype=DTYPE)
            q = torch.randn(sum(new), HEADS, HEAD_DIM, device=DEV, dtype=DTYPE)
            cu_q, cu_k = _cu(new), _cu(k_lengths)

            if "triton" in backends:
                _row(
                    f"triton paged page={page} cached={cached_len}",
                    time_op(
                        lambda: paged_prefill_triton(q, kc, vc, bt, cu_q, cu_k, max(new)), warmup, repeat
                    ),
                    paged_records, backend="triton", page=page, cached_len=cached_len,
                )
            if "cuda" in backends:
                from operators.mini_flash_attention.cuda import flash_attn_varlen_func_cuda

                _row(
                    f"cuda   paged page={page} cached={cached_len}",
                    time_op(
                        lambda: flash_attn_varlen_func_cuda(
                            q, kc, vc, cu_q, cu_k, max(new), max(k_lengths), True, None, bt
                        ),
                        warmup,
                        repeat,
                    ),
                    paged_records, backend="cuda", page=page, cached_len=cached_len,
                )


def bench_decode(backends: set[str], warmup: int, repeat: int, records: list[dict]) -> None:
    print("\n--- paged decode（FP16 KV）---")
    num_blocks = 8192
    page = 16
    for batch in (1, 2, 4, 8):
        for context in (2048, 8192, 16384):
            lengths = [context] * batch
            if batch * ((context + page - 1) // page) > num_blocks:
                continue
            bt = _block_table(lengths, page, num_blocks)
            kc = torch.randn(num_blocks, page, KV_HEADS, HEAD_DIM, device=DEV, dtype=DTYPE)
            vc = torch.randn(num_blocks, page, KV_HEADS, HEAD_DIM, device=DEV, dtype=DTYPE)
            q = torch.randn(batch, HEADS, HEAD_DIM, device=DEV, dtype=DTYPE)
            ctx = torch.tensor(lengths, dtype=torch.int32, device=DEV)
            tag = f"b={batch} ctx={context}"

            if "triton" in backends:
                _row(f"triton 单核      {tag}", time_op(lambda: paged_decode_triton(q, kc, vc, bt, ctx), warmup, repeat),
                    records, backend="triton-single", batch=batch, context=context)
                _row(
                    f"triton split-K   {tag}",
                    time_op(lambda: paged_flash_decode_triton(q, kc, vc, bt, ctx), warmup, repeat),
                    records, backend="triton-splitk", batch=batch, context=context,
                )
            if "cuda" in backends:
                from operators.mini_flash_attention.cuda import flash_attn_with_kvcache_cuda

                q4 = q.unsqueeze(1)
                _row(
                    f"cuda   splits=1  {tag}",
                    time_op(
                        lambda: flash_attn_with_kvcache_cuda(q4, kc, vc, ctx, bt, False, None, 1), warmup, repeat
                    ),
                    records, backend="cuda-splits1", batch=batch, context=context,
                )
                _row(
                    f"cuda   splits=启发式 {tag}",
                    time_op(
                        lambda: flash_attn_with_kvcache_cuda(q4, kc, vc, ctx, bt, False, None, 0), warmup, repeat
                    ),
                    records, backend="cuda-heuristic", batch=batch, context=context,
                )


def bench_int8_decode(warmup: int, repeat: int, records: list[dict]) -> None:
    """INT8 KV 的三档对照，按项目既有口径。

    甲 FP16 KV（容量代价最大）/ 乙 完整反量化后再走 FP16 kernel / 丙 消费端融合。
    这里只覆盖甲与丙：乙需要物化完整 FP16 KV，属于 `benchmarks/kv_decode_kernel_bench.py`
    的职责，不在 operator-local 入口里重复实现。
    """
    print("\n--- paged decode（INT8 KV，消费端融合 vs FP16 KV）---")
    num_blocks = 8192
    page = 16
    for batch in (1, 4):
        for context in (2048, 8192):
            lengths = [context] * batch
            if batch * ((context + page - 1) // page) > num_blocks:
                continue
            bt = _block_table(lengths, page, num_blocks)
            ctx = torch.tensor(lengths, dtype=torch.int32, device=DEV)
            q = torch.randn(batch, HEADS, HEAD_DIM, device=DEV, dtype=DTYPE)

            kc16 = torch.randn(num_blocks, page, KV_HEADS, HEAD_DIM, device=DEV, dtype=DTYPE)
            vc16 = torch.randn(num_blocks, page, KV_HEADS, HEAD_DIM, device=DEV, dtype=DTYPE)
            # 逻辑量化区间是 [-127,127]（T3+T7）；randint 上界为开区间，(-127,128) 恰好覆盖它。
            kc8 = torch.randint(-127, 128, (num_blocks, page, KV_HEADS, HEAD_DIM), device=DEV, dtype=torch.int8)
            vc8 = torch.randint(-127, 128, (num_blocks, page, KV_HEADS, HEAD_DIM), device=DEV, dtype=torch.int8)
            # 缩放页恒 FP32；这里只要求量级真实，数值本身不进正确性判据
            kq = torch.randn(num_blocks, page, KV_HEADS, device=DEV, dtype=torch.float32).abs() + 1e-2
            vq = kq.clone()

            tag = f"b={batch} ctx={context}"
            _row(f"甲 FP16 KV        {tag}", time_op(lambda: paged_decode_triton(q, kc16, vc16, bt, ctx), warmup, repeat),
                records, backend="fp16_kv", batch=batch, context=context)
            _row(
                f"丙 INT8 融合读取  {tag}",
                time_op(lambda: paged_decode_quantized(q, kc8, vc8, kq, vq, bt, ctx), warmup, repeat),
                records, backend="int8_fused", batch=batch, context=context,
            )


def main() -> int:
    parser = make_arg_parser("operators.mini_flash_attention 微基准")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeat", type=int, default=100)
    add_plot_arg(parser)
    args = parser.parse_args()
    backends = selected(args)

    if not torch.cuda.is_available():
        print("需要 CUDA 设备才能测量；没有可用 GPU，退出。")
        return 2

    if "cuda" in backends:
        # 预编译放在计时之前；如果这里失败就直接退出，而不是悄悄少跑一个 backend
        # 让结果表看起来只是"少了一行"。
        from operators.mini_flash_attention.cuda import load_extension

        load_extension()

    torch.manual_seed(0)
    print_manifest("operators.mini_flash_attention benchmark", args.warmup, args.repeat)
    print(f"  配置    : heads={HEADS} kv_heads={KV_HEADS} head_dim={HEAD_DIM} dtype=fp16\n")

    varlen_records: list[dict] = []
    paged_records: list[dict] = []
    decode_records: list[dict] = []
    int8_decode_records: list[dict] = []

    bench_prefill(backends, args.warmup, args.repeat, varlen_records, paged_records)
    bench_decode(backends, args.warmup, args.repeat, decode_records)
    if "triton" in backends:
        bench_int8_decode(args.warmup, args.repeat, int8_decode_records)

    print("\n这些数字只在本进程内可比；跨批次拼表前请核对 manifest 是否一致。")

    if args.plot:
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
        if varlen_records:
            plot_benchmark(
                varlen_records, x="seqlen", y="ms", hue="backend",
                png_path=HERE / "benchmark_prefill_varlen.png",
                title=f"operators.mini_flash_attention fresh varlen prefill  ({gpu})",
                xlabel="seqlen", ylabel="latency (ms)",
            )
        if paged_records:
            plot_benchmark(
                paged_records, x="cached_len", y="ms", hue="backend", facet="page",
                png_path=HERE / "benchmark_prefill_paged.png",
                title=f"operators.mini_flash_attention paged prefix prefill  ({gpu})",
                xlabel="cached_len", ylabel="latency (ms)", xscale_log2=False,
            )
        if decode_records:
            plot_benchmark(
                decode_records, x="context", y="ms", hue="backend", facet="batch",
                png_path=HERE / "benchmark_decode.png",
                title=f"operators.mini_flash_attention paged decode (FP16 KV)  ({gpu})",
                xlabel="context", ylabel="latency (ms)",
            )
        if int8_decode_records:
            plot_benchmark(
                int8_decode_records, x="context", y="ms", hue="backend", facet="batch",
                png_path=HERE / "benchmark_decode_int8.png",
                title=f"operators.mini_flash_attention paged decode (INT8 vs FP16 KV)  ({gpu})",
                xlabel="context", ylabel="latency (ms)",
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
