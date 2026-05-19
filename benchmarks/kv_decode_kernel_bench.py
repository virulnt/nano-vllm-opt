"""解码侧 KV 注意力核基准：甲 FP16 / 乙物化再解码 / 丙 Triton 融合 8-bit /
丁原生 CUDA 融合 8-bit（T15，spec §9.1）。

四档的定义（甲乙丙与预填充微基准 `kv_cache_kernel_bench.py` 完全同构）；
丙、丁各自额外拆出 single-kernel 与显式 split-K auto route，避免把 dispatch
crossover 藏在一个数字里：
    甲 `paged_decode_triton`      —— FP16 分页 KV，量化前的原始成本，收益的分母；
    乙 `materialize_paged_quantized_kv` + 甲 —— 先把 8-bit KV 物化成 FP16 再解码，
                                     「不写融合核时任何人都会写的实现」；
    丙 `paged_decode_quantized`（Triton）—— 消费端融合，tile 内反量化直接参与 QK/PV；
    丁 `paged_decode_quantized_cuda_auto`（原生 CUDA，T9/T10/T11）—— 同上，SIMT
       实现；v1 冻结工作点要求 block_size=16、head_dim=128、num_q_heads=32、
       num_kv_heads=8，用 `--include-cuda` 显式开启，此时 `--block-size` 必须为
       16（不满足会显式报错，不悄悄跳过丁档或改用别的 block_size）。

每次运行由 `--payload-dtype` 固定为 INT8 或 FP8 E4M3FN；丁档只支持 INT8
（原生 CUDA 未实现 FP8，`--include-cuda --payload-dtype fp8_e4m3fn` 显式报错）。
丙/丁 各自的单∶auto 回答 split-K 的 workspace/reduce 成本是否被长上下文欠占用
收益覆盖；甲∶丙/丁回答 8-bit KV 是否以解码变慢为代价，乙∶丙/丁回答融合本身值
多少，丙∶丁回答 Triton 与原生 CUDA 两条消费端实现谁更快。这些问题分开评估，
避免把 torch 参考实现的慢速注意力开销算进融合核的功劳。

每格三列带宽：理论流量字节（`benchmarks/bandwidth.py` 的字节账）、实测 GB/s、
占 504 GB/s 峰值百分比。乙档在长上下文可能先 OOM——按 OOM 记入表，
这本身就是融合避免临时张量的直接证据，不当作实验失败。

默认 `--block-size 256` 保持与历史 `results/` 的可比性（甲乙丙三档不依赖具体
block_size 数值）；只有显式 `--include-cuda --block-size 16` 时才会测丁档，
这是一次新的测量批次，不与旧批次拼表（`.claude/rules/docs-results.md`）。

运行：.venv/bin/python -m benchmarks.kv_decode_kernel_bench  （需 CUDA）
含丁档：.venv/bin/python -m benchmarks.kv_decode_kernel_bench --include-cuda --block-size 16
"""

import argparse

import torch

from benchmarks.bandwidth import (
    GPU_NAME,
    PEAK_GB_S,
    achieved_gb_s,
    bench_ms,
    dequant_traffic_bytes,
    fp16_read_bytes,
    int8_read_bytes,
    is_l2_resident,
    num_slots,
    peak_mib,
    peak_pct,
)
from benchmarks.protocol import fingerprint_dataset, write_result_document
from operators.mini_flash_attention.triton.paged_decode_quantized import paged_decode_quantized
from operators.mini_flash_attention.triton.decode import paged_decode_triton
from operators.kv_cache.pytorch import quantize_symmetric_fp8, quantize_symmetric_int8
from operators.kv_cache.triton import materialize_paged_quantized_kv

# v1 冻结工作点要求 block_size=16（迁移 spec §3.6.2），与本文件默认的 256 不同；
# --include-cuda 时 main() 会校验 BLOCK_SIZE 已被 --block-size 16 覆盖，不静默改。
BLOCK_SIZE = 256
# Qwen3-4B 的注意力形状（GQA 32/8，head_dim 128）
NUM_Q_HEADS, NUM_KV_HEADS, HEAD_DIM = 32, 8, 128
DTYPE = torch.float16
CONTEXTS = [2048, 4096, 8192, 16384, 32768]
BATCHES = [1, 4, 8, 16, 32]
# 单格 KV token 上限：三档同时在显存里（int8 池 + fp16 池 + 乙档临时池），
# 超过此值在 12 GB 卡上必然 OOM，直接标 skip 比让整轮崩掉有用。
MAX_KV_TOKENS = 262144
# 建 cache 时每次量化的块数：量化器内部会开 fp32 临时张量，整池一次量化在长上下文
# 上就会在**准备阶段**先 OOM，掩盖掉真正要测的三档差异。
SETUP_CHUNK_BLOCKS = 16
_OOM = (torch.cuda.OutOfMemoryError, RuntimeError)


def _fill_int8_cache(total_blocks: int, negate: bool, payload_dtype: torch.dtype):
    """分块量化随机 KV，返回同尺寸 8-bit payload/FP32 缩放页。"""
    quantizer = {
        torch.int8: quantize_symmetric_int8,
        torch.float8_e4m3fn: quantize_symmetric_fp8,
    }[payload_dtype]
    payload = torch.empty(
        total_blocks, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM,
        dtype=payload_dtype, device="cuda",
    )
    scales = torch.empty(
        total_blocks, BLOCK_SIZE, NUM_KV_HEADS, dtype=torch.float32, device="cuda"
    )
    for start in range(0, total_blocks, SETUP_CHUNK_BLOCKS):
        end = min(start + SETUP_CHUNK_BLOCKS, total_blocks)
        chunk = torch.randn(
            end - start, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM,
            dtype=DTYPE, device="cuda",
        )
        if negate:
            chunk = chunk.neg()
        payload[start:end], scales[start:end] = quantizer(chunk)
        del chunk
    return payload, scales


def setup_case(batch: int, seq_len: int, payload_dtype: torch.dtype):
    """构造 8-bit 分页 cache 与其对应的 FP16 cache（同一份数据，只是精度不同）。

    FP16 档必须读「反量化后的同一份数据」而不是另一堆随机数，否则两档比的是
    两组不同的张量，带宽虽同但缓存行为不可比。
    """
    max_blocks = (seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    total_blocks = batch * max_blocks
    k_cache, k_scales = _fill_int8_cache(total_blocks, False, payload_dtype)
    v_cache, v_scales = _fill_int8_cache(total_blocks, True, payload_dtype)
    block_tables = (
        torch.randperm(total_blocks, device="cuda", dtype=torch.int32)
        .reshape(batch, max_blocks)
        .contiguous()
    )
    # 甲档的 FP16 池：由同一份 INT8 数据物化而来，逐元素等于乙档的中间结果。
    fp_k, fp_v, fp_tables = materialize_paged_quantized_kv(
        k_cache, v_cache, k_scales, v_scales, block_tables, DTYPE
    )
    q = torch.randn(batch, NUM_Q_HEADS, HEAD_DIM, dtype=DTYPE, device="cuda")
    lens = torch.full((batch,), seq_len, dtype=torch.int32, device="cuda")
    return dict(
        q=q, k_cache=k_cache, v_cache=v_cache, k_scales=k_scales,
        v_scales=v_scales, block_tables=block_tables,
        fp_k=fp_k, fp_v=fp_v, fp_tables=fp_tables, lens=lens,
        max_blocks=max_blocks, total_blocks=total_blocks,
    )


def tier_b_call(case):
    """乙档一次完整调用：物化 + FP16 解码（两段都计时，不许只算后半段）。"""
    fp_k, fp_v, remapped = materialize_paged_quantized_kv(
        case["k_cache"], case["v_cache"], case["k_scales"], case["v_scales"],
        case["block_tables"], DTYPE,
    )
    return paged_decode_triton(case["q"], fp_k, fp_v, remapped, case["lens"])


def bench_cell(batch: int, seq_len: int, iters: int, payload_dtype: torch.dtype,
              include_cuda: bool = False) -> dict:
    """单格三档：延迟、峰值临时显存、理论流量与实测带宽。"""
    try:
        case = setup_case(batch, seq_len, payload_dtype)
    except torch.cuda.OutOfMemoryError as e:
        torch.cuda.empty_cache()
        return {"batch": batch, "seq_len": seq_len, "tiers": {},
                "status": f"setup_oom:{e!r}"[:200]}
    itemsize = torch.tensor([], dtype=DTYPE).element_size()
    attended = num_slots(batch * seq_len, NUM_KV_HEADS)
    materialized = num_slots(case["total_blocks"] * BLOCK_SIZE, NUM_KV_HEADS)

    plans = {
        "fp16": (
            lambda: paged_decode_triton(
                case["q"], case["fp_k"], case["fp_v"], case["fp_tables"], case["lens"]
            ),
            fp16_read_bytes(attended, HEAD_DIM, itemsize),
        ),
        "dequant": (
            lambda: tier_b_call(case),
            dequant_traffic_bytes(materialized, attended, HEAD_DIM, itemsize),
        ),
        "fused_int8_single": (
            lambda: paged_decode_quantized(
                case["q"], case["k_cache"], case["v_cache"], case["k_scales"],
                case["v_scales"], case["block_tables"], case["lens"],
                max_context_len=seq_len, num_splits=1,
            ),
            int8_read_bytes(attended, HEAD_DIM, itemsize),
        ),
        "fused_int8_auto": (
            lambda: paged_decode_quantized(
                case["q"], case["k_cache"], case["v_cache"], case["k_scales"],
                case["v_scales"], case["block_tables"], case["lens"],
                max_context_len=seq_len,
            ),
            int8_read_bytes(attended, HEAD_DIM, itemsize),
        ),
    }
    if include_cuda:
        from operators.mini_flash_attention.cuda.kernel import (
            paged_decode_quantized_cuda,
            paged_decode_quantized_cuda_auto,
        )

        plans["fused_int8_cuda_single"] = (
            lambda: paged_decode_quantized_cuda(
                case["q"], case["k_cache"], case["v_cache"], case["k_scales"],
                case["v_scales"], case["block_tables"], case["lens"],
            ),
            int8_read_bytes(attended, HEAD_DIM, itemsize),
        )
        plans["fused_int8_cuda_auto"] = (
            lambda: paged_decode_quantized_cuda_auto(
                case["q"], case["k_cache"], case["v_cache"], case["k_scales"],
                case["v_scales"], case["block_tables"], case["lens"],
                max_context_len=seq_len,
            ),
            int8_read_bytes(attended, HEAD_DIM, itemsize),
        )

    row = {"batch": batch, "seq_len": seq_len, "tiers": {}}
    for name, (fn, nbytes) in plans.items():
        try:
            ms = bench_ms(fn, warmup=5, iters=iters)
            mib = peak_mib(fn)
        except _OOM as e:
            if not isinstance(e, torch.cuda.OutOfMemoryError) and "out of memory" not in str(e):
                raise
            row["tiers"][name] = {"status": f"oom:{e!r}"[:200], "bytes": nbytes}
            torch.cuda.empty_cache()
            continue
        gb_s = achieved_gb_s(nbytes, ms)
        row["tiers"][name] = {
            "status": "ok", "ms": ms, "peak_mib": mib, "bytes": nbytes,
            "gb_s": gb_s, "peak_pct": peak_pct(gb_s),
            "l2_resident": is_l2_resident(nbytes),
        }
    del case
    torch.cuda.empty_cache()
    return row


def format_table(rows: list[dict], include_cuda: bool = False) -> str:
    header = f"{'batch':>5} {'ctx':>6} | {'甲_ms':>8} {'乙_ms':>8} {'丙单_ms':>8} {'丙auto_ms':>9} "
    if include_cuda:
        header += f"{'丁单_ms':>8} {'丁auto_ms':>9} "
    header += f"| {'甲GB/s':>7} {'乙GB/s':>7} {'丙单GB/s':>8} {'丙autoGB/s':>9} "
    if include_cuda:
        header += f"{'丁单GB/s':>8} {'丁autoGB/s':>9} "
    header += f"| {'乙_MiB':>8} {'丙单_MiB':>9} {'丙auto_MiB':>10} {'auto/单':>7}"
    if include_cuda:
        header += f" {'丁/丙':>7}"
    lines = [header, "-" * len(header)]
    for row in rows:
        tiers = row["tiers"]

        def cell(name, key, fmt):
            entry = tiers.get(name, {})
            if entry.get("status") != "ok":
                return "OOM" if entry else "—"
            text = format(entry[key], fmt)
            if key == "gb_s" and entry.get("l2_resident"):
                return text[1:] + "*" if text.startswith(" ") else text + "*"
            return text

        single, auto = tiers.get("fused_int8_single", {}), tiers.get("fused_int8_auto", {})
        ratio = (
            f"{auto['ms'] / single['ms']:.2f}x"
            if single.get("status") == "ok" and auto.get("status") == "ok"
            else "—"
        )
        line = (
            f"{row['batch']:>5} {row['seq_len']:>6} | "
            f"{cell('fp16', 'ms', '>8.3f')} {cell('dequant', 'ms', '>8.3f')} "
            f"{cell('fused_int8_single', 'ms', '>8.3f')} {cell('fused_int8_auto', 'ms', '>9.3f')} "
        )
        if include_cuda:
            line += f"{cell('fused_int8_cuda_single', 'ms', '>8.3f')} {cell('fused_int8_cuda_auto', 'ms', '>9.3f')} "
        line += (
            f"| {cell('fp16', 'gb_s', '>7.0f')} {cell('dequant', 'gb_s', '>7.0f')} "
            f"{cell('fused_int8_single', 'gb_s', '>8.0f')} {cell('fused_int8_auto', 'gb_s', '>9.0f')} "
        )
        if include_cuda:
            line += (
                f"{cell('fused_int8_cuda_single', 'gb_s', '>8.0f')} "
                f"{cell('fused_int8_cuda_auto', 'gb_s', '>9.0f')} "
            )
        line += (
            f"| {cell('dequant', 'peak_mib', '>8.1f')} "
            f"{cell('fused_int8_single', 'peak_mib', '>9.1f')} "
            f"{cell('fused_int8_auto', 'peak_mib', '>10.1f')} {ratio:>7}"
        )
        if include_cuda:
            # 丁/丙：原生 CUDA 与 Triton 的单核实现直接对比（都不走 split-K 启发式），
            # >1 表示原生 CUDA 比 Triton 慢。
            cuda_single, triton_single = tiers.get("fused_int8_cuda_single", {}), tiers.get("fused_int8_single", {})
            cuda_vs_triton = (
                f"{cuda_single['ms'] / triton_single['ms']:.2f}x"
                if cuda_single.get("status") == "ok" and triton_single.get("status") == "ok"
                else "—"
            )
            line += f" {cuda_vs_triton:>7}"
        lines.append(line)
    return "\n".join(lines)


def main() -> int:
    global BLOCK_SIZE
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--contexts", default=None, help="逗号分隔上下文长度")
    p.add_argument("--batches", default=None, help="逗号分隔 batch")
    p.add_argument("--payload-dtype", choices=("int8", "fp8_e4m3fn"), default="int8")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--block-size", type=int, default=BLOCK_SIZE, help="KV cache block_size")
    p.add_argument("--include-cuda", action="store_true",
                   help="加测丁档（原生 CUDA 融合 INT8，T9/T10/T11）；要求 --block-size 16 且 "
                        "--payload-dtype int8（v1 冻结工作点，不静默跳过或改用别的配置）")
    p.add_argument("--json", default=None, help="把原始结果写入该 JSON 路径")
    args = p.parse_args()

    BLOCK_SIZE = args.block_size
    if args.include_cuda:
        if BLOCK_SIZE != 16:
            p.error("--include-cuda 要求 --block-size 16（原生 CUDA v1 冻结工作点）")
        if args.payload_dtype != "int8":
            p.error("--include-cuda 只支持 --payload-dtype int8（原生 CUDA 未实现 FP8）")

    contexts = [int(x) for x in args.contexts.split(",")] if args.contexts else CONTEXTS
    batches = [int(x) for x in args.batches.split(",")] if args.batches else BATCHES
    payload_dtype = {"int8": torch.int8, "fp8_e4m3fn": torch.float8_e4m3fn}[args.payload_dtype]
    torch.manual_seed(args.seed)

    print(f"# {GPU_NAME} 峰值 {PEAK_GB_S} GB/s；GQA nq={NUM_Q_HEADS} nkv={NUM_KV_HEADS} "
          f"head_dim={HEAD_DIM} block={BLOCK_SIZE} dtype={DTYPE}")
    print(
        "# 甲=FP16 分页解码核；乙=物化 FP16 后解码；"
        f"丙单/丙auto=融合 {args.payload_dtype} 单核/自动 split-K（Triton）"
        + ("；丁单/丁auto=融合 int8 单核/自动 split-K（原生 CUDA）" if args.include_cuda else "")
    )
    print("# 流量口径：甲读 FP16 payload；丙/丁读 8-bit payload+FP32 缩放页；"
          "乙读 8-bit+缩放页、写 FP16、再读 FP16（临时张量一写一读全计）")
    rows = []
    for batch in batches:
        for seq_len in contexts:
            if batch * seq_len > MAX_KV_TOKENS:
                continue
            iters = 50 if batch * seq_len <= 262144 else 20
            rows.append(bench_cell(batch, seq_len, iters, payload_dtype, include_cuda=args.include_cuda))
            print(f"# done batch={batch} ctx={seq_len}", flush=True)
    print(format_table(rows, include_cuda=args.include_cuda))
    if args.json:
        result, manifest = write_result_document(
            args.json,
            rows,
            config={
                "benchmark": "kv_decode_kernel_bench",
                "contexts": contexts,
                "batches": batches,
                "block_size": BLOCK_SIZE,
                "num_q_heads": NUM_Q_HEADS,
                "num_kv_heads": NUM_KV_HEADS,
                "head_dim": HEAD_DIM,
                "dtype": str(DTYPE),
                "payload_dtype": args.payload_dtype,
                "seed": args.seed,
                "max_kv_tokens": MAX_KV_TOKENS,
                "peak_gb_s": PEAK_GB_S,
                "decode_routes": ["single", "auto_split_k"],
                "include_cuda": args.include_cuda,
            },
            dataset_fingerprint=fingerprint_dataset(
                {
                    "seed": args.seed,
                    "batch": batch,
                    "context": context,
                    "payload_dtype": args.payload_dtype,
                    "block_size": BLOCK_SIZE,
                    "num_q_heads": NUM_Q_HEADS,
                    "num_kv_heads": NUM_KV_HEADS,
                    "head_dim": HEAD_DIM,
                }
                for batch in batches
                for context in contexts
                if batch * context <= MAX_KV_TOKENS
            ),
            # 每格的 iters 随 KV token 数在 50/20 之间切换（见上方循环），
            # 故 manifest 记 warmup 与较大的那档，逐格实际值在结果行里。
            warmup=5,
            repeats=50,
        )
        print(f"# 结果 {result}")
        print(f"# manifest {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
