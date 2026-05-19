"""预填充侧 KV 注意力三档核基准：甲 FP16 / 乙 物化再预填充 / 丙 融合 INT8。

回答四个风险：
1. 寄存器溢出——INT8 反量化临时值增加寄存器压力，spill 会抵消带宽收益；
2. 相对 FP16 的延迟——融合是否让 INT8 KV 的省显存不以变慢为代价；
3. 相对乙档的延迟——「先物化成 FP16 再算」是不写融合核时的自然实现，
   融合核真正要打败的是它；
4. 临时显存——乙档物化完整 FP16 KV，融合不应有等量峰值。

**对照列的口径修正**：早先此表的第三列是纯 PyTorch oracle
（`paged_prefill_attention_int8_reference`），它把 torch 慢速注意力的开销一并计入，
会系统性夸大融合核的收益。现已换成乙档（`materialize_paged_quantized_kv` + 既有 FP16 分页核）；
torch oracle 降级为纯数值参考，只在 `tests/kernels/test_paged_prefill_int8.py` 里对拍，
不再出现在任何性能列。

**带宽列口径**：预填充的 query 长度大于 kernel 的 BLOCK_M 时，KV 会被逐 query tile
重复读取（能否命中 L2 取决于上下文大小），故这里的「必读字节」只是**强制流量**
（每个 KV 字节至少被读一次），据此算出的 GB/s 是实际 DRAM 带宽的**下界**，
不能当作带宽利用率。query_len=1 的行退化为解码形态，此时该值是紧的。

运行：python -m benchmarks.kv_cache_kernel_bench  （需 CUDA）
不是 pytest 用例；spill 硬门禁另见 tests/kernels/test_paged_prefill_int8.py。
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
from benchmarks.protocol import write_result_document
from operators.kv_cache.pytorch import quantize_symmetric_int8
from operators.kv_cache.triton import materialize_paged_quantized_kv
from operators.mini_flash_attention.triton.prefill import (
    _varlen_prefill_kernel,
    paged_prefill_quantized_triton,
    paged_prefill_triton,
)

BLOCK_SIZE = 256
NUM_Q_HEADS, NUM_KV_HEADS, HEAD_DIM = 32, 8, 128
DTYPE = torch.float16
_OOM = (torch.cuda.OutOfMemoryError, RuntimeError)


def int8_kernel_regs(head_dim: int, num_kv_heads: int) -> tuple[int, int]:
    """清空编译缓存后只编译 INT8 变体，返回该变体的 (n_regs, n_spills)。"""
    _varlen_prefill_kernel.device_caches.clear()
    fp_k = torch.randn(4, BLOCK_SIZE, num_kv_heads, head_dim, dtype=DTYPE, device="cuda")
    fp_v = torch.randn_like(fp_k)
    kc, kq = quantize_symmetric_int8(fp_k)
    vc, vq = quantize_symmetric_int8(fp_v)
    bt = torch.arange(4, dtype=torch.int32, device="cuda").reshape(1, 4)
    q = torch.randn(8, num_kv_heads, head_dim, dtype=DTYPE, device="cuda")
    cu_q = torch.tensor([0, 8], dtype=torch.int32, device="cuda")
    cu_k = torch.tensor([0, 8], dtype=torch.int32, device="cuda")
    paged_prefill_quantized_triton(q, kc, vc, kq, vq, bt, cu_q, cu_k, 8)
    regs, spills = 0, 0
    for entry in _varlen_prefill_kernel.device_caches.values():
        cache = entry[0] if isinstance(entry, tuple) else entry
        for compiled in cache.values():
            regs = max(regs, compiled.n_regs)
            spills = max(spills, compiled.n_spills)
    return regs, spills


def setup_case(context_len: int, query_len: int):
    """构造 INT8 分页 cache 与由它物化出的 FP16 cache（同一份数据）。"""
    num_blocks = (context_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    total_blocks = num_blocks + 2          # 多给两块，模拟池中还有别的序列
    fp_source = torch.randn(
        total_blocks, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM, dtype=DTYPE, device="cuda"
    )
    kc, kq = quantize_symmetric_int8(fp_source)
    vc, vq = quantize_symmetric_int8(fp_source.neg())
    bt = torch.arange(num_blocks, dtype=torch.int32, device="cuda").reshape(1, num_blocks)
    fp_k, fp_v, fp_bt = materialize_paged_quantized_kv(kc, vc, kq, vq, bt, DTYPE)
    q = torch.randn(query_len, NUM_Q_HEADS, HEAD_DIM, dtype=DTYPE, device="cuda")
    cu_q = torch.tensor([0, query_len], dtype=torch.int32, device="cuda")
    cu_k = torch.tensor([0, context_len], dtype=torch.int32, device="cuda")
    return dict(
        q=q, kc=kc, vc=vc, kq=kq, vq=vq, bt=bt,
        fp_k=fp_k, fp_v=fp_v, fp_bt=fp_bt, cu_q=cu_q, cu_k=cu_k,
        query_len=query_len, num_blocks=num_blocks,
    )


def tier_b_call(case):
    """乙档一次完整调用：物化 + FP16 分页预填充，两段都计时。"""
    fp_k, fp_v, remapped = materialize_paged_quantized_kv(
        case["kc"], case["vc"], case["kq"], case["vq"], case["bt"], DTYPE
    )
    return paged_prefill_triton(
        case["q"], fp_k, fp_v, remapped, case["cu_q"], case["cu_k"], case["query_len"]
    )


def bench_cell(context_len: int, query_len: int) -> dict:
    case = setup_case(context_len, query_len)
    itemsize = torch.tensor([], dtype=DTYPE).element_size()
    attended = num_slots(context_len, NUM_KV_HEADS)
    materialized = num_slots(case["num_blocks"] * BLOCK_SIZE, NUM_KV_HEADS)

    plans = {
        "fp16": (
            lambda: paged_prefill_triton(
                case["q"], case["fp_k"], case["fp_v"], case["fp_bt"],
                case["cu_q"], case["cu_k"], query_len
            ),
            fp16_read_bytes(attended, HEAD_DIM, itemsize),
        ),
        "dequant": (
            lambda: tier_b_call(case),
            dequant_traffic_bytes(materialized, attended, HEAD_DIM, itemsize),
        ),
        "fused_int8": (
            lambda: paged_prefill_quantized_triton(
                case["q"], case["kc"], case["vc"], case["kq"], case["vq"],
                case["bt"], case["cu_q"], case["cu_k"], query_len
            ),
            int8_read_bytes(attended, HEAD_DIM, itemsize),
        ),
    }
    row = {"context_len": context_len, "query_len": query_len, "tiers": {}}
    for name, (fn, nbytes) in plans.items():
        try:
            ms = bench_ms(fn)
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


def format_table(rows: list[dict]) -> str:
    header = (
        f"{'ctx':>6} {'q':>5} | {'甲_ms':>8} {'乙_ms':>8} {'丙_ms':>8} "
        f"| {'甲GB/s':>7} {'乙GB/s':>7} {'丙GB/s':>7} "
        f"| {'甲%':>5} {'乙%':>5} {'丙%':>5} | {'乙_MiB':>8} {'丙_MiB':>7} {'丙/甲':>6}"
    )
    lines = [header, "-" * len(header)]
    for row in rows:
        tiers = row["tiers"]

        def cell(name, key, fmt):
            entry = tiers.get(name, {})
            if entry.get("status") != "ok":
                return "OOM" if entry else "—"
            text = format(entry[key], fmt)
            # 工作集小于 L2 两倍的格子：测到的是缓存带宽，标 * 提示不可当带宽利用率。
            if key in ("gb_s", "peak_pct") and entry.get("l2_resident"):
                text = text[1:] + "*" if text.startswith(" ") else text + "*"
            return text

        fp16, fused = tiers.get("fp16", {}), tiers.get("fused_int8", {})
        ratio = (
            f"{fused['ms'] / fp16['ms']:.2f}x"
            if fp16.get("status") == "ok" and fused.get("status") == "ok"
            else "—"
        )
        lines.append(
            f"{row['context_len']:>6} {row['query_len']:>5} | "
            f"{cell('fp16', 'ms', '>8.4f')} {cell('dequant', 'ms', '>8.4f')} "
            f"{cell('fused_int8', 'ms', '>8.4f')} | "
            f"{cell('fp16', 'gb_s', '>7.0f')} {cell('dequant', 'gb_s', '>7.0f')} "
            f"{cell('fused_int8', 'gb_s', '>7.0f')} | "
            f"{cell('fp16', 'peak_pct', '>5.0f')} {cell('dequant', 'peak_pct', '>5.0f')} "
            f"{cell('fused_int8', 'peak_pct', '>5.0f')} | "
            f"{cell('dequant', 'peak_mib', '>8.1f')} "
            f"{cell('fused_int8', 'peak_mib', '>7.1f')} {ratio:>6}"
        )
    return "\n".join(lines)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--contexts", default="1024,4096,16384,32768")
    p.add_argument("--query-lens", default="1,128,512")
    p.add_argument("--json", default=None)
    args = p.parse_args()

    print(f"# {GPU_NAME} 峰值 {PEAK_GB_S} GB/s；GQA nq={NUM_Q_HEADS} nkv={NUM_KV_HEADS} "
          f"head_dim={HEAD_DIM} block={BLOCK_SIZE} dtype={DTYPE}")
    for hd in (64, 128):
        regs, spills = int8_kernel_regs(hd, NUM_KV_HEADS)
        print(f"# INT8 kernel head_dim={hd}: n_regs={regs} n_spills={spills}")
    print("# 甲=FP16 分页预填充核；乙=物化 FP16 后预填充；丙=融合 INT8 预填充核")
    print("# GB/s 按「KV 强制一读」算，是实际 DRAM 带宽的下界（q>BLOCK_M 时 KV 被逐 tile 重读）")

    contexts = [int(x) for x in args.contexts.split(",")]
    query_lens = [int(x) for x in args.query_lens.split(",")]
    rows = []
    for context_len in contexts:
        for query_len in query_lens:
            if query_len > context_len:
                continue
            rows.append(bench_cell(context_len, query_len))
            print(f"# done ctx={context_len} q={query_len}", flush=True)
    print(format_table(rows))
    if args.json:
        result, manifest = write_result_document(
            args.json,
            rows,
            config={
                "benchmark": "kv_cache_kernel_bench",
                "contexts": contexts,
                "query_lens": query_lens,
                "block_size": BLOCK_SIZE,
                "num_q_heads": NUM_Q_HEADS,
                "num_kv_heads": NUM_KV_HEADS,
                "head_dim": HEAD_DIM,
                "dtype": str(DTYPE),
                "peak_gb_s": PEAK_GB_S,
            },
            warmup=5,
            repeats=20,
        )
        print(f"# 结果 {result}")
        print(f"# manifest {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
