"""M=1 时 INT8 权重 GEMV 的带宽利用率——核实访谈稿「峰值带宽 60%~87%」的声明。

背景：`docs/w8a8-int8-quantization-interview.md` 里「不做 Split-K」的裁决依据是
「解码的 INT8 矩阵–向量乘已达峰值带宽的 60%~87%」。该数字此前只有口头声明、
没有可复现产物。本脚本把它变成可以重跑的表：对 Qwen3-4B 每个线性层形状，
在 M=1（解码形态）下测 `int8_gemm`，按「权重必须整份读出」算等效带宽。

字节口径：M=1 时权重 N×K 个 int8 字节是压倒性主项；激活 K 字节、输出 N×2 字节、
scale 各 N/M 个，合计不到权重的千分之一，故只计权重（在表里注明）。
FP16 对照列同形状调 `torch.nn.functional.linear`，用于回答「权重字节减半是否
真的换来接近两倍的速度」。

运行：.venv/bin/python -m benchmarks.int8_gemv_bandwidth
"""

import argparse

import torch

from benchmarks.bandwidth import (
    GPU_NAME,
    PEAK_GB_S,
    achieved_gb_s,
    bench_ms_repeats,
    median,
    peak_pct,
    spread_pct,
)
from benchmarks.protocol import write_result_document
from myvllm.kernels.triton_int8_gemm import int8_gemm

# Qwen3-4B（hidden 2560，32 个 q 头 / 8 个 kv 头 / head_dim 128，MLP 中间层 9728）
# 的四类线性层：(名称, N 输出通道, K 输入通道)
QWEN3_4B_SHAPES = [
    ("qkv_proj", (32 + 8 + 8) * 128, 2560),
    ("o_proj", 2560, 32 * 128),
    ("gate_up_proj", 2 * 9728, 2560),
    ("down_proj", 2560, 9728),
]
BATCHES = [1, 2, 4, 8]


def l2_bytes() -> int:
    return torch.cuda.get_device_properties(0).L2_cache_size


def rotation_count(weight_bytes: int, factor: float = 3.0) -> int:
    """需要多少份权重副本轮转，才能保证每次调用都从显存而非 L2 读。

    Qwen3-4B 单层 int8 权重只有 16~50 MB，全部塞得进 48 MB 的 L2；不轮转就会
    测出「超过理论峰值带宽」这种物理上不可能的数字——那是 L2 命中率，不是显存带宽。
    """
    target = int(factor * l2_bytes())
    return max(2, -(-target // max(weight_bytes, 1)))


def _rotating(builder, count: int):
    """构造 count 份缓冲并返回按调用次数轮转的取用函数。"""
    buffers = [builder() for _ in range(count)]
    state = {"i": 0}

    def take():
        buf = buffers[state["i"] % count]
        state["i"] += 1
        return buf

    return buffers, take


def bench_shape(name: str, n: int, k: int, m: int) -> dict:
    a = torch.randint(-127, 127, (m, k), dtype=torch.int8, device="cuda")
    a_scale = torch.rand(m, dtype=torch.float32, device="cuda") * 0.01 + 0.001
    b_scale = torch.rand(n, dtype=torch.float32, device="cuda") * 0.01 + 0.001
    fp_a = torch.randn(m, k, dtype=torch.float16, device="cuda")

    int8_copies = rotation_count(n * k)
    fp16_copies = rotation_count(n * k * 2)
    b_bufs, take_b = _rotating(
        lambda: torch.randint(-127, 127, (n, k), dtype=torch.int8, device="cuda"),
        int8_copies,
    )
    fp_b_bufs, take_fp_b = _rotating(
        lambda: torch.randn(n, k, dtype=torch.float16, device="cuda"), fp16_copies
    )

    # 多轮重复取中位数：轮换缓冲压不掉小形状（如 10 MiB 的 o_proj）的轮间摆动，
    # 只报单轮均值会把 ±25 个百分点的噪声写成带宽利用率的性质。
    int8_samples = bench_ms_repeats(
        lambda: int8_gemm(a, take_b(), a_scale, b_scale), warmup=20, iters=200
    )
    fp16_samples = bench_ms_repeats(
        lambda: torch.nn.functional.linear(fp_a, take_fp_b()), warmup=20, iters=200
    )
    int8_ms, fp16_ms = median(int8_samples), median(fp16_samples)
    int8_bytes = n * k                 # 权重 int8 一整份
    fp16_bytes = n * k * 2             # 权重 fp16 一整份
    int8_gb_s = achieved_gb_s(int8_bytes, int8_ms)
    fp16_gb_s = achieved_gb_s(fp16_bytes, fp16_ms)
    del a, fp_a, b_bufs, fp_b_bufs
    torch.cuda.empty_cache()
    return {
        "layer": name, "M": m, "N": n, "K": k,
        "int8_copies": int8_copies, "fp16_copies": fp16_copies,
        "int8_ms": int8_ms, "fp16_ms": fp16_ms,
        "int8_spread_pct": spread_pct(int8_samples),
        "fp16_spread_pct": spread_pct(fp16_samples),
        "int8_gb_s": int8_gb_s, "int8_peak_pct": peak_pct(int8_gb_s),
        "fp16_gb_s": fp16_gb_s, "fp16_peak_pct": peak_pct(fp16_gb_s),
        "speedup": fp16_ms / int8_ms,
    }


def format_table(rows: list[dict]) -> str:
    header = (
        f"{'layer':>13} {'M':>3} {'N':>6} {'K':>6} | {'int8_ms':>8} {'fp16_ms':>8} "
        f"| {'int8 GB/s':>9} {'峰值%':>6} {'极差%':>6} | {'fp16 GB/s':>9} {'峰值%':>6} "
        f"| {'加速':>5}"
    )
    lines = [header, "-" * len(header)]
    for r in rows:
        # 极差超过一成的格子标 !：该格的带宽利用率是噪声主导的，不可单独引用。
        flag = "!" if max(r["int8_spread_pct"], r["fp16_spread_pct"]) > 10 else " "
        lines.append(
            f"{r['layer']:>13} {r['M']:>3} {r['N']:>6} {r['K']:>6} | "
            f"{r['int8_ms']:>8.4f} {r['fp16_ms']:>8.4f} | "
            f"{r['int8_gb_s']:>9.1f} {r['int8_peak_pct']:>5.1f}% "
            f"{r['int8_spread_pct']:>5.1f}%{flag}| "
            f"{r['fp16_gb_s']:>9.1f} {r['fp16_peak_pct']:>5.1f}% | "
            f"{r['speedup']:>4.2f}x"
        )
    return "\n".join(lines)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batches", default=None, help="逗号分隔的 M（token 数）")
    p.add_argument("--json", default=None)
    args = p.parse_args()
    batches = [int(x) for x in args.batches.split(",")] if args.batches else BATCHES

    print(f"# {GPU_NAME} 峰值 {PEAK_GB_S} GB/s，L2 {l2_bytes() / 2**20:.0f} MiB；"
          f"Qwen3-4B 线性层形状")
    print("# 带宽按「权重整份读出」计（M 小时权重是压倒性主项）；"
          "权重按多份副本轮转，避免重复调用命中 L2 测出超峰值的假带宽")
    rows = [
        bench_shape(name, n, k, m)
        for m in batches
        for name, n, k in QWEN3_4B_SHAPES
    ]
    print(format_table(rows))

    decode = [r for r in rows if r["M"] == 1]
    if decode:
        stable = [r for r in decode if r["int8_spread_pct"] <= 10]
        noisy = [r["layer"] for r in decode if r["int8_spread_pct"] > 10]
        source = stable or decode
        lo = min(r["int8_peak_pct"] for r in source)
        hi = max(r["int8_peak_pct"] for r in source)
        print(f"\n# M=1 的 INT8 权重带宽利用率区间：{lo:.0f}% ~ {hi:.0f}% "
              f"（访谈稿声明为 60% ~ 87%）")
        if noisy:
            print(f"# 已排除轮间极差超过一成的形状：{'、'.join(noisy)}"
                  f"——这些格的权重接近 L2 容量，驻留比例波动主导测量")
    if args.json:
        result, manifest = write_result_document(
            args.json,
            rows,
            config={
                "benchmark": "int8_gemv_bandwidth",
                "batches": batches,
                "shapes": [list(s) for s in QWEN3_4B_SHAPES],
                "peak_gb_s": PEAK_GB_S,
            },
        )
        print(f"# 结果 {result}")
        print(f"# manifest {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
