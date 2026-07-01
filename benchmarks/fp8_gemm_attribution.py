"""FP8 GEMM 端到端归因：量化核 / GEMM / 尾声三段分解 + 相对本 shape 经验峰值的差距。

对应 `.superpowers/specs/2026-08-18-w8a8-fp8-runtime-design.md` §8 Commit 6
"形状分区间派发 + 归因评测"。回答两个可证伪问题：

1. FP8 矩阵乘（真实实现，非厂商标称峰值）比 INT8/bf16 理论上更快，端到端 Linear
   层的收益差多少？
2. 差距落在哪一段——量化核（`fp8_quant_per_token`）、GEMM 本身（后端 A/B 的规约与
   `torch._scaled_mm` 的布局转换）、还是尾声（bias add）？

"理论峰值"这里取**经验峰值**：本 shape 在整条 M 扫描里、两个 GEMM 后端各自实测到的
最高 TFLOPs/s，不用未经验证的厂商标称峰值（`.claude/rules/docs-results.md`："没有
实际运行不得更新任何数值，禁止外推"对厂商 spec 同样适用——那也是没在本卡上实测过的
数字）。

M 网格与 `myvllm/quant/backend.py` 的 `_AUTO_PROBE_M_POINTS` 是同一个对象（直接
import，不复制一份），保证这份归因报告测的就是 auto_probe 实际拿去决策的那些点，
不是另一套不相关的采样。

用法：
    uv run python -m benchmarks.fp8_gemm_attribution
    uv run python -m benchmarks.fp8_gemm_attribution --output data/fp8-gemm-attribution.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from benchmarks.protocol import write_result_document  # noqa: E402
from operators._harness import environment_manifest, time_op  # noqa: E402
from operators.fused_quant.triton import fp8_quant_per_token  # noqa: E402
from operators.gemm.triton import int8_gemm  # noqa: E402
from operators.gemm_fp8.scaled_mm import fp8_gemm_scaled_mm  # noqa: E402
from operators.gemm_fp8.triton import fp8_gemm_triton_epilogue  # noqa: E402

DEV = "cuda"
_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_OUTPUT = _REPO_ROOT / "data" / "fp8-gemm-attribution.json"

# 与 fp8_gemm_probe.py（Commit 0B）同一事实源：Qwen3-4B 四类线性层的真实 (N, K)。
QWEN3_4B_SHAPES = (
    ("qkv_proj", 6144, 2560),
    ("o_proj", 2560, 4096),
    ("gate_up_proj", 19456, 2560),
    ("down_proj", 2560, 9728),
)
WARMUP = 10
REPEAT = 30


def _tflops(m: int, n: int, k: int, ms: float) -> float:
    return (2.0 * m * n * k) / (ms * 1e-3) / 1e12


def _measure_shape(projection: str, n: int, k: int, m_points: tuple[int, ...]) -> list[dict]:
    from myvllm.quant.backend import _bucket_for_m, _measure_and_pick

    device = torch.device(DEV)
    torch.manual_seed(0)
    w_bf16 = torch.randn(n, k, device=device, dtype=torch.bfloat16)
    w_fp8 = w_bf16.to(torch.float8_e4m3fn)
    w_scale_fp8 = torch.full((n,), 1e-2, device=device, dtype=torch.float32)
    w_q_int8 = torch.randint(-127, 128, (n, k), dtype=torch.int8, device=device)
    w_scale_int8 = (torch.rand(n, device=device) * 0.02 + 1e-3).float()
    bias = torch.randn(n, device=device, dtype=torch.bfloat16)
    scaled_mm_eligible = k % 16 == 0 and n % 16 == 0

    # auto_probe 实际拿去做选路决策的那份 decisions，同一份用来标注每个 M 命中的
    # 后端，不重新实现一遍选路逻辑。
    decisions = _measure_and_pick(n, k, torch.bfloat16)

    rows = []
    for m in m_points:
        x_bf16 = torch.randn(m, k, device=device, dtype=torch.bfloat16)

        quant_stats = time_op(lambda: fp8_quant_per_token(x_bf16), WARMUP, REPEAT)
        a_fp8, a_scale_fp8 = fp8_quant_per_token(x_bf16)

        triton_stats = time_op(
            lambda: fp8_gemm_triton_epilogue(a_fp8, w_fp8, a_scale_fp8, w_scale_fp8, out_dtype=torch.bfloat16),
            WARMUP, REPEAT,
        )
        y_triton = fp8_gemm_triton_epilogue(a_fp8, w_fp8, a_scale_fp8, w_scale_fp8, out_dtype=torch.bfloat16)

        scaled_stats = None
        if scaled_mm_eligible:
            scaled_stats = time_op(
                lambda: fp8_gemm_scaled_mm(a_fp8, w_fp8, a_scale_fp8, w_scale_fp8, out_dtype=torch.bfloat16),
                WARMUP, REPEAT,
            )

        bias_stats = time_op(lambda: y_triton + bias, WARMUP, REPEAT)

        chosen_backend = decisions[_bucket_for_m(m)]
        chosen_gemm_ms = (
            scaled_stats["median_ms"] if chosen_backend == "scaled_mm" else triton_stats["median_ms"]
        )
        chosen_gemm_fn = (
            fp8_gemm_scaled_mm if chosen_backend == "scaled_mm" else fp8_gemm_triton_epilogue
        )

        def _unfused_chain(gemm_fn=chosen_gemm_fn):
            q, scale = fp8_quant_per_token(x_bf16)
            return gemm_fn(q, w_fp8, scale, w_scale_fp8, out_dtype=torch.bfloat16) + bias

        unfused_chain_stats = time_op(_unfused_chain, WARMUP, REPEAT)

        a_q_int8 = torch.randint(-127, 128, (m, k), dtype=torch.int8, device=device)
        a_scale_int8 = (torch.rand(m, device=device) * 0.02 + 1e-3).float()
        int8_stats = time_op(
            lambda: int8_gemm(a_q_int8, w_q_int8, a_scale_int8, w_scale_int8, out_dtype=torch.bfloat16),
            WARMUP, REPEAT,
        )

        sum_of_parts_ms = quant_stats["median_ms"] + chosen_gemm_ms + bias_stats["median_ms"]
        rows.append({
            "projection": projection, "n": n, "k": k, "m": m,
            "chosen_backend": chosen_backend,
            "quant_ms": quant_stats["median_ms"],
            "gemm_triton_epilogue_ms": triton_stats["median_ms"],
            "gemm_triton_epilogue_tflops": _tflops(m, n, k, triton_stats["median_ms"]),
            "gemm_scaled_mm_ms": scaled_stats["median_ms"] if scaled_stats else None,
            "gemm_scaled_mm_tflops": _tflops(m, n, k, scaled_stats["median_ms"]) if scaled_stats else None,
            "bias_add_ms": bias_stats["median_ms"],
            "sum_of_parts_ms": sum_of_parts_ms,
            "unfused_chain_measured_ms": unfused_chain_stats["median_ms"],
            "dispatch_overhead_ms": unfused_chain_stats["median_ms"] - sum_of_parts_ms,
            "int8_gemm_ms": int8_stats["median_ms"],
            "int8_gemm_tflops": _tflops(m, n, k, int8_stats["median_ms"]),
        })
        print(
            f"  {projection:<14s} M={m:5d} backend={chosen_backend:<15s} "
            f"quant={quant_stats['median_ms']*1000:7.1f}us "
            f"gemm={chosen_gemm_ms*1000:7.1f}us "
            f"bias={bias_stats['median_ms']*1000:7.1f}us "
            f"chain={unfused_chain_stats['median_ms']*1000:7.1f}us "
            f"overhead={(unfused_chain_stats['median_ms']-sum_of_parts_ms)*1000:7.1f}us "
            f"int8={int8_stats['median_ms']*1000:7.1f}us"
        )
    return rows


def _attach_shape_ceiling(rows: list[dict]) -> None:
    """经验峰值 = 该 shape 全部 M 点里两个 GEMM 后端各自测到的最高 TFLOPs/s。"""
    by_shape: dict[tuple[str, int, int], float] = {}
    for row in rows:
        key = (row["projection"], row["n"], row["k"])
        candidates = [row["gemm_triton_epilogue_tflops"]]
        if row["gemm_scaled_mm_tflops"] is not None:
            candidates.append(row["gemm_scaled_mm_tflops"])
        by_shape[key] = max(by_shape.get(key, 0.0), *candidates)
    for row in rows:
        key = (row["projection"], row["n"], row["k"])
        ceiling = by_shape[key]
        chosen_tflops = _tflops(
            row["m"], row["n"], row["k"],
            row["gemm_scaled_mm_ms"] if row["chosen_backend"] == "scaled_mm" else row["gemm_triton_epilogue_ms"],
        )
        row["shape_ceiling_tflops"] = ceiling
        row["gap_to_shape_ceiling_pct"] = round(100.0 * (1.0 - chosen_tflops / ceiling), 2) if ceiling > 0 else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=_DEFAULT_OUTPUT)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("需要 CUDA 设备才能测量；没有可用 GPU，退出。")
        return 2

    from myvllm.quant.backend import _AUTO_PROBE_M_POINTS, FP8_AUTO_PROBE_VERSION

    manifest = environment_manifest()
    print("=== 环境 ===")
    for key, value in manifest.items():
        print(f"  {key}: {value}")
    print(f"  device capability: {torch.cuda.get_device_capability()}")
    print(f"  M 网格（与 auto_probe 同一份）: {_AUTO_PROBE_M_POINTS}")
    print()

    rows: list[dict] = []
    for projection, n, k in QWEN3_4B_SHAPES:
        print(f"--- {projection} N={n} K={k} ---")
        rows.extend(_measure_shape(projection, n, k, _AUTO_PROBE_M_POINTS))
        print()
    _attach_shape_ceiling(rows)

    payload = {
        "schema_version": 1,
        "probe_version": FP8_AUTO_PROBE_VERSION,
        "shapes": [{"projection": p, "n": n, "k": k} for p, n, k in QWEN3_4B_SHAPES],
        "m_points": list(_AUTO_PROBE_M_POINTS),
        "rows": rows,
    }
    config = {
        "shapes": [[p, n, k] for p, n, k in QWEN3_4B_SHAPES],
        "m_points": list(_AUTO_PROBE_M_POINTS),
        "warmup": WARMUP,
        "repeats": REPEAT,
    }
    result_path, manifest_path = write_result_document(
        args.output, payload, config=config, warmup=WARMUP, repeats=REPEAT,
    )
    print(f"wrote {len(rows)} rows to {result_path}")
    print(f"wrote manifest to {manifest_path}")

    print("\n=== 归因摘要（按 chosen_backend 与经验峰值差距，M>=96 的 prefill 区间）===")
    for row in rows:
        if row["m"] >= 96:
            print(
                f"  {row['projection']:<14s} M={row['m']:5d} "
                f"backend={row['chosen_backend']:<15s} "
                f"gap_to_ceiling={row['gap_to_shape_ceiling_pct']:5.1f}%  "
                f"dispatch_overhead={row['dispatch_overhead_ms']*1000:6.1f}us"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
