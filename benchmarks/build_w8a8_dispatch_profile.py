"""实测 W8A8 各 projection 的服务路由与 producer fusion 交叉点。

输出是运行时可严格加载的 dispatch profile。阈值使用保守置信区间：只有候选路径
P95 小于对照 P05，且从该 M 起所有更大测点都成立，才认为已经跨过交叉点。
"""

from __future__ import annotations

import argparse
import gc
import re
import sys
from hashlib import sha256
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

import torch
import torch.nn.functional as F
import triton

from benchmarks.protocol import STAGE3_CONFIG_PATH, load_benchmark_config
from myvllm.kernels.triton_int8_gemm import int8_gemm
from myvllm.layers.activation import SiluAndMul
from myvllm.layers.layernorm import RMSNorm
from myvllm.layers.quant import quant_per_channel, quant_per_token
from myvllm.quant.artifact import canonical_json_text, dump_canonical_json
from myvllm.quant.dispatch import (
    DISABLED,
    DISPATCH_PROFILE_VERSION,
    W8A8_KERNEL_VERSION,
    new_w8a8_path_metrics,
    record_w8a8_path,
)

_DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16}
_QUANTILES = (0.05, 0.5, 0.95)


def _timing_us(fn, warmup: int, repeats: int) -> dict[str, float]:
    values = triton.testing.do_bench(
        fn,
        warmup=warmup,
        rep=repeats,
        quantiles=list(_QUANTILES),
    )
    return {
        "p05_us": float(values[0]) * 1000.0,
        "p50_us": float(values[1]) * 1000.0,
        "p95_us": float(values[2]) * 1000.0,
    }


def _producer(name: str, m: int, k: int, dtype: torch.dtype):
    if name in {"qkv", "gate_up"}:
        module = RMSNorm(k).cuda().to(dtype)
        source = torch.randn(m, k, device="cuda", dtype=dtype)
        return module, source, module.forward, module.forward_quantized
    if name == "down":
        module = SiluAndMul().cuda()
        source = torch.randn(m, 2 * k, device="cuda", dtype=dtype)
        return module, source, module.forward, module.forward_quantized
    source = torch.randn(m, k, device="cuda", dtype=dtype)
    return None, source, lambda value: value, None


def _measure_point(
    name: str,
    m: int,
    k: int,
    n: int,
    dtype: torch.dtype,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_scale: torch.Tensor,
    warmup: int,
    repeats: int,
) -> dict:
    _module, source, producer, fused_producer = _producer(name, m, k, dtype)
    metrics = new_w8a8_path_metrics("cuda")

    def fp_path():
        return F.linear(producer(source), weight)

    def unfused_path():
        x_q, x_scale = quant_per_token(producer(source))
        record_w8a8_path(metrics, fused=False, rows=m)
        return int8_gemm(x_q, weight_q, x_scale, weight_scale, out_dtype=dtype)

    if fused_producer is None:
        fused_path = None
    else:

        def fused_path():
            x_q, x_scale = fused_producer(source)
            record_w8a8_path(metrics, fused=True, rows=m)
            return int8_gemm(x_q, weight_q, x_scale, weight_scale, out_dtype=dtype)

    row = {
        "m": m,
        "fp": _timing_us(fp_path, warmup, repeats),
        "unfused": _timing_us(unfused_path, warmup, repeats),
        "fused": (
            _timing_us(fused_path, warmup, repeats) if fused_path is not None else None
        ),
    }
    return row


def _stable_crossing(rows: list[dict], predicate) -> int | str:
    """选择从该点开始所有更大 M 均满足门限的最小 M，避免单点噪声误判。"""
    for index, row in enumerate(rows):
        if all(predicate(candidate) for candidate in rows[index:]):
            return row["m"]
    return DISABLED


def _thresholds(rows: list[dict], fusion_capable: bool) -> tuple[int | str, int | str]:
    int8_min_m = _stable_crossing(
        rows,
        lambda row: min(
            row["unfused"]["p95_us"],
            row["fused"]["p95_us"] if row["fused"] else float("inf"),
        )
        < row["fp"]["p05_us"],
    )
    fused_min_m = (
        _stable_crossing(
            rows,
            lambda row: row["fused"]["p95_us"] < row["unfused"]["p05_us"],
        )
        if fusion_capable
        else DISABLED
    )
    return int8_min_m, fused_min_m


def build_profile(config: dict) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("生成 W8A8 dispatch profile 需要 CUDA")
    torch.manual_seed(config["seed"])
    matrix = config["kernel_matrix"]
    warmup, repeats = matrix["warmup"], matrix["repeats"]
    projections = {}
    for shape in matrix["shapes"]:
        name, k, n = shape["name"], shape["k"], shape["n"]
        fusion_capable = name in {"qkv", "gate_up", "down"}
        measurements = []
        int8_thresholds, fused_thresholds = {}, {}
        for dtype_name in config["dtypes"]:
            dtype = _DTYPES[dtype_name]
            weight = torch.randn(n, k, device="cuda", dtype=dtype) * 0.02
            weight_q, weight_scale = quant_per_channel(weight)
            weight_scale = weight_scale.float()
            dtype_rows = []
            for m in matrix["m_values"]:
                row = _measure_point(
                    name,
                    m,
                    k,
                    n,
                    dtype,
                    weight,
                    weight_q,
                    weight_scale,
                    warmup,
                    repeats,
                )
                row["dtype"] = dtype_name
                dtype_rows.append(row)
                measurements.append(row)
                fused_p50 = row["fused"]["p50_us"] if row["fused"] else None
                print(
                    f"{dtype_name:8s} {name:7s} M={m:4d} "
                    f"FP={row['fp']['p50_us']:9.2f}us "
                    f"A8={row['unfused']['p50_us']:9.2f}us "
                    f"fused={fused_p50 if fused_p50 is not None else 'disabled'}",
                    flush=True,
                )
            int8_min_m, fused_min_m = _thresholds(dtype_rows, fusion_capable)
            int8_thresholds[dtype_name] = int8_min_m
            fused_thresholds[dtype_name] = fused_min_m
        projections[name] = {
            "k": k,
            "n": n,
            "int8_min_m": int8_thresholds,
            "fused_min_m": fused_thresholds,
            "fusion_capable": fusion_capable,
            "measurements": measurements,
        }
        del weight, weight_q, weight_scale
        gc.collect()
        torch.cuda.empty_cache()

    capability = list(torch.cuda.get_device_capability())
    base = {
        "schema_version": DISPATCH_PROFILE_VERSION,
        "gpu_name": torch.cuda.get_device_name(),
        "gpu_capability": capability,
        "torch_version": torch.__version__,
        "triton_version": triton.__version__,
        "kernel_version": W8A8_KERNEL_VERSION,
        "confidence_quantiles": list(_QUANTILES[::2]),
        "generated_command": [sys.executable, *sys.argv],
        "projections": projections,
    }
    fingerprint = sha256(
        canonical_json_text(base, indent=None).encode("utf-8")
    ).hexdigest()[:12]
    gpu_slug = re.sub(r"[^a-z0-9]+", "-", base["gpu_name"].lower()).strip("-")
    return {
        "profile_id": f"sm{capability[0]}{capability[1]}-{gpu_slug}-{fingerprint}",
        **base,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=STAGE3_CONFIG_PATH)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    profile = build_profile(load_benchmark_config(args.config))
    dump_canonical_json(profile, args.output)
    print(f"已写 dispatch profile：{args.output} ({profile['profile_id']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
