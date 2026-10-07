"""RTX 5090 / FlashInfer 0.7.3：9B 几何的冷 L2 单层 GDN decode core 对照。

24 层独立状态池进同一 CUDA Graph，每样本前刷写 256 MiB，40 个样本取中位数。
包括 Q/K L2 norm 与递归门控，不含卷积、Gated RMSNorm、激活量化或状态 gather/scatter。
FP8 / FP32 状态是不同精度路径，不能把比值解释为同精度算法或模型级加速。
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import math
import statistics
from importlib.metadata import version
from pathlib import Path

H, HV, D, LAYERS = 16, 32, 128, 24
C = 2 * H * D + HV * D
BATCHES = (1, 8, 16, 32, 64)
ARMS = ("ours_fp8", "ours_fp32", "fi_pool_bf16", "fi_kmajor_fp32")


def build_layer(batch, arm, layer, seed=0):
    """按固定随机数顺序构造池容量与各路径的状态格式。"""
    import flashinfer.gdn_decode as fi
    import torch

    from operators.recurrent.gdn.cuda import gdn_decode_core_packed

    cap = 2 * batch + 1
    rng = torch.Generator(device="cuda").manual_seed(seed + batch * 100 + layer)
    a_log = torch.randn(HV, device="cuda", generator=rng) * 0.1
    dt = torch.randn(HV, device="cuda", dtype=torch.bfloat16, generator=rng)
    slots = torch.randperm(cap, device="cuda", generator=rng)[:batch]
    if arm in ("ours_fp8", "ours_fp32"):
        mixed = torch.randn(batch, C, device="cuda", dtype=torch.bfloat16, generator=rng)
        ba = torch.randn(batch, 2 * HV, device="cuda", dtype=torch.bfloat16, generator=rng)
        if arm == "ours_fp8":
            state = (torch.randn(cap, HV, D, D, device="cuda", generator=rng) * 4).to(torch.float8_e4m3fn)
            scales = torch.full((cap, HV, D), 0.01, device="cuda")
        else:
            state = torch.randn(cap, HV, D, D, device="cuda", generator=rng) * 0.1
            scales = None
        return lambda: gdn_decode_core_packed(
            mixed, ba, a_log, dt, state, slots, state_scale=scales, num_key_heads=H, head_dim=D)
    if arm not in ARMS:
        raise ValueError(f"未知路径：{arm}")
    q = torch.randn(batch, 1, H, D, device="cuda", dtype=torch.bfloat16, generator=rng)
    k = torch.randn(batch, 1, H, D, device="cuda", dtype=torch.bfloat16, generator=rng)
    v = torch.randn(batch, 1, HV, D, device="cuda", dtype=torch.bfloat16, generator=rng)
    a = torch.randn(batch, 1, HV, device="cuda", dtype=torch.bfloat16, generator=rng)
    b = torch.randn(batch, 1, HV, device="cuda", dtype=torch.bfloat16, generator=rng)
    if arm == "fi_pool_bf16":
        state = (torch.randn(cap, HV, D, D, device="cuda", generator=rng) * 0.1).to(torch.bfloat16)
        indices = slots.to(torch.int32)
        return lambda: fi.gated_delta_rule_decode_pretranspose(
            q, k, v, None, a_log, a, dt, b, initial_state=state, initial_state_indices=indices)
    state = torch.randn(batch, HV, D, D, device="cuda", generator=rng) * 0.1
    return lambda: fi.gated_delta_rule_decode(q, k, v, state, a_log, a, dt, b)


def check_core(seed):
    """同输入、同有效初态的一步输出对照；不把这项检查当成模型质量验证。"""
    import flashinfer.gdn_decode as fi
    import torch

    from operators.recurrent.gdn.cuda import gdn_decode_core_packed

    torch.manual_seed(seed)
    batch, cap = 2, 5
    mixed = torch.randn(batch, C, device="cuda", dtype=torch.bfloat16)
    ba = torch.randn(batch, 2 * HV, device="cuda", dtype=torch.bfloat16)
    a_log = torch.randn(HV, device="cuda") * 0.1
    dt = torch.randn(HV, device="cuda", dtype=torch.bfloat16)
    slots = torch.tensor([3, 1], device="cuda")
    q = mixed[:, :H * D].reshape(batch, 1, H, D).contiguous()
    k = mixed[:, H * D:2 * H * D].reshape(batch, 1, H, D).contiguous()
    v = mixed[:, 2 * H * D:].reshape(batch, 1, HV, D).contiguous()
    b, a = (x.reshape(batch, 1, HV).contiguous() for x in ba.split(HV, dim=-1))
    checks = {}
    for arm in ("ours_fp32", "ours_fp8"):
        state = torch.randn(cap, HV, D, D, device="cuda") * 0.1
        scales = None
        if arm == "ours_fp8":
            state = (state * 100).to(torch.float8_e4m3fn)
            scales = torch.full((cap, HV, D), 0.01, device="cuda")
        effective = state.float() if scales is None else state.float() * scales.unsqueeze(-2)
        reference_state = effective.index_select(0, slots).contiguous()
        reference, _ = fi.gated_delta_rule_decode(q, k, v, reference_state, a_log, a, dt, b)
        output = gdn_decode_core_packed(mixed, ba, a_log, dt, state, slots, state_scale=scales)
        torch.cuda.synchronize()
        error = ((output.float().reshape_as(reference) - reference.float()).norm()
                 / reference.float().norm().clamp_min(1e-12)).item()
        if not math.isfinite(error) or error > 0.02:
            raise RuntimeError(f"{arm} 与 FlashInfer FP32 一步输出不符：relative_l2={error}")
        checks[arm] = {"output_relative_l2": error, "limit": 0.02}
    return checks


def measure(functions, flush, repeats=40):
    import torch

    for fn in functions:
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for fn in functions:
            fn()
    for _ in range(5):
        graph.replay()
    samples = []
    for _ in range(repeats):
        flush.zero_()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / len(functions))
    return samples


def sample_stats(samples):
    if not samples or any(not math.isfinite(x) or x <= 0 for x in samples):
        raise ValueError("必须保留有效的逐样本 CUDA Event 耗时")
    return {"samples_us_per_layer": samples, "median_us": statistics.median(samples),
            "min_us": min(samples), "max_us": max(samples), "n": len(samples)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0, help="每层 seed=此值+B*100+layer")
    parser.add_argument("--repeats", type=int, default=40)
    args = parser.parse_args(argv)
    if args.out.exists() or args.out.with_suffix(".manifest.json").exists():
        parser.error("拒绝覆盖已有结果或 manifest")
    if args.repeats < 1:
        parser.error("repeats 必须为正数")

    import torch

    from benchmark.protocol import fingerprint_dataset, write_json_atomic, write_result_document

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("本实验固定 RTX 5090 / sm_120，不回退到其它设备")
    if torch.cuda.get_device_name() != "NVIDIA GeForce RTX 5090" or version("flashinfer-python") != "0.7.3":
        raise RuntimeError("需要 RTX 5090 与 FlashInfer 0.7.3")
    config = {"seed": args.seed, "batches": BATCHES, "arms": ARMS, "layers": LAYERS,
              "key_heads": H, "value_heads": HV, "dim": D, "flush_bytes": 256 << 20,
              "state_evolution": "原地重复更新；样本间不复位",
              "timing": "CUDA Events around 24-layer graph replay / 24; flush outside timing",
              "scope": "core only; no conv/norm/activation quant/gather/scatter",
              "flashinfer_version": version("flashinfer-python"),
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "source_sha256": {name: hashlib.sha256((Path(__file__).resolve().parents[1] / name).read_bytes())
                                .hexdigest() for name in (
                                    "operators/recurrent/gdn/cuda/kernel.py",
                                    "operators/recurrent/gdn/cuda/gdn_decode_core.cu",
                                    "operators/recurrent/gdn/cuda/fp8_state_codec.cuh")}}
    fingerprint = fingerprint_dataset({"batch": b, "arm": a} for b in BATCHES for a in ARMS)
    result = {"status": "running", "checks": {}, "rows": []}
    write_result_document(args.out, result, config=config, dataset_fingerprint=fingerprint,
                          warmup=6, repeats=args.repeats)
    try:
        result["checks"] = check_core(args.seed)
        flush = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")
        for batch in BATCHES:
            for arm in ARMS:
                functions = [build_layer(batch, arm, layer, args.seed) for layer in range(LAYERS)]
                samples = measure(functions, flush, args.repeats)
                row = {"batch": batch, "arm": arm, **sample_stats(samples)}
                result["rows"].append(row)
                write_json_atomic(args.out, result)
                print(f"B={batch:2d} {arm:18s} {row['median_us']:.2f} us/layer", flush=True)
                del functions
                gc.collect()
        result["status"] = "complete"
    except Exception as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json_atomic(args.out, result)


if __name__ == "__main__":
    main()
