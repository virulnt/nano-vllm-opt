"""Qwen3 decode Q/K 前处理 production baseline 与 fused 路径基准。

baseline 必须在 ``TORCH_COMPILE_DISABLE=0`` 的独立进程中运行，计时范围是两次
compiled RMSNorm、一次 compiled RoPE 与一次当前 KV store。结果写入 ``data/`` 时
统一附带 protocol manifest；import 本模块不会编译 native extension。
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch

from tests.benchmarks.protocol import fingerprint_dataset, write_result_document
from tests.benchmarks.timing import measure_cuda_us, summarize_samples_us

NUM_Q_HEADS = 32
NUM_KV_HEADS = 8
HEAD_DIM = 128
BLOCK_SIZE = 16
Q_SIZE = NUM_Q_HEADS * HEAD_DIM
KV_SIZE = NUM_KV_HEADS * HEAD_DIM
SEED = 260826

# Change 0 在 RTX 4070 SUPER / torch 2.10.0+cu128 上冻结。生产 compile 与直接
# FP32 oracle 的差异来自 RoPE 指令融合顺序；最多一个模型 dtype ULP。INT8 payload
# 只允许差 1 LSB，FP8 沿用 store 契约的 <=1 ULP / <=1% mismatch。
QK_ATOL = {
    torch.float16: 2.0**-9,
    torch.bfloat16: 2.0**-6,
}
INT8_MAX_LSB = 1
FP8_MAX_MISMATCH_RATE = 0.01


@dataclass(slots=True)
class BaselineCase:
    qkv: torch.Tensor
    positions: torch.Tensor
    slots: torch.Tensor
    q_norm: torch.nn.Module
    k_norm: torch.nn.Module
    rotary: torch.nn.Module
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    k_scales: torch.Tensor
    v_scales: torch.Tensor
    score_sum: torch.Tensor | None


def _dtype_from_name(name: str) -> torch.dtype:
    values = {"float16": torch.float16, "bfloat16": torch.bfloat16}
    try:
        return values[name]
    except KeyError as error:
        raise ValueError(f"未知 model dtype: {name!r}") from error


def _payload_dtype(kv_mode: str) -> torch.dtype:
    values = {
        "int8": torch.int8,
        "fp8": torch.float8_e4m3fn,
    }
    try:
        return values[kv_mode]
    except KeyError as error:
        raise ValueError(f"未知 KV mode: {kv_mode!r}") from error


def make_baseline_case(
    tokens: int,
    model_dtype: torch.dtype,
    kv_mode: str,
    with_score: bool,
) -> BaselineCase:
    """构造冻结 Qwen3-4B geometry 的一格 production baseline 输入。"""
    if tokens < 0:
        raise ValueError("tokens 必须非负")
    if model_dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("model_dtype 必须为 float16/bfloat16")

    from myvllm.layers.layernorm import RMSNorm
    from myvllm.layers.rotary_embedding import RotaryEmbedding

    torch.manual_seed(SEED + tokens)
    qkv = torch.randn(
        tokens,
        Q_SIZE + 2 * KV_SIZE,
        dtype=model_dtype,
        device="cuda",
    )
    q_norm = RMSNorm(HEAD_DIM).cuda().to(model_dtype)
    k_norm = RMSNorm(HEAD_DIM).cuda().to(model_dtype)
    q_norm.weight.data.normal_()
    k_norm.weight.data.normal_()
    rotary = RotaryEmbedding(HEAD_DIM, HEAD_DIM, 4096, 1_000_000).cuda()
    positions = torch.arange(tokens, dtype=torch.int64, device="cuda") % 4096
    slots = torch.arange(tokens, dtype=torch.int32, device="cuda")
    num_blocks = max(1, (tokens + BLOCK_SIZE - 1) // BLOCK_SIZE)
    cache_shape = (num_blocks, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM)
    payload_dtype = _payload_dtype(kv_mode)
    k_cache = torch.full(cache_shape, 3, dtype=payload_dtype, device="cuda")
    v_cache = torch.full_like(k_cache, -2)
    k_scales = torch.full(cache_shape[:-1], -1.0, dtype=torch.float32, device="cuda")
    v_scales = torch.full_like(k_scales, -2.0)
    score_sum = torch.full_like(k_scales, -3.0) if with_score else None
    return BaselineCase(
        qkv=qkv,
        positions=positions,
        slots=slots,
        q_norm=q_norm,
        k_norm=k_norm,
        rotary=rotary,
        k_cache=k_cache,
        v_cache=v_cache,
        k_scales=k_scales,
        v_scales=v_scales,
        score_sum=score_sum,
    )


def baseline_operation(
    case: BaselineCase,
    kv_mode: str,
    store_backend: str = "cuda",
) -> Callable[[], None]:
    """返回对应真实 attention backend 的 production compile 前处理闭包。"""
    if store_backend == "triton":
        from operators.kv_cache.triton import quantize_and_scatter_per_token_head as store
    elif store_backend == "cuda" and kv_mode == "int8":
        from operators.kv_cache.cuda import store_int8 as store
    elif store_backend == "cuda" and kv_mode == "fp8":
        from operators.kv_cache.cuda import store_fp8 as store
    else:
        raise ValueError(
            f"未知 KV mode/store backend 组合: {kv_mode!r}/{store_backend!r}"
        )

    def operation() -> torch.Tensor:
        q, k, v = case.qkv.split((Q_SIZE, KV_SIZE, KV_SIZE), dim=-1)
        q = case.q_norm(q.view(-1, NUM_Q_HEADS, HEAD_DIM))
        k = case.k_norm(k.view(-1, NUM_KV_HEADS, HEAD_DIM))
        q, k = case.rotary(case.positions, q, k)
        store(
            k,
            v.view(-1, NUM_KV_HEADS, HEAD_DIM),
            case.slots,
            case.k_cache,
            case.v_cache,
            case.k_scales,
            case.v_scales,
            score_sum=case.score_sum,
            layer_id=0,
        )
        # 返回 Q 复现真实 attention 消费边界；计时调用方不触发任何 host 读取。
        return q

    return operation


def fused_operation(case: BaselineCase) -> Callable[[], torch.Tensor]:
    """返回单 launch fused 前处理闭包，输入与 baseline 共用同一 case 契约。"""
    from operators.kv_cache.cuda import fused_qk_norm_rope_quant_store

    def operation() -> torch.Tensor:
        return fused_qk_norm_rope_quant_store(
            case.qkv,
            case.positions,
            case.q_norm.weight,
            case.k_norm.weight,
            case.q_norm.eps,
            case.rotary.cos_sin_cache,
            case.slots,
            case.k_cache,
            case.v_cache,
            case.k_scales,
            case.v_scales,
            score_sum=case.score_sum,
            layer_id=0,
        )

    return operation


def cuda_kernel_names(operation: Callable[[], None]) -> list[str]:
    """用一次 profiler 周期返回真实 CUDA kernel 名，不计 CompiledFxGraph 注释事件。"""
    operation()
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as profile:
        operation()
    torch.cuda.synchronize()
    names = []
    for event in profile.events():
        if event.device_type != torch.autograd.DeviceType.CUDA:
            continue
        if event.name.startswith("## Call CompiledFxGraph"):
            continue
        names.append(event.name)
    return names


def oracle_compatibility(
    tokens: int,
    model_dtype: torch.dtype,
) -> dict:
    """比较 production compile 与独立公式，并返回冻结门限所需指标。"""
    from operators.kv_cache.pytorch import scatter_int8_reference
    from tests.helpers.qk_norm_rope_oracle import qk_norm_rope_oracle

    case = make_baseline_case(tokens, model_dtype, "int8", False)
    q_raw, k_raw, v_raw = case.qkv.split((Q_SIZE, KV_SIZE, KV_SIZE), dim=-1)
    q_raw = q_raw.view(-1, NUM_Q_HEADS, HEAD_DIM)
    k_raw = k_raw.view(-1, NUM_KV_HEADS, HEAD_DIM)
    v_raw = v_raw.view(-1, NUM_KV_HEADS, HEAD_DIM)
    production_q = case.q_norm(q_raw)
    production_k = case.k_norm(k_raw)
    production_q, production_k = case.rotary(
        case.positions, production_q, production_k
    )
    oracle_q, oracle_k = qk_norm_rope_oracle(
        q_raw,
        k_raw,
        case.q_norm.weight,
        case.k_norm.weight,
        case.q_norm.eps,
        case.rotary.cos_sin_cache,
        case.positions,
    )

    production_cache = tuple(
        tensor.clone()
        for tensor in (case.k_cache, case.v_cache, case.k_scales, case.v_scales)
    )
    oracle_cache = tuple(tensor.clone() for tensor in production_cache)
    scatter_int8_reference(
        production_k, v_raw, case.slots, *production_cache
    )
    scatter_int8_reference(oracle_k, v_raw, case.slots, *oracle_cache)
    valid_payload = tokens * NUM_KV_HEADS * HEAD_DIM
    if valid_payload:
        production_payload = production_cache[0].view(-1)[:valid_payload].to(torch.int16)
        oracle_payload = oracle_cache[0].view(-1)[:valid_payload].to(torch.int16)
        payload_diff = (production_payload - oracle_payload).abs()
        max_lsb = int(payload_diff.max().item())
        mismatch_rate = float(torch.count_nonzero(payload_diff).item() / valid_payload)
    else:
        max_lsb = 0
        mismatch_rate = 0.0
    max_abs = max(
        float((production_q - oracle_q).abs().max().item()) if tokens else 0.0,
        float((production_k - oracle_k).abs().max().item()) if tokens else 0.0,
    )
    return {
        "tokens": tokens,
        "model_dtype": str(model_dtype),
        "max_abs": max_abs,
        "q_mismatch_rate": (
            float(torch.count_nonzero(production_q != oracle_q).item() / production_q.numel())
            if production_q.numel()
            else 0.0
        ),
        "k_mismatch_rate": (
            float(torch.count_nonzero(production_k != oracle_k).item() / production_k.numel())
            if production_k.numel()
            else 0.0
        ),
        "int8_max_lsb": max_lsb,
        "int8_payload_mismatch_rate": mismatch_rate,
    }


def _captured_replay(operation: Callable[[], torch.Tensor]) -> Callable[[], None]:
    operation()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        operation()

    def replay() -> None:
        graph.replay()

    # 闭包持有 graph，直到本格计时与 profiler 全部完成。
    return replay


def benchmark_path_cell(
    path: str,
    execution: str,
    tokens: int,
    model_dtype: torch.dtype,
    kv_mode: str,
    with_score: bool,
    store_backend: str = "cuda",
    *,
    warmup: int,
    repeats: int,
) -> dict:
    """测量 baseline/fused 在 eager launch 或 CUDA graph replay 下的一格。"""
    case = make_baseline_case(tokens, model_dtype, kv_mode, with_score)
    if path == "baseline":
        operation = baseline_operation(case, kv_mode, store_backend)
    elif path == "fused":
        operation = fused_operation(case)
    else:
        raise ValueError(f"未知 benchmark path: {path!r}")
    if execution == "cudagraph":
        measured = _captured_replay(operation)
    elif execution == "eager":
        measured = operation
    else:
        raise ValueError(f"未知 execution: {execution!r}")

    measured()
    torch.cuda.synchronize()
    kernels = cuda_kernel_names(measured) if tokens else []
    timing = measure_cuda_us(measured, warmup=warmup, repeats=repeats)
    ordered = sorted(timing.samples_us)
    p99 = ordered[max(0, math.ceil(0.99 * len(ordered)) - 1)]
    return {
        "path": path,
        "tokens": tokens,
        "model_dtype": str(model_dtype),
        "kv_mode": kv_mode,
        "score": with_score,
        "store_backend": store_backend,
        "execution": execution,
        "median_us": timing.median_us,
        "p90_us": timing.p90_us,
        "p99_us": p99,
        "samples_us": list(timing.samples_us),
        "kernel_count": len(kernels),
        "kernel_names": kernels,
    }


def benchmark_pair_cell(
    execution: str,
    tokens: int,
    model_dtype: torch.dtype,
    kv_mode: str,
    with_score: bool,
    store_backend: str = "cuda",
    *,
    warmup: int,
    repeats: int,
) -> tuple[dict, dict]:
    """同一轮交替测 baseline/fused，消除跨 cell 时钟与热状态漂移。"""
    operations = {}
    for path in ("baseline", "fused"):
        case = make_baseline_case(tokens, model_dtype, kv_mode, with_score)
        operation = (
            baseline_operation(case, kv_mode, store_backend)
            if path == "baseline"
            else fused_operation(case)
        )
        operations[path] = (
            _captured_replay(operation) if execution == "cudagraph" else operation
        )
    for _ in range(warmup):
        operations["baseline"]()
        operations["fused"]()
    torch.cuda.synchronize()

    events = {"baseline": [], "fused": []}
    for _ in range(repeats):
        for path in ("baseline", "fused"):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            operations[path]()
            end.record()
            events[path].append((start, end))
    torch.cuda.synchronize()

    rows = []
    for path in ("baseline", "fused"):
        samples = [start.elapsed_time(end) * 1_000.0 for start, end in events[path]]
        timing = summarize_samples_us(samples)
        ordered = sorted(timing.samples_us)
        kernels = cuda_kernel_names(operations[path]) if tokens else []
        rows.append(
            {
                "path": path,
                "tokens": tokens,
                "model_dtype": str(model_dtype),
                "kv_mode": kv_mode,
                "score": with_score,
                "store_backend": store_backend,
                "execution": execution,
                "median_us": timing.median_us,
                "p90_us": timing.p90_us,
                "p99_us": ordered[max(0, math.ceil(0.99 * len(ordered)) - 1)],
                "samples_us": list(timing.samples_us),
                "kernel_count": len(kernels),
                "kernel_names": kernels,
            }
        )
    return rows[0], rows[1]


def benchmark_cell(
    tokens: int,
    model_dtype: torch.dtype,
    kv_mode: str,
    with_score: bool,
    *,
    warmup: int,
    repeats: int,
) -> dict:
    """兼容 Change 0 调用点：测一格 eager production baseline。"""
    row = benchmark_path_cell(
        "baseline",
        "eager",
        tokens,
        model_dtype,
        kv_mode,
        with_score,
        warmup=warmup,
        repeats=repeats,
    )
    row.pop("path")
    return row


def evaluate_performance_gates(rows: list[dict]) -> dict:
    """按 spec §1.3 检查 launch、小 batch 1.3x 与大 M 3% 回归门槛。"""
    indexed = {
        (
            row["tokens"],
            row["model_dtype"],
            row["kv_mode"],
            row["score"],
            row["store_backend"],
            row["execution"],
            row["path"],
        ): row
        for row in rows
    }
    cells = sorted({key[:-1] for key in indexed})
    failures = []
    speedups = []
    for cell in cells:
        baseline = indexed[cell + ("baseline",)]
        fused = indexed[cell + ("fused",)]
        speedup = baseline["median_us"] / fused["median_us"]
        speedups.append(speedup)
        if cell[0] > 0 and fused["kernel_count"] != 1:
            failures.append({"cell": cell, "reason": "fused_launch_count", "actual": fused["kernel_count"]})
        if cell[0] <= 8 and speedup < 1.3:
            failures.append({"cell": cell, "reason": "small_batch_speedup", "actual": speedup})
        if cell[0] >= 16 and speedup < 1.0 / 1.03:
            failures.append({"cell": cell, "reason": "large_batch_regression", "actual": speedup})
    return {
        "passed": not failures,
        "num_cells": len(cells),
        "min_speedup": min(speedups) if speedups else None,
        "max_speedup": max(speedups) if speedups else None,
        "failures": failures,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", default="1,2,4,8,16,32,64,128,256,512")
    parser.add_argument("--dtypes", default="float16,bfloat16")
    parser.add_argument("--kv-modes", default="int8,fp8")
    parser.add_argument("--scores", default="off,on")
    parser.add_argument("--store-backends", default="triton,cuda")
    parser.add_argument("--executions", default="eager,cudagraph")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats <= 0:
        parser.error("warmup 必须非负且 repeats 必须为正")

    tokens = [int(value) for value in args.tokens.split(",")]
    dtypes = [_dtype_from_name(value) for value in args.dtypes.split(",")]
    kv_modes = args.kv_modes.split(",")
    scores = [value == "on" for value in args.scores.split(",")]
    store_backends = args.store_backends.split(",")
    executions = args.executions.split(",")
    rows = []
    for token_count in tokens:
        for dtype in dtypes:
            for kv_mode in kv_modes:
                for with_score in scores:
                    for store_backend in store_backends:
                        for execution in executions:
                            pair = benchmark_pair_cell(
                                execution,
                                token_count,
                                dtype,
                                kv_mode,
                                with_score,
                                store_backend,
                                warmup=args.warmup,
                                repeats=args.repeats,
                            )
                            rows.extend(pair)
                            for row in pair:
                                print(json.dumps(row, ensure_ascii=False), flush=True)

    gates = evaluate_performance_gates(rows)
    print("PERFORMANCE_GATES " + json.dumps(gates, ensure_ascii=False), flush=True)
    if args.json:
        dataset_identity = {
            "seed": SEED,
            "generator": "torch.randn",
            "qkv_geometry": [NUM_Q_HEADS, NUM_KV_HEADS, HEAD_DIM],
            "positions": "arange_mod_4096",
            "slots": "arange",
        }
        write_result_document(
            args.json,
            rows,
            config={
                "benchmark": "decode_qkv_fusion",
                "tokens": tokens,
                "dtypes": [str(value) for value in dtypes],
                "kv_modes": kv_modes,
                "scores": scores,
                "store_backends": store_backends,
                "executions": executions,
                "paths": ["baseline", "fused"],
                "geometry": {
                    "q_heads": NUM_Q_HEADS,
                    "kv_heads": NUM_KV_HEADS,
                    "head_dim": HEAD_DIM,
                    "block_size": BLOCK_SIZE,
                },
                "thresholds": {
                    "qk_atol": {str(key): value for key, value in QK_ATOL.items()},
                    "int8_max_lsb": INT8_MAX_LSB,
                    "fp8_max_mismatch_rate": FP8_MAX_MISMATCH_RATE,
                },
                "seed": SEED,
            },
            dataset_fingerprint=fingerprint_dataset([dataset_identity]),
            warmup=args.warmup,
            repeats=args.repeats,
        )
    return 0 if gates["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
