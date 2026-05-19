#!/usr/bin/env python3
"""Commit 0B——FP8 矩阵乘硬件与核可行性闸门（探索性，不落 `results/`）。

见 `.superpowers/specs/2026-08-18-w8a8-fp8-runtime-design.md` §8 Commit 0B。
本脚本只回答三个可证伪问题，原样打印实测数字或报错原文，不做建议：

1. 闸门 A：`torch._scaled_mm` 在 sm_89 + torch 2.10 能否跑逐行 `scale_a[M,1]` ×
   逐列 `scale_b[1,N]`（对应设计里的"后端 A"）；
2. 闸门 A：Triton `tl.dot` 输入 `float8_e4m3fn` / `float8_e5m2` 能否在 sm_89 编译执行
   （对应"后端 B"的地基；这里只测原始 `tl.dot` 吞吐，不含设计要求的融合尾声——
   融合尾声是 Commit 4 的实现范围）；
3. 闸门 B/C：真实 qkv/o/gate_up/down 形状 × `M∈{1,8,64,512,4096}` 的 bf16/int8/FP8
   吞吐对比。

判据（原样照抄 spec，不在这里下结论）：
    A：后端 A、B 都无法执行原生 FP8 矩阵乘                 → 停止
    B：所有 M>=64（prefill）形状 FP8 都不优于 bf16          → 停止运行时优化线
    C：FP8 不优于 INT8                                      → 不停止，记录 trade-off

用法：
    uv run python benchmarks/fp8_gemm_probe.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from operators._harness import environment_manifest, time_op  # noqa: E402
from operators.gemm.triton import int8_gemm as int8_gemm_triton  # noqa: E402

DEV = "cuda"

# Qwen3-4B 四类线性层：(projection, N 输出通道, K 输入通道)，与
# operators/gemm/benchmark.py 的 QWEN3_4B_SHAPES 同一事实源（hidden=2560,
# intermediate=9728, q=32*128=4096, kv=8*128=1024）。
QWEN3_4B_SHAPES = (
    ("qkv_proj", 6144, 2560),
    ("o_proj", 2560, 4096),
    ("gate_up_proj", 19456, 2560),
    ("down_proj", 2560, 9728),
)
M_VALUES = (1, 8, 64, 512, 4096)
WARMUP = 20
REPEAT = 100


def _tflops(m: int, n: int, k: int, ms: float) -> float:
    return (2.0 * m * n * k) / (ms * 1e-3) / 1e12


def gate_scaled_mm_row_col() -> bool:
    """闸门 A 上半：torch._scaled_mm 是否支持逐行 × 逐列缩放。

    `_scaled_mm` 要求 A 行主序、B 列主序（cuBLASLt 约束），标准 nn.Linear 权重
    `[N,K]` 行主序转置后天然满足；这不是巧合，是 `A @ W.T` 场景下唯一可行的存储。
    """
    print("=== 闸门 A 上半：torch._scaled_mm 逐行 x 逐列缩放 (sm_89) ===")
    try:
        m, k, n = 64, 256, 128
        a = torch.randn(m, k, device=DEV, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        w = torch.randn(n, k, device=DEV, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        b = w.t()  # [K,N] 列主序（stride[0]==1）
        scale_a = torch.ones(m, 1, device=DEV, dtype=torch.float32)
        scale_b = torch.ones(1, n, device=DEV, dtype=torch.float32)
        out = torch._scaled_mm(a, b, scale_a=scale_a, scale_b=scale_b, out_dtype=torch.bfloat16)
        assert tuple(out.shape) == (m, n)
        print(f"  可行：out.shape={tuple(out.shape)} out.dtype={out.dtype}")
        return True
    except Exception as exc:  # noqa: BLE001 -- 探针需要原样落盘报错文本
        print(f"  不可行：{exc!r}")
        return False


def gate_triton_fp8_dot() -> bool:
    """闸门 A 下半：Triton tl.dot 对 float8_e4m3fn / float8_e5m2 能否在 sm_89 编译执行。"""
    print("=== 闸门 A 下半：Triton tl.dot fp8 输入 (sm_89) ===")
    import triton
    import triton.language as tl

    @triton.jit
    def _fp8_dot_kernel(a_ptr, b_ptr, c_ptr, M, N, K,
                         BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        a_ptrs = a_ptr + offs_m[:, None] * K + offs_k[None, :]
        b_ptrs = b_ptr + offs_k[:, None] * N + offs_n[None, :]
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc = tl.dot(a, b, acc)
        c_ptrs = c_ptr + offs_m[:, None] * N + offs_n[None, :]
        tl.store(c_ptrs, acc.to(tl.float32))

    any_ok = False
    for dtype_name, torch_dtype in (
        ("float8_e4m3fn", torch.float8_e4m3fn),
        ("float8_e5m2", torch.float8_e5m2),
    ):
        try:
            m, k, n = 64, 64, 64
            a = torch.randn(m, k, device=DEV).to(torch_dtype)
            b = torch.randn(k, n, device=DEV).to(torch_dtype)
            c = torch.empty(m, n, device=DEV, dtype=torch.float32)
            _fp8_dot_kernel[(1, 1)](a, b, c, m, n, k, BLOCK_M=m, BLOCK_N=n, BLOCK_K=k)
            torch.cuda.synchronize()
            ref = a.float() @ b.float()
            err = (c - ref).abs().max().item()
            print(f"  {dtype_name}: 可行，max_abs_err_vs_fp32_ref={err:.6f}")
            any_ok = True
        except Exception as exc:  # noqa: BLE001
            print(f"  {dtype_name}: 不可行：{exc!r}")
    return any_ok


def _bf16_call(a_bf16: torch.Tensor, w_bf16: torch.Tensor):
    return lambda: torch.nn.functional.linear(a_bf16, w_bf16)


def _int8_call(a_q: torch.Tensor, w_q: torch.Tensor, a_scale: torch.Tensor, w_scale: torch.Tensor):
    return lambda: int8_gemm_triton(a_q, w_q, a_scale, w_scale, out_dtype=torch.bfloat16)


def _fp8_scaled_mm_call(a_q, b_col, scale_a, scale_b):
    return lambda: torch._scaled_mm(a_q, b_col, scale_a=scale_a, scale_b=scale_b, out_dtype=torch.bfloat16)


def throughput_matrix(scaled_mm_ok: bool) -> list[dict]:
    print("\n=== 闸门 B/C：真实形状 x M 吞吐矩阵 (bf16 / int8 / FP8 后端A) ===")
    records: list[dict] = []
    torch.manual_seed(0)
    for projection, n, k in QWEN3_4B_SHAPES:
        print(f"--- {projection}  N={n} K={k} ---")
        w_bf16 = torch.randn(n, k, device=DEV, dtype=torch.bfloat16)
        w_q_int8 = torch.randint(-127, 128, (n, k), dtype=torch.int8, device=DEV)
        w_scale_int8 = (torch.rand(n, device=DEV) * 0.02 + 1e-3).float()
        w_fp8 = w_bf16.to(torch.float8_e4m3fn)
        w_fp8_col = w_fp8.t() if scaled_mm_ok else None  # [K,N] 列主序
        w_scale_fp8 = torch.full((1, n), 1e-2, device=DEV, dtype=torch.float32)

        for m in M_VALUES:
            a_bf16 = torch.randn(m, k, device=DEV, dtype=torch.bfloat16)
            a_q_int8 = torch.randint(-127, 128, (m, k), dtype=torch.int8, device=DEV)
            a_scale_int8 = (torch.rand(m, device=DEV) * 0.02 + 1e-3).float()
            a_fp8 = a_bf16.to(torch.float8_e4m3fn)
            a_scale_fp8 = torch.full((m, 1), 1e-2, device=DEV, dtype=torch.float32)

            row = {"projection": projection, "M": m, "N": n, "K": k}
            for backend, call in (
                ("bf16", _bf16_call(a_bf16, w_bf16)),
                ("int8", _int8_call(a_q_int8, w_q_int8, a_scale_int8, w_scale_int8)),
            ):
                stats = time_op(call, WARMUP, REPEAT)
                row[f"{backend}_ms"] = stats["median_ms"]
                row[f"{backend}_tflops"] = _tflops(m, n, k, stats["median_ms"])
            if scaled_mm_ok:
                stats = time_op(
                    _fp8_scaled_mm_call(a_fp8, w_fp8_col, a_scale_fp8, w_scale_fp8),
                    WARMUP, REPEAT,
                )
                row["fp8_scaled_mm_ms"] = stats["median_ms"]
                row["fp8_scaled_mm_tflops"] = _tflops(m, n, k, stats["median_ms"])
            print(
                f"  M={m:<5d} bf16={row['bf16_tflops']:7.2f} TFLOPs/s  "
                f"int8={row['int8_tflops']:7.2f} TFLOPs/s  "
                + (f"fp8={row['fp8_scaled_mm_tflops']:7.2f} TFLOPs/s" if scaled_mm_ok else "fp8=不可用")
            )
            records.append(row)
        print()
    return records


def main() -> int:
    if not torch.cuda.is_available():
        print("需要 CUDA 设备才能测量；没有可用 GPU，退出。")
        return 2

    manifest = environment_manifest()
    print("=== 环境 ===")
    for key, value in manifest.items():
        print(f"  {key}: {value}")
    print(f"  device capability: {torch.cuda.get_device_capability()}")
    print()

    scaled_mm_ok = gate_scaled_mm_row_col()
    print()
    triton_fp8_ok = gate_triton_fp8_dot()
    print()

    if not scaled_mm_ok and not triton_fp8_ok:
        print("闸门 A 触发：后端 A、后端 B 均无法在 sm_89 执行原生 FP8 矩阵乘。按 spec 停止。")
        return 1

    records = throughput_matrix(scaled_mm_ok)

    prefill_rows = [r for r in records if r["M"] >= 64 and "fp8_scaled_mm_tflops" in r]
    gate_b_triggered = bool(prefill_rows) and all(
        r["fp8_scaled_mm_tflops"] <= r["bf16_tflops"] for r in prefill_rows
    )
    gate_c_rows = [r for r in records if "fp8_scaled_mm_tflops" in r]
    gate_c_triggered = bool(gate_c_rows) and all(
        r["fp8_scaled_mm_tflops"] <= r["int8_tflops"] for r in gate_c_rows
    )

    print("=== 闸门结论（原样陈述，不外推）===")
    print(f"  闸门 A：{'未触发（至少一个后端可行）' if (scaled_mm_ok or triton_fp8_ok) else '触发'}")
    print(f"  闸门 B：{'触发——所有 prefill 形状 FP8 均不优于 bf16' if gate_b_triggered else '未触发'}")
    print(f"  闸门 C：{'触发——FP8 全面不优于 INT8（不停止，记录 trade-off）' if gate_c_triggered else '未触发'}")

    return 1 if gate_b_triggered else 0


if __name__ == "__main__":
    raise SystemExit(main())
