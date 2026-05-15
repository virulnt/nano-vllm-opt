#!/usr/bin/env python3
"""w4a16 operator 的 backend correctness 入口（可直接运行）。

    uv run python operators/w4a16/test.py
    uv run python operators/w4a16/test.py --backends pytorch,triton

判据是 `operators.w4a16.pytorch` 里由数据契约（LSB-first int4 packing、零点固定 8、
分组反量化）直接算出的 float64 期望值。triton 独立与它对齐，不把自己的解包写法当
oracle（`.claude/rules/kernels.md`）。

误差怎么看：这是 fp16/bf16 matmul，不是量化输出，用相对最大绝对误差
（`operators._harness.relative_error`）而不是 LSB 计数。triton kernel 用 fp32
累加、按输出 dtype 落盘，bf16 输出的相对误差量级明显大于 fp16（尾数位数少），
门限按 dtype 分别设置，取值见下方常量的注释。
"""

from __future__ import annotations

import sys
from pathlib import Path

# 脚本目录下有名为 `triton` 的子包，留在 sys.path[0] 会遮蔽真正的 Triton。
sys.path[0] = str(Path(__file__).resolve().parents[2])

import torch  # noqa: E402

from operators._harness import (  # noqa: E402
    Report,
    dtype_tag,
    make_arg_parser,
    relative_error,
    require_cuda,
    selected,
    try_load,
)
from operators.w4a16.pytorch import w4a16_gemm_reference  # noqa: E402
from operators.w4a16.triton import w4a16_gemm as w4a16_triton  # noqa: E402

DEV = "cuda"
GROUP_SIZE = 128

# Qwen3-4B 的四类线性层：(名称, N 输出通道, K 输入通道)，K 均整除 group_size=128。
QWEN3_4B_SHAPES = [
    ("qkv_proj", (32 + 8 + 8) * 128, 2560),
    ("o_proj", 2560, 32 * 128),
    ("gate_up_proj", 2 * 9728, 2560),
    ("down_proj", 2560, 9728),
]

# fp32 累加、fp16 输出：实测最大相对误差量级 ~1e-3（见运行输出），留 3 倍余量。
REL_TOL_FP16 = 4e-3
# bf16 尾数只有 7 位，量化到 bf16 本身引入的相对误差比 fp16 大一个量级。
REL_TOL_BF16 = 3e-2


def _pack_int4(nibbles: torch.Tensor) -> torch.Tensor:
    """把 ``[K, N]``（取值 0..15）打包成 ``[K // 8, N]`` int32，低位优先。

    先在 int64 下累加各 nibble 的移位值（无溢出风险），再截断到 int32——这一步依赖
    PyTorch 整数 dtype cast 是按位截断而非饱和，用下面的 roundtrip 自检验证这个假设。
    """
    k, n = nibbles.shape
    view = nibbles.reshape(k // 8, 8, n).to(torch.int64)
    shifts = (torch.arange(8, device=nibbles.device, dtype=torch.int64) * 4).view(1, 8, 1)
    packed64 = (view << shifts).sum(dim=1)
    return packed64.to(torch.int32)


def _make_weight(k: int, n: int, dtype: torch.dtype, seed: int, group_size: int = GROUP_SIZE):
    """随机生成一组 ``(qweight, scales)``，nibble 覆盖整个 ``[0, 15]`` 取值范围。"""
    torch.manual_seed(seed)
    nibbles = torch.randint(0, 16, (k, n), device=DEV, dtype=torch.int64)
    qweight = _pack_int4(nibbles)
    scales = (torch.rand(k // group_size, n, device=DEV, dtype=torch.float32) * 0.1 + 0.01).to(dtype)
    return qweight, scales


def _check_roundtrip(report: Report) -> None:
    """打包自检：解包 `_pack_int4` 的输出应精确还原原始 nibble。"""
    torch.manual_seed(0)
    nibbles = torch.randint(0, 16, (256, 4), device=DEV, dtype=torch.int64)
    qweight = _pack_int4(nibbles)
    k8 = qweight.shape[0]
    shifts = torch.arange(8, device=DEV, dtype=torch.int64) * 4
    unpacked = ((qweight.to(torch.int64)[:, None, :] >> shifts[None, :, None]) & 0xF).reshape(256, 4)
    mismatch = int((unpacked != nibbles).sum())
    report.add("pack/unpack roundtrip 自检", float(mismatch), 0.0)


def _numeric_cases(report: Report, label: str, fn) -> None:
    for dtype in (torch.float16, torch.bfloat16):
        tol = REL_TOL_FP16 if dtype == torch.float16 else REL_TOL_BF16
        for name, n, k in QWEN3_4B_SHAPES:
            qweight, scales = _make_weight(k, n, dtype, seed=hash((name, dtype)) & 0xFFFF)
            for m in (0, 1, 8, 33):
                torch.manual_seed(1)
                x = (torch.randn(m, k, device=DEV, dtype=torch.float32) * 0.5).to(dtype)
                got = fn(x, qweight, scales, GROUP_SIZE)
                exp = w4a16_gemm_reference(x, qweight, scales, GROUP_SIZE)
                err = relative_error(got, exp) if m > 0 else 0.0
                report.add(
                    f"{label} {name} {dtype_tag(dtype)} M={m}", err, tol,
                    detail=f"shape={tuple(got.shape)}",
                )

    # 边界：极值 nibble（全 0000 / 全 1111，对应反量化后的 -8 / 7）、极小与较大 scale。
    for dtype in (torch.float16, torch.bfloat16):
        tol = REL_TOL_FP16 if dtype == torch.float16 else REL_TOL_BF16
        k, n = 1024, 256
        torch.manual_seed(2)
        x = (torch.randn(8, k, device=DEV, dtype=torch.float32) * 0.5).to(dtype)
        for kind, nibble_val in (("nibble_min", 0), ("nibble_max", 15)):
            qweight = _pack_int4(torch.full((k, n), nibble_val, device=DEV, dtype=torch.int64))
            scales = torch.full((k // GROUP_SIZE, n), 0.05, device=DEV, dtype=dtype)
            got = fn(x, qweight, scales, GROUP_SIZE)
            exp = w4a16_gemm_reference(x, qweight, scales, GROUP_SIZE)
            report.add(f"{label} boundary {kind} {dtype_tag(dtype)}", relative_error(got, exp), tol)

        for kind, scale_val in (("scale_tiny", 1e-4), ("scale_large", 5.0)):
            qweight, _ = _make_weight(k, n, dtype, seed=3)
            scales = torch.full((k // GROUP_SIZE, n), scale_val, device=DEV, dtype=dtype)
            got = fn(x, qweight, scales, GROUP_SIZE)
            exp = w4a16_gemm_reference(x, qweight, scales, GROUP_SIZE)
            report.add(f"{label} boundary {kind} {dtype_tag(dtype)}", relative_error(got, exp), tol)

    # 非 tile 整除边界：N 不是 cuda backend BLOCK_N(64)/BLOCK_M(32) 的整数倍、
    # group_size 与 cuda backend BLOCK_K(32) 不对齐（一个 K-tile 内跨多个 group
    # 边界）。triton 的 tile 大小不同，这条对它只是常规形状，一并跑没有额外意义
    # 但也无害。
    for dtype in (torch.float16, torch.bfloat16):
        tol = REL_TOL_FP16 if dtype == torch.float16 else REL_TOL_BF16
        for k, n, group_size, tag in (
            (480, 100, 24, "N 与 group_size 都不对齐 tile"),
            (256, 33, 128, "N 非 tile 整除"),
        ):
            qweight, scales = _make_weight(k, n, dtype, seed=hash((tag, dtype)) & 0xFFFF,
                                          group_size=group_size)
            for m in (1, 8, 33):
                torch.manual_seed(9)
                x = (torch.randn(m, k, device=DEV, dtype=torch.float32) * 0.5).to(dtype)
                got = fn(x, qweight, scales, group_size)
                exp = w4a16_gemm_reference(x, qweight, scales, group_size)
                report.add(f"{label} {tag} {dtype_tag(dtype)} M={m}", relative_error(got, exp), tol)

    # 全零激活：输出必须恒为零（无 NaN/Inf 从零点减法或反量化中泄出）。
    for dtype in (torch.float16, torch.bfloat16):
        qweight, scales = _make_weight(1024, 256, dtype, seed=4)
        x = torch.zeros(4, 1024, device=DEV, dtype=dtype)
        got = fn(x, qweight, scales, GROUP_SIZE)
        report.add(f"{label} 全零激活输出为零 {dtype_tag(dtype)}", float(got.abs().max()), 0.0)

    # 前导维展平：输出恢复原 shape，且与二维展平结果逐位一致。
    qweight, scales = _make_weight(1024, 256, torch.float16, seed=5)
    x = torch.randn(2, 5, 1024, device=DEV, dtype=torch.float16)
    out = fn(x, qweight, scales, GROUP_SIZE)
    out_flat = fn(x.reshape(10, 1024), qweight, scales, GROUP_SIZE)
    ok = tuple(out.shape) == (2, 5, 256) and torch.equal(out.reshape(10, 256), out_flat)
    report.add(f"{label} 前导维展平", 0.0 if ok else 1.0, 0.5, detail=f"out={tuple(out.shape)}")


def _error_paths(report: Report, label: str, fn) -> None:
    """不支持的输入必须报错，而不是悄悄转换。"""
    with report.guard(f"{label} 错误路径"):
        qweight, scales = _make_weight(1024, 256, torch.float16, seed=6)
        checks = [
            ("fp32 激活被拒绝",
             lambda: fn(torch.randn(4, 1024, device=DEV), qweight, scales, GROUP_SIZE)),
            ("K 不匹配被拒绝",
             lambda: fn(torch.randn(4, 512, device=DEV, dtype=torch.float16), qweight, scales, GROUP_SIZE)),
        ]
        for name, call in checks:
            raised = False
            try:
                call()
            except (AssertionError, RuntimeError, TypeError, ValueError):
                raised = True
            report.add(f"{label} {name}", 0.0 if raised else 1.0, 0.5)


def _graph_replay(report: Report, label: str, fn) -> None:
    """CUDA graph capture/replay：捕获期不得有 host 同步或 `.item()`。"""
    with report.guard(f"{label} CUDA graph"):
        qweight, scales = _make_weight(2560, 512, torch.float16, seed=7)
        torch.manual_seed(8)
        static_in = torch.randn(16, 2560, device=DEV, dtype=torch.float16)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                fn(static_in, qweight, scales, GROUP_SIZE)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_out = fn(static_in, qweight, scales, GROUP_SIZE)

        for seed in range(3):
            torch.manual_seed(seed + 10)
            new_in = torch.randn(16, 2560, device=DEV, dtype=torch.float16)
            static_in.copy_(new_in)
            graph.replay()
            torch.cuda.synchronize()
            eager_out = fn(new_in, qweight, scales, GROUP_SIZE)
            report.add(f"{label} graph replay seed={seed}",
                       float((graph_out - eager_out).abs().max()), 0.0)


def main() -> int:
    parser = make_arg_parser("operators.w4a16 backend correctness")
    args = parser.parse_args()
    backends = selected(args)

    report = Report("operators.w4a16 correctness")
    if not require_cuda(report):
        return report.summary(allow_skip=args.allow_skip)

    _check_roundtrip(report)

    if "triton" in backends:
        with report.guard("triton"):
            _numeric_cases(report, "triton", w4a16_triton)
        _error_paths(report, "triton", w4a16_triton)
        _graph_replay(report, "triton", w4a16_triton)

    if "cuda" in backends:
        from operators.w4a16.cuda import load_extension, w4a16_gemm as w4a16_cuda

        if try_load(report, load_extension, "operators.w4a16.cuda extension"):
            with report.guard("cuda"):
                _numeric_cases(report, "cuda", w4a16_cuda)
            _error_paths(report, "cuda", w4a16_cuda)
            _graph_replay(report, "cuda", w4a16_cuda)

    return report.summary(allow_skip=args.allow_skip)


if __name__ == "__main__":
    raise SystemExit(main())
