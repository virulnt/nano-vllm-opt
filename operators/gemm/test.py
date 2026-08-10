#!/usr/bin/env python3
"""gemm operator 的四 backend correctness 入口（可直接运行）。第五个 backend
`cute/` 不接入本 CLI，其正确性对拍在 `tests/kernels/test_int8_gemm.py`。

    uv run python operators/gemm/test.py
    uv run python operators/gemm/test.py --backends pytorch,triton

判据是 `operators.gemm.pytorch.reference_int8_gemm`——float64 精确整数参考（见该模块
docstring）。triton/cuda/cutlass 三方各自独立与它对齐，不互相当 oracle
（`.claude/rules/kernels.md`）。

误差用 `relative_error`（按 ``max|expected|`` 归一的最大绝对误差）。int32 累加在三方
之间是逐位精确的，唯一的差异来源是 fp16/bf16 输出转换的舍入，量级远小于
``5e-3``——门限留了充分余量给不同 tile 配置下累加顺序造成的浮点误差抖动，不是在放宽
正确性标准。

``K`` 非 16 元素整除的边界：`cuda`（dp4a blocktiling）在 `pack_int8x4` 里逐字节 mask 尾部，
支持任意 K，走数值对拍；`cutlass`（EVT + 128-bit 向量化访存）要求 K 是 16 元素的整数倍
（tensor core int8 mma 的对齐约束，与 vLLM 等生产 CUTLASS kernel 一致），非对齐 K 必须
显式报错——这不是没做完，是这条路线的真实约束，用例验证的是"报错"而不是"凑合出数"。
Qwen3-4B 的全部实际 K（2560/4096/9728）都是 16 的整数倍，不受影响。
"""

from __future__ import annotations

import sys
from pathlib import Path

# 与 operators/mini_flash_attention/test.py 同样的理由：脚本目录里有名为 `triton`/`cutlass` 的
# 子包，留在 sys.path[0] 会遮蔽真正的 Triton/CUTLASS 相关顶层包。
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
from operators.gemm.pytorch import reference_int8_gemm  # noqa: E402
from operators.gemm.triton import int8_gemm as int8_gemm_triton  # noqa: E402

DEV = "cuda"
REL_TOL = 5e-3


def _make_int8(shape: tuple[int, int], kind: str = "normal", seed: int = 0) -> torch.Tensor:
    torch.manual_seed(seed)
    if kind == "normal":
        return torch.randint(-127, 128, shape, dtype=torch.int8, device=DEV)
    if kind == "zero":
        return torch.zeros(shape, dtype=torch.int8, device=DEV)
    if kind == "extreme":
        # 覆盖 int8 的非对称范围：-128 没有对应的 +128，是最容易漏掉符号扩展 bug 的取值。
        x = torch.full(shape, 127, dtype=torch.int8, device=DEV)
        if shape[1] > 1:
            x[:, ::2] = -128
        return x
    raise ValueError(kind)


def _make_scale(n: int, kind: str = "normal", seed: int = 1) -> torch.Tensor:
    # 量级贴近真实 W8A8 校准值（现有 tests/kernels/test_int8_gemm.py 用的就是这个范围）：
    # 太大的 scale 乘上 K=9728 时的累加量级会把 fp16 输出直接顶到 inf，那是测试数据
    # 失真，不是在测反量化正确性。
    torch.manual_seed(seed)
    if kind == "normal":
        return (torch.rand(n, device=DEV) * 0.02 + 1e-3).float()
    if kind == "tiny":
        return torch.full((n,), 1e-6, device=DEV, dtype=torch.float32)
    if kind == "large":
        return torch.full((n,), 0.1, device=DEV, dtype=torch.float32)
    raise ValueError(kind)


def _check(report: Report, name: str, got: torch.Tensor, expected: torch.Tensor,
           tol: float = REL_TOL) -> None:
    if tuple(got.shape) != tuple(expected.shape):
        report.add(f"{name} [shape]", 1.0, 0.0,
                   detail=f"{tuple(got.shape)} vs {tuple(expected.shape)}")
        return
    if got.dtype != expected.dtype:
        report.add(f"{name} [dtype]", 1.0, 0.0, detail=f"{got.dtype} vs {expected.dtype}")
        return
    if expected.numel() == 0:
        report.add(f"{name} [empty]", 0.0, 0.0)
        return
    report.add(name, relative_error(got, expected), tol)


def _numeric_cases(report: Report, label: str, fn, misaligned_k_raises: bool = False) -> None:
    # K 覆盖 Qwen3-4B 的 hidden(2560)、o_proj 输入(4096)、down_proj 输入(9728)。
    for dtype in (torch.float16, torch.bfloat16):
        for m in (0, 1, 8, 33):
            for k in (2560, 4096, 9728):
                n = 512
                a = _make_int8((m, k))
                b = _make_int8((n, k))
                a_scale = _make_scale(m)
                b_scale = _make_scale(n)
                got = fn(a, b, a_scale, b_scale, dtype)
                expected = reference_int8_gemm(a, b, a_scale, b_scale, dtype)
                _check(report, f"{label} {dtype_tag(dtype)} M={m} K={k}", got, expected)

    # 数值边界：全零、int8 非对称极值、极小/极大 scale。
    m, n, k = 8, 256, 1024
    for dtype in (torch.float16, torch.bfloat16):
        for kind in ("zero", "extreme"):
            a = _make_int8((m, k), kind)
            b = _make_int8((n, k), kind)
            a_scale = _make_scale(m)
            b_scale = _make_scale(n)
            got = fn(a, b, a_scale, b_scale, dtype)
            expected = reference_int8_gemm(a, b, a_scale, b_scale, dtype)
            _check(report, f"{label} boundary {kind} {dtype_tag(dtype)}", got, expected)
        # 只在 a_scale 一侧注入极端值，b_scale 维持正常量级：真实校准里两侧 scale
        # 独立标定，同时把两侧都推向极端不是有意义的场景，只会把乘积顶穿 fp16
        # 动态范围（这是失真的测试数据，不是在测反量化正确性）。
        for kind in ("tiny", "large"):
            a = _make_int8((m, k))
            b = _make_int8((n, k))
            a_scale = _make_scale(m, kind)
            b_scale = _make_scale(n)
            got = fn(a, b, a_scale, b_scale, dtype)
            expected = reference_int8_gemm(a, b, a_scale, b_scale, dtype)
            _check(report, f"{label} boundary scale-{kind} {dtype_tag(dtype)}", got, expected)

    # 非 tile 整除边界：K 不是 16/4 的整数倍。
    for k in (999, 1023, 33, 17):
        a = _make_int8((4, k))
        b = _make_int8((64, k))
        a_scale = _make_scale(4)
        b_scale = _make_scale(64)
        if misaligned_k_raises:
            raised = False
            try:
                fn(a, b, a_scale, b_scale, torch.float16)
            except RuntimeError:
                raised = True
            report.add(f"{label} 非整除 K={k} 显式报错", 0.0 if raised else 1.0, 0.5)
        else:
            got = fn(a, b, a_scale, b_scale, torch.float16)
            expected = reference_int8_gemm(a, b, a_scale, b_scale, torch.float16)
            _check(report, f"{label} 非整除 K={k}", got, expected)


def _error_paths(report: Report, label: str, fn) -> None:
    """不支持的输入必须报错，而不是悄悄转换或走别的 backend。"""
    with report.guard(f"{label} 错误路径"):
        m, n, k = 4, 64, 128
        a = _make_int8((m, k))
        b = _make_int8((n, k))
        a_scale = _make_scale(m)
        b_scale = _make_scale(n)
        checks = [
            ("fp16 a 被拒绝", lambda: fn(a.half(), b, a_scale, b_scale, torch.float16)),
            ("K 不匹配被拒绝", lambda: fn(a, _make_int8((n, k + 8)), a_scale, b_scale, torch.float16)),
        ]
        for name, call in checks:
            raised = False
            try:
                call()
            except (AssertionError, RuntimeError, TypeError, ValueError):
                raised = True
            report.add(f"{label} {name}", 0.0 if raised else 1.0, 0.5)


def _graph_replay(report: Report, label: str, fn) -> None:
    """CUDA graph capture/replay：捕获期不得有 host 同步或 `.item()`。

    换静态输入后 replay 必须与 eager 逐位一致——地址不稳定会表现为两者不符。
    """
    with report.guard(f"{label} CUDA graph"):
        m, n, k = 16, 512, 2560
        torch.manual_seed(13)
        static_a = _make_int8((m, k), seed=13)
        static_b = _make_int8((n, k), seed=14)
        a_scale = _make_scale(m)
        b_scale = _make_scale(n)

        # JIT / extension 编译必须在 capture 之外完成。
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                fn(static_a, static_b, a_scale, b_scale, torch.float16)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_out = fn(static_a, static_b, a_scale, b_scale, torch.float16)

        for seed in range(3):
            new_a = _make_int8((m, k), seed=seed + 100)
            new_b = _make_int8((n, k), seed=seed + 200)
            static_a.copy_(new_a)
            static_b.copy_(new_b)
            graph.replay()
            torch.cuda.synchronize()
            eager_out = fn(new_a, new_b, a_scale, b_scale, torch.float16)
            report.add(f"{label} graph replay seed={seed}",
                       float((graph_out.float() - eager_out.float()).abs().max()), 0.0)


def main() -> int:
    parser = make_arg_parser("operators.gemm 四 backend correctness")
    parser.set_defaults(backends="pytorch,triton,cuda,cutlass")
    args = parser.parse_args()
    backends = selected(args)

    report = Report("operators.gemm correctness")
    if not require_cuda(report):
        return report.summary(allow_skip=args.allow_skip)

    if "triton" in backends:
        with report.guard("triton"):
            _numeric_cases(report, "triton", int8_gemm_triton)
        _error_paths(report, "triton", int8_gemm_triton)
        _graph_replay(report, "triton", int8_gemm_triton)

    if "cuda" in backends:
        from operators.gemm.cuda import int8_gemm as int8_gemm_cuda, load_extension

        if try_load(report, load_extension, "operators.gemm.cuda extension"):
            fn = lambda a, b, as_, bs, dt: int8_gemm_cuda(a, b, as_, bs, dt)  # noqa: E731
            with report.guard("cuda"):
                _numeric_cases(report, "cuda", fn)
            _error_paths(report, "cuda", fn)
            _graph_replay(report, "cuda", fn)

    if "cutlass" in backends:
        from operators.gemm.cutlass import int8_gemm as int8_gemm_cutlass
        from operators.gemm.cutlass import load_extension as load_cutlass_extension

        if try_load(report, load_cutlass_extension, "operators.gemm.cutlass extension"):
            with report.guard("cutlass"):
                _numeric_cases(report, "cutlass", int8_gemm_cutlass, misaligned_k_raises=True)
            _error_paths(report, "cutlass", int8_gemm_cutlass)
            _graph_replay(report, "cutlass", int8_gemm_cutlass)

    return report.summary(allow_skip=args.allow_skip)


if __name__ == "__main__":
    raise SystemExit(main())
