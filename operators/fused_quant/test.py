#!/usr/bin/env python3
"""fused_quant operator 的三 backend correctness 入口（可直接运行）。

    uv run python operators/fused_quant/test.py
    uv run python operators/fused_quant/test.py --backends pytorch,triton

判据是 `operators.fused_quant.pytorch` 里由公式直接算出的期望值，不调用生产量化 helper
（否则被测核与判据会共享同一套舍入实现，round 模式或 scale 公式写错时两边一起错）。

误差怎么看：这是**量化**输出，比较的不是浮点距离而是
* ``q`` 的 INT8 LSB 差异——只允许因 rsqrt/exp 最后一位不同而落在 .5 舍入边界上的少量元素差 1；
* ``scale`` 的相对误差；
* ``residual_out`` 的最大绝对误差。
因此这里不用统一的相对误差门限，而是分别给三项定界。
"""

from __future__ import annotations

import sys
from pathlib import Path

# 与 operators/mini_flash_attention/test.py 同样的理由：脚本目录里有名为 `triton` 的子包，
# 留在 sys.path[0] 会遮蔽真正的 Triton。
sys.path[0] = str(Path(__file__).resolve().parents[2])

import torch  # noqa: E402

from operators._harness import (  # noqa: E402
    Report,
    dtype_tag,
    make_arg_parser,
    require_cuda,
    selected,
    try_load,
)
from operators.fused_quant.pytorch import (  # noqa: E402
    rmsnorm_quantized_ref,
    silu_and_mul_quantized_ref,
)
from operators.fused_quant.triton import (  # noqa: E402
    rmsnorm_quantized as rmsnorm_triton,
    silu_and_mul_quantized as silu_triton,
)

DEV = "cuda"

# 允许的 INT8 差异：最大 1 个 LSB，且这类元素占比不超过 0.1%。
# 门限来源：rsqrt/exp 在 libdevice 与 ATen 之间可能差 1 ULP，被 `rint` 放大后只可能让
# 恰好落在 x.5 附近的元素跳一格；成片的差异一定是公式或 opmath 口径错了，不是精度。
MAX_LSB = 1
MAX_MISMATCH_RATIO = 1e-3
SCALE_REL_TOL = 1e-5
RESIDUAL_ABS_TOL = 0.0  # residual_out 是纯 FP32 加法后转 dtype，应当逐位一致


def _check(report: Report, name: str, got, expected) -> None:
    q_got, s_got = got[0], got[1]
    q_exp, s_exp = expected[0], expected[1]

    if q_got.shape != q_exp.shape:
        report.add(f"{name} [q shape]", 1.0, 0.0, detail=f"{tuple(q_got.shape)} vs {tuple(q_exp.shape)}")
        return
    if q_got.dtype != torch.int8 or s_got.dtype != torch.float32:
        report.add(f"{name} [dtype]", 1.0, 0.0, detail=f"q={q_got.dtype} scale={s_got.dtype}")
        return

    lsb = (q_got.int() - q_exp.int()).abs()
    max_lsb = int(lsb.max()) if lsb.numel() else 0
    mismatch = int((lsb > 0).sum())
    ratio = mismatch / max(q_got.numel(), 1)

    report.add(
        f"{name} [q lsb]",
        float(max_lsb),
        float(MAX_LSB),
        detail=f"mismatch={mismatch}/{q_got.numel()}",
    )
    report.add(f"{name} [q mismatch ratio]", ratio, MAX_MISMATCH_RATIO)

    denom = s_exp.abs().clamp_min(1e-30)
    scale_rel = float(((s_got - s_exp).abs() / denom).max()) if s_exp.numel() else 0.0
    report.add(f"{name} [scale rel]", scale_rel, SCALE_REL_TOL)

    if len(got) > 2:
        residual_err = float((got[2].float() - expected[2].float()).abs().max())
        report.add(f"{name} [residual]", residual_err, RESIDUAL_ABS_TOL)


def _rmsnorm_cases(report: Report, label: str, fn) -> None:
    torch.manual_seed(11)
    # K 覆盖 Qwen3-4B 的 hidden(2560)、另一档 3584、非 2 次幂小尺寸与奇数。
    for dtype in (torch.float16, torch.bfloat16):
        for m in (0, 1, 8, 33):
            for k in (2560, 3584, 1536, 999):
                x = torch.randn(m, k, device=DEV, dtype=dtype)
                w = torch.randn(k, device=DEV, dtype=dtype)
                _check(
                    report,
                    f"{label} rmsnorm {dtype_tag(dtype)} M={m} K={k}",
                    fn(x, w, 1e-6),
                    rmsnorm_quantized_ref(x, w, 1e-6),
                )

    # residual：None 已在上面覆盖，这里覆盖存在与 strided（非连续行）两种。
    for dtype in (torch.float16, torch.bfloat16):
        x = torch.randn(16, 2560, device=DEV, dtype=dtype)
        w = torch.randn(2560, device=DEV, dtype=dtype)
        res = torch.randn(16, 2560, device=DEV, dtype=dtype)
        _check(
            report,
            f"{label} rmsnorm+residual {dtype_tag(dtype)}",
            fn(x, w, 1e-6, res),
            rmsnorm_quantized_ref(x, w, 1e-6, res),
        )

        # 行 stride 大于 K 的 residual 视图：引擎里 residual 常常是更宽张量的切片。
        wide = torch.randn(16, 2560 * 2, device=DEV, dtype=dtype)
        strided = wide[:, :2560]
        _check(
            report,
            f"{label} rmsnorm+strided residual {dtype_tag(dtype)}",
            fn(x, w, 1e-6, strided),
            rmsnorm_quantized_ref(x, w, 1e-6, strided),
        )

    # 量化边界：全零行、常量行、正负极值、单点 outlier、极小动态范围。
    dtype = torch.float16
    k = 1024
    w = torch.ones(k, device=DEV, dtype=dtype)
    boundary = {
        "all-zero": torch.zeros(4, k, device=DEV, dtype=dtype),
        "constant": torch.full((4, k), 0.5, device=DEV, dtype=dtype),
        "extreme": torch.full((4, k), 60000.0, device=DEV, dtype=dtype),
        "tiny": torch.full((4, k), 1e-5, device=DEV, dtype=dtype),
    }
    outlier = torch.randn(4, k, device=DEV, dtype=dtype) * 1e-3
    outlier[:, 0] = 100.0
    boundary["outlier"] = outlier

    for name, x in boundary.items():
        _check(report, f"{label} rmsnorm boundary {name}", fn(x, w, 1e-6), rmsnorm_quantized_ref(x, w, 1e-6))

    # 全零输入的显式契约：q 全零且 scale == 1.0（不是 eps——FP16 下 1e-8 会下溢成 0）。
    q, scale = fn(torch.zeros(4, k, device=DEV, dtype=dtype), torch.zeros(k, device=DEV, dtype=dtype), 1e-6)
    report.add(f"{label} rmsnorm 全零行 q==0", float(q.abs().max()), 0.0)
    report.add(f"{label} rmsnorm 全零行 scale==1.0", float((scale - 1.0).abs().max()), 0.0)


def _silu_cases(report: Report, label: str, fn) -> None:
    torch.manual_seed(12)
    # K=9728 是 Qwen3-4B 的 intermediate size；777 覆盖非 2 次幂与非对齐尾部。
    for dtype in (torch.float16, torch.bfloat16):
        for m in (0, 1, 8, 33):
            for k in (2560, 9728, 777):
                x = torch.randn(m, 2 * k, device=DEV, dtype=dtype)
                _check(
                    report,
                    f"{label} silu {dtype_tag(dtype)} M={m} K={k}",
                    fn(x),
                    silu_and_mul_quantized_ref(x),
                )

    dtype = torch.float16
    k = 1024
    boundary = {
        "all-zero": torch.zeros(4, 2 * k, device=DEV, dtype=dtype),
        "constant": torch.full((4, 2 * k), 0.5, device=DEV, dtype=dtype),
        "negative": torch.full((4, 2 * k), -20.0, device=DEV, dtype=dtype),
    }
    outlier = torch.randn(4, 2 * k, device=DEV, dtype=dtype) * 1e-3
    outlier[:, 0] = 20.0
    boundary["outlier"] = outlier
    for name, x in boundary.items():
        _check(report, f"{label} silu boundary {name}", fn(x), silu_and_mul_quantized_ref(x))

    q, scale = fn(torch.zeros(4, 2 * k, device=DEV, dtype=dtype))
    report.add(f"{label} silu 全零行 q==0", float(q.abs().max()), 0.0)
    report.add(f"{label} silu 全零行 scale==1.0", float((scale - 1.0).abs().max()), 0.0)

    # 三维输入：前导维必须被展平，scale 形状为 x.shape[:-1]。
    x = torch.randn(3, 5, 2 * 512, device=DEV, dtype=dtype)
    got = fn(x)
    report.add(
        f"{label} silu 前导维展平",
        0.0 if (tuple(got[0].shape) == (3, 5, 512) and tuple(got[1].shape) == (3, 5)) else 1.0,
        0.5,
        detail=f"q={tuple(got[0].shape)} scale={tuple(got[1].shape)}",
    )


def _error_paths(report: Report, label: str, rmsnorm_fn, silu_fn) -> None:
    """不支持的输入必须报错，而不是悄悄转换或走别的 backend。"""
    with report.guard(f"{label} 错误路径"):
        checks = [
            ("fp32 输入被拒绝", lambda: rmsnorm_fn(
                torch.randn(4, 512, device=DEV, dtype=torch.float32),
                torch.randn(512, device=DEV, dtype=torch.float32),
                1e-6,
            )),
            ("CPU 输入被拒绝", lambda: rmsnorm_fn(
                torch.randn(4, 512, dtype=torch.float16),
                torch.randn(512, dtype=torch.float16),
                1e-6,
            )),
            ("silu 奇数末维被拒绝", lambda: silu_fn(
                torch.randn(4, 511, device=DEV, dtype=torch.float16)
            )),
            ("weight 形状不匹配被拒绝", lambda: rmsnorm_fn(
                torch.randn(4, 512, device=DEV, dtype=torch.float16),
                torch.randn(256, device=DEV, dtype=torch.float16),
                1e-6,
            )),
        ]
        for name, call in checks:
            raised = False
            try:
                call()
            except (RuntimeError, TypeError, ValueError):
                raised = True
            report.add(f"{label} {name}", 0.0 if raised else 1.0, 0.5)


def _graph_replay(report: Report, label: str, rmsnorm_fn, silu_fn) -> None:
    """CUDA graph capture/replay。

    捕获期不允许分配 host 数据、同步或读取 GPU 标量——scale 必须整条留在 device 上。
    这里同时验证 replay 的结果与 eager 逐位一致。
    """
    with report.guard(f"{label} CUDA graph"):
        torch.manual_seed(13)
        x = torch.randn(8, 2560, device=DEV, dtype=torch.float16)
        w = torch.randn(2560, device=DEV, dtype=torch.float16)
        eager_q, eager_s = rmsnorm_fn(x, w, 1e-6)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                rmsnorm_fn(x, w, 1e-6)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_q, graph_s = rmsnorm_fn(x, w, 1e-6)
        graph.replay()
        torch.cuda.synchronize()
        report.add(f"{label} rmsnorm graph q", float((graph_q.int() - eager_q.int()).abs().max()), 0.0)
        report.add(f"{label} rmsnorm graph scale", float((graph_s - eager_s).abs().max()), 0.0)

        xs = torch.randn(8, 2 * 1024, device=DEV, dtype=torch.float16)
        eager_q, eager_s = silu_fn(xs)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                silu_fn(xs)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()

        graph2 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph2):
            graph_q, graph_s = silu_fn(xs)
        graph2.replay()
        torch.cuda.synchronize()
        report.add(f"{label} silu graph q", float((graph_q.int() - eager_q.int()).abs().max()), 0.0)
        report.add(f"{label} silu graph scale", float((graph_s - eager_s).abs().max()), 0.0)


def main() -> int:
    parser = make_arg_parser("operators.fused_quant 三 backend correctness")
    args = parser.parse_args()
    backends = selected(args)

    report = Report("operators.fused_quant correctness")
    if not require_cuda(report):
        return report.summary(allow_skip=args.allow_skip)

    if "triton" in backends:
        with report.guard("triton rmsnorm"):
            _rmsnorm_cases(report, "triton", rmsnorm_triton)
        with report.guard("triton silu-and-mul"):
            _silu_cases(report, "triton", silu_triton)
        _error_paths(report, "triton", rmsnorm_triton, silu_triton)
        _graph_replay(report, "triton", rmsnorm_triton, silu_triton)

    if "cuda" in backends:
        from operators.fused_quant.cuda import (
            load_extension,
            rmsnorm_quantized as rmsnorm_cuda,
            silu_and_mul_quantized as silu_cuda,
        )

        if try_load(report, load_extension, "operators.fused_quant.cuda extension"):
            with report.guard("cuda rmsnorm"):
                _rmsnorm_cases(report, "cuda", rmsnorm_cuda)
            with report.guard("cuda silu-and-mul"):
                _silu_cases(report, "cuda", silu_cuda)
            _error_paths(report, "cuda", rmsnorm_cuda, silu_cuda)
            _graph_replay(report, "cuda", rmsnorm_cuda, silu_cuda)

    return report.summary(allow_skip=args.allow_skip)


if __name__ == "__main__":
    raise SystemExit(main())
