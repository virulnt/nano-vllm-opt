#!/usr/bin/env python3
"""quant operator 的三 backend correctness 入口（可直接运行）。

    uv run python operators/fused_quant/quant_test.py
    uv run python operators/fused_quant/quant_test.py --backends pytorch,triton

判据是 `operators.fused_quant.pytorch` 里由公式直接算出的期望值。triton 与 cuda 各自独立与
它对齐，不互相当 oracle（`.claude/rules/kernels.md`）。

误差怎么看：这是**量化**输出，比较的不是浮点距离而是三项。

``scale``：三方都算 ``absmax / 127``，absmax 是 max 归约（无累加顺序差异），但
**除法本身的实现不同**——PyTorch 与 Triton 把「除以浮点常量」降级成乘以 fp32 倒数，
CUDA backend 走 IEEE ``div.rn.f32``。实测 bf16 输入下两者相差 1 ULP，且 CUDA 侧才是
正确舍入的那个（例：absmax=1.6171875 时精确值 ``0x1.a142850a…p-7``，CUDA 给
``0x1.a14286p-7``、另两方给 ``0x1.a14284p-7``）。故这一项按 1 ULP 相对误差判，
而不是要求逐位相等；这个差异是已知且有界的，不是待修的缺陷。

``q`` 的 INT8 LSB 差异：同一个「除法 vs 乘倒数」差异会让恰好落在 ``x.5`` 舍入平局点上
的元素跳一格，因此允许 1 LSB。但**只允许发生在平局点上**——这一条由下面的
"tie distance" 用例直接验证：所有不一致元素的 ``x/scale`` 必须离半整数足够近。
成片的、非平局点的差异一定是公式或 opmath 口径错了，那时 tie distance 会立刻失败。

``q`` 的失配比例：作为量级 sanity check 保留。bf16 极小值这类退化输入下取值极粗，
落在平局点上的元素天然更多，所以这类用例的门限单独放宽，判据交给 tie distance。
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
from operators.fused_quant.pytorch import quant_per_token_reference  # noqa: E402
from operators.fused_quant.triton import quant_per_token as quant_triton  # noqa: E402

DEV = "cuda"

# 允许的 INT8 差异：最大 1 个 LSB。
MAX_LSB = 1
# 失配比例的常规门限；退化输入（bf16 极小值）单独放宽，见模块 docstring。
MAX_MISMATCH_RATIO = 1e-3
DEGENERATE_MISMATCH_RATIO = 5e-3
# scale：FP32 的 1 ULP 是 2^-23；留一位余量取 1.5e-7。
SCALE_REL_TOL = 1.5e-7
# 不一致元素必须落在舍入平局点上：|frac(x/scale) - 0.5| 的上界。
# 取 1e-3 而不是 0：oracle 与 backend 的 x/scale 本身就差约 1 ULP，
# 平局点判定要容得下这个偏移，但 1e-3 远小于「非平局点」应有的距离量级。
TIE_DISTANCE_TOL = 1e-3


def _check(report: Report, name: str, got, expected, x: torch.Tensor,
           ratio_tol: float = MAX_MISMATCH_RATIO) -> None:
    q_got, s_got = got
    q_exp, s_exp = expected

    if tuple(q_got.shape) != tuple(q_exp.shape) or tuple(s_got.shape) != tuple(s_exp.shape):
        report.add(
            f"{name} [shape]", 1.0, 0.0,
            detail=f"q={tuple(q_got.shape)}/{tuple(q_exp.shape)} s={tuple(s_got.shape)}/{tuple(s_exp.shape)}",
        )
        return
    if q_got.dtype != torch.int8 or s_got.dtype != torch.float32:
        report.add(f"{name} [dtype]", 1.0, 0.0, detail=f"q={q_got.dtype} scale={s_got.dtype}")
        return

    lsb = (q_got.int() - q_exp.int()).abs()
    max_lsb = int(lsb.max()) if lsb.numel() else 0
    mismatch = int((lsb > 0).sum()) if lsb.numel() else 0
    ratio = mismatch / max(q_got.numel(), 1)

    report.add(f"{name} [q lsb]", float(max_lsb), float(MAX_LSB),
               detail=f"mismatch={mismatch}/{q_got.numel()}")
    report.add(f"{name} [q mismatch ratio]", ratio, ratio_tol)

    # 每个不一致元素都必须是舍入平局：|frac(x/scale) - 0.5| ≈ 0。
    # 这是比失配比例更强的判据——公式或 opmath 写错时差异不会集中在平局点上。
    if mismatch:
        y = x.float() / s_exp.unsqueeze(-1)
        tie_distance = ((y - torch.floor(y)) - 0.5).abs()[lsb > 0]
        report.add(f"{name} [tie distance]", float(tie_distance.max()), TIE_DISTANCE_TOL)

    denom = s_exp.abs().clamp_min(torch.finfo(torch.float32).tiny)
    scale_rel = float(((s_got - s_exp).abs() / denom).max()) if s_exp.numel() else 0.0
    report.add(f"{name} [scale rel]", scale_rel, SCALE_REL_TOL)


def _make_input(kind: str, m: int, k: int, dtype: torch.dtype) -> torch.Tensor:
    torch.manual_seed(0)
    if kind == "normal":
        return (torch.randn(m, k, device=DEV, dtype=torch.float32) * 0.5).to(dtype)
    if kind == "zero":
        return torch.zeros(m, k, device=DEV, dtype=dtype)
    if kind == "constant":
        return torch.full((m, k), 0.5, device=DEV, dtype=dtype)
    if kind == "tiny":
        # FP16 的最小非规格数约 6e-8：这一档专打「用 1e-8 当全零守卫」的坑——
        # scale 一旦变成 0，整行会静默变成 NaN/Inf。
        return (torch.rand(m, k, device=DEV, dtype=torch.float32) * 1e-7).to(dtype)
    if kind == "extreme":
        x = torch.full((m, k), 60000.0, device=DEV, dtype=torch.float32)
        x[:, ::2] = -60000.0
        return x.to(dtype)
    if kind == "outlier":
        x = torch.randn(m, k, device=DEV, dtype=torch.float32) * 0.1
        if k:
            x[:, k // 3] = 40.0  # 单通道离群：per-token scale 会被它整体拉大
        return x.to(dtype)
    raise ValueError(kind)


def _numeric_cases(report: Report, label: str, fn) -> None:
    # K 覆盖 Qwen3-4B 的 hidden(2560)、o_proj 输入(4096)、down_proj 输入(9728)，
    # 以及非 2 次幂(999)与非 8 倍数(1023)——后者专门打 CUDA backend 的向量化开关。
    for dtype in (torch.float16, torch.bfloat16):
        for m in (0, 1, 8, 33):
            for k in (2560, 4096, 9728, 999, 1023):
                x = _make_input("normal", m, k, dtype)
                _check(report, f"{label} {dtype_tag(dtype)} M={m} K={k}",
                       fn(x), quant_per_token_reference(x), x)

    # 量化边界：全零、常量、极值、极小 scale、单点 outlier。
    # tiny 是退化档：bf16 只有 8 bit 尾数，x/scale 取值极粗，落在舍入平局点上的元素
    # 天然远多于常规输入，失配比例门限单独放宽，真正的判据是 tie distance。
    for dtype in (torch.float16, torch.bfloat16):
        for kind in ("zero", "constant", "tiny", "extreme", "outlier"):
            x = _make_input(kind, 4, 1024, dtype)
            ratio_tol = DEGENERATE_MISMATCH_RATIO if kind == "tiny" else MAX_MISMATCH_RATIO
            _check(report, f"{label} boundary {kind} {dtype_tag(dtype)}",
                   fn(x), quant_per_token_reference(x), x, ratio_tol=ratio_tol)

    # 全零行的显式契约：q 全零且 scale == 1.0（不是 eps——FP16 下 1e-8 会下溢成 0）。
    for dtype in (torch.float16, torch.bfloat16):
        x = torch.randn(4, 512, device=DEV, dtype=dtype)
        x[1] = 0.0
        q, scale = fn(x)
        report.add(f"{label} 全零行 q==0 {dtype_tag(dtype)}", float(q[1].abs().max()), 0.0)
        report.add(f"{label} 全零行 scale==1.0 {dtype_tag(dtype)}", float((scale[1] - 1.0).abs()), 0.0)
        report.add(f"{label} 非零行 scale!=1.0 {dtype_tag(dtype)}",
                   0.0 if float(scale[0]) != 1.0 else 1.0, 0.5)
        report.add(f"{label} scale 恒为有限正数 {dtype_tag(dtype)}",
                   0.0 if bool(torch.isfinite(scale).all() and (scale > 0).all()) else 1.0, 0.5)

    # 前导维展平：q 恢复原 shape，scale 是 x.shape[:-1]，且与二维展平结果逐位一致。
    x = torch.randn(2, 5, 512, device=DEV, dtype=torch.float16)
    q, scale = fn(x)
    q_flat, s_flat = fn(x.reshape(10, 512))
    ok = (
        tuple(q.shape) == (2, 5, 512)
        and tuple(scale.shape) == (2, 5)
        and torch.equal(q.reshape(10, 512), q_flat)
        and torch.equal(scale.reshape(10), s_flat)
    )
    report.add(f"{label} 前导维展平", 0.0 if ok else 1.0, 0.5,
               detail=f"q={tuple(q.shape)} scale={tuple(scale.shape)}")

    # 行 stride 大于 K 的视图：引擎里激活常常是更宽张量的切片，
    # 这条同时打掉 CUDA backend「按 stride 判定 16 字节对齐」的错误。
    for dtype in (torch.float16, torch.bfloat16):
        wide = torch.randn(16, 2560 + 8, device=DEV, dtype=dtype)
        for width, tag in ((2560, "aligned"), (2555, "unaligned")):
            view = wide[:, :width]
            _check(report, f"{label} strided-{tag} {dtype_tag(dtype)}",
                   fn(view), quant_per_token_reference(view), view)


def _error_paths(report: Report, label: str, fn) -> None:
    """不支持的输入必须报错，而不是悄悄转换或走别的 backend。"""
    with report.guard(f"{label} 错误路径"):
        checks = [
            ("fp32 输入被拒绝", lambda: fn(torch.randn(4, 512, device=DEV, dtype=torch.float32))),
            ("CPU 输入被拒绝", lambda: fn(torch.randn(4, 512, dtype=torch.float16))),
            ("末维不连续被拒绝", lambda: fn(torch.randn(8, 512, device=DEV, dtype=torch.float16).t())),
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
        torch.manual_seed(13)
        static_in = torch.randn(16, 2560, device=DEV, dtype=torch.float16)

        # JIT / autotune / extension 编译必须在 capture 之外完成。
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                fn(static_in)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_q, graph_s = fn(static_in)

        for seed in range(3):
            torch.manual_seed(seed + 1)
            new_in = torch.randn(16, 2560, device=DEV, dtype=torch.float16)
            static_in.copy_(new_in)
            graph.replay()
            torch.cuda.synchronize()
            eager_q, eager_s = fn(new_in)
            report.add(f"{label} graph replay q seed={seed}",
                       float((graph_q.int() - eager_q.int()).abs().max()), 0.0)
            report.add(f"{label} graph replay scale seed={seed}",
                       float((graph_s - eager_s).abs().max()), 0.0)


def main() -> int:
    parser = make_arg_parser("operators.fused_quant standalone per-token 三 backend correctness")
    args = parser.parse_args()
    backends = selected(args)

    report = Report("operators.fused_quant standalone per-token correctness")
    if not require_cuda(report):
        return report.summary(allow_skip=args.allow_skip)

    if "triton" in backends:
        with report.guard("triton"):
            _numeric_cases(report, "triton", quant_triton)
        _error_paths(report, "triton", quant_triton)
        _graph_replay(report, "triton", quant_triton)

    if "cuda" in backends:
        from operators.fused_quant.cuda import load_extension, quant_per_token as quant_cuda

        if try_load(report, load_extension, "operators.fused_quant.cuda extension"):
            with report.guard("cuda"):
                _numeric_cases(report, "cuda", quant_cuda)
            _error_paths(report, "cuda", quant_cuda)
            _graph_replay(report, "cuda", quant_cuda)

    return report.summary(allow_skip=args.allow_skip)


if __name__ == "__main__":
    raise SystemExit(main())
