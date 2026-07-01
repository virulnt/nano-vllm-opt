#!/usr/bin/env python3
"""kv_cache operator 的 backend correctness 入口（可直接运行）。

    uv run python operators/kv_cache/test.py
    uv run python operators/kv_cache/test.py --backends pytorch,triton

判据是 `operators.kv_cache.pytorch.scatter_int8_reference`。triton/cuda 各自独立
与它对齐，不互相当 oracle（`.claude/rules/kernels.md`）。

payload 与缩放页判据是**逐位相等**。scale-only 对称契约下写侧只剩 absmax 归约、
一次 `div.rn.f32`、`floor(x+0.5)` 与钳位，每一步都能与 oracle 对上；旧非对称契约
里那条 `zero_fp32 = -xmin/safe_scale` 的除法（其 1 ULP 分歧曾迫使这里放宽到
<=1 LSB）已经不存在了。放宽的容差会盖掉舍入模式写错这类真实缺陷，因此不保留。

score_sum 判据用 `max_abs_error`：多个 (token, kv_head) 原子加到同一物理块时，
浮点加法不满足结合律，累加顺序（由 CUDA/Triton 的调度决定）不保证与 oracle 的
`index_add_` 顺序一致，允许有界的浮点噪声，不要求逐位相等。

覆盖 `.claude/rules/kv-cache.md` 与迁移 spec §7.3 的边界：block_size 覆盖非 256
的合法值（16/32/64）、乱序物理块、``-1`` padding slot（跳过写入）、payload 必须是
signed ``torch.int8``、缩放页必须是 ``torch.float32``、``score_sum`` 数值对齐、
payload 不含 ``-128``（T3+T7，逻辑量化区间 ``[-127,127]``）、非有限输入收敛到
``scale=1, payload=0, score_sum+=0``，以及 Triton 与原生 CUDA 两条路径的 CUDA graph
capture/replay。

cuda backend 走独立的原生对称 INT8 写入核，并与 PyTorch oracle 逐位对拍；它不回落到
Triton，extension 构建失败即为该 backend 的明确错误。kernel 内部已定义非有限输入的
行为（scale=1, payload=0），wrapper 不再做 launch 前的主机同步拒绝，因而原生 CUDA
backend 与 Triton 一样支持 CUDA graph capture。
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
    require_cuda,
    selected,
)
from operators.kv_cache.pytorch import scatter_int8_reference  # noqa: E402
from operators.kv_cache.triton.store_int8 import (  # noqa: E402
    quantize_and_scatter_int8 as store_int8_triton,
)

DEV = "cuda"
NUM_BLOCKS = 32
# score_sum 是多线程/多 program 原子加的顺序敏感归约，允许有界浮点噪声。T 越大
# 单个物理块可能累加的 (token, kv_head) 项越多，噪声上界随之松一点。
SCORE_TOL = 3e-4
# payload 与缩放页的允许差异：0（逐位相等），理由见模块头部。
MAX_LSB = 0
MAX_MISMATCH_RATIO = 0.0


def _make_storage(num_blocks: int, block_size: int, kv_heads: int, head_dim: int,
                  dtype: torch.dtype):
    """dtype 只决定该组用例的 K/V 输入精度；缩放页恒为 FP32。"""
    k_cache = torch.zeros(num_blocks, block_size, kv_heads, head_dim, dtype=torch.int8,
                          device=DEV)
    v_cache = torch.zeros_like(k_cache)
    k_scales = torch.zeros(num_blocks, block_size, kv_heads, dtype=torch.float32, device=DEV)
    v_scales = torch.zeros_like(k_scales)
    return k_cache, v_cache, k_scales, v_scales


def _make_kv(kind: str, tokens: int, kv_heads: int, head_dim: int, dtype: torch.dtype,
            seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed)
    if kind == "normal":
        key = (torch.randn(tokens, kv_heads, head_dim, device=DEV) * 0.5).to(dtype)
        value = (torch.randn(tokens, kv_heads, head_dim, device=DEV) * 0.5).to(dtype)
        return key, value
    if kind == "zero":
        return (torch.zeros(tokens, kv_heads, head_dim, device=DEV, dtype=dtype),
               torch.zeros(tokens, kv_heads, head_dim, device=DEV, dtype=dtype))
    if kind == "constant":
        return (torch.full((tokens, kv_heads, head_dim), 2.5, device=DEV, dtype=dtype),
               torch.full((tokens, kv_heads, head_dim), -1.25, device=DEV, dtype=dtype))
    if kind == "extreme":
        # dtype 最大量级的交替正负值：打满量化动态范围，但范数平方和仍留在
        # FP32 有限区间，因而 score_sum 继续是可对拍的数值判据。
        maxval = min(float(torch.finfo(dtype).max), 6.0e4)
        key = torch.full((tokens, kv_heads, head_dim), maxval, device=DEV, dtype=dtype)
        key[:, :, ::2] = -maxval
        return key, key.clone()
    if kind == "outlier":
        key = (torch.randn(tokens, kv_heads, head_dim, device=DEV) * 0.1).to(dtype)
        value = (torch.randn(tokens, kv_heads, head_dim, device=DEV) * 0.1).to(dtype)
        if head_dim > 2:
            key[:, :, head_dim // 3] = 40.0
            value[:, :, head_dim // 2] = -40.0
        return key, value
    if kind in ("nan", "inf"):
        # 单个 (token, kv_head) 向量含 NaN/Inf：整条向量收敛到 scale=1, payload=0
        # （T3+T7，spec §2.2）；oracle 与 backend 必须逐位一致。
        key = (torch.randn(tokens, kv_heads, head_dim, device=DEV) * 0.5).to(dtype)
        value = (torch.randn(tokens, kv_heads, head_dim, device=DEV) * 0.5).to(dtype)
        bad = float("nan") if kind == "nan" else float("inf")
        key[0, 0, 0] = bad
        value[-1, -1, -1] = -bad
        return key, value
    raise ValueError(kind)


def _make_slots(tokens: int, num_blocks: int, block_size: int, order: str,
                seed: int) -> torch.Tensor:
    torch.manual_seed(seed)
    capacity = num_blocks * block_size
    if order == "sequential":
        slots = torch.arange(tokens, device=DEV, dtype=torch.int32)
    elif order == "shuffled":
        slots = torch.randperm(capacity, device=DEV, dtype=torch.int32)[:tokens]
    else:
        raise ValueError(order)
    if tokens > 2:
        slots[0] = -1  # padding：跳过写入
    return slots


def _check_case(report: Report, name: str, k_cache_a, v_cache_a, ks_a, vs_a, score_a,
                k_cache_b, v_cache_b, ks_b, vs_b, score_b) -> None:
    # 逻辑量化区间收紧到 [-127,127]（T3+T7，spec §2.2/§3.3）：-128 是不使用的
    # 存储编码，任何有限或非有限输入都不应产出它。两侧 payload 都要覆盖。
    min_payload = min(
        int(k_cache_a.min()), int(v_cache_a.min()),
        int(k_cache_b.min()), int(v_cache_b.min()),
    )
    report.add(f"{name} [payload 不含 -128]", 0.0 if min_payload > -128 else 1.0, 0.5)

    # payload：逐位相等（MAX_LSB=0），见模块头部。
    payload_diff = torch.cat([
        (k_cache_a.int() - k_cache_b.int()).abs().reshape(-1),
        (v_cache_a.int() - v_cache_b.int()).abs().reshape(-1),
    ])
    max_lsb = int(payload_diff.max()) if payload_diff.numel() else 0
    mismatch = int((payload_diff > 0).sum())
    ratio = mismatch / max(payload_diff.numel(), 1)
    report.add(f"{name} [payload LSB]", float(max_lsb), float(MAX_LSB),
              detail=f"mismatch={mismatch}/{payload_diff.numel()}")
    report.add(f"{name} [payload mismatch ratio]", ratio, MAX_MISMATCH_RATIO)

    # 缩放页：同样逐位相等——FP32 缩放不再经模型 dtype 舍入，没有 tie 边界可跳。
    scale_diff = torch.cat([
        (ks_a - ks_b).abs().reshape(-1),
        (vs_a - vs_b).abs().reshape(-1),
    ])
    scale_mismatch = int((scale_diff > 0).sum())
    report.add(f"{name} [缩放页逐位相等]", float(scale_mismatch), 0.5,
              detail=f"mismatch={scale_mismatch}/{scale_diff.numel()}")

    if score_a is not None:
        err = float((score_a - score_b).abs().max())
        report.add(f"{name} [score_sum]", err, SCORE_TOL)


def _numeric_cases(report: Report, label: str, fn) -> None:
    for dtype in (torch.float16, torch.bfloat16):
        for block_size in (16, 32, 64, 256):
            for kv_heads, head_dim in ((8, 128), (2, 17)):  # 后者覆盖非 2 次幂 head_dim
                for tokens in (1, 5, 33):
                    for order in ("sequential", "shuffled"):
                        key, value = _make_kv("normal", tokens, kv_heads, head_dim, dtype, 0)
                        slots = _make_slots(tokens, NUM_BLOCKS, block_size, order, 1)

                        ref = _make_storage(NUM_BLOCKS, block_size, kv_heads, head_dim, dtype)
                        got = _make_storage(NUM_BLOCKS, block_size, kv_heads, head_dim, dtype)
                        score_ref = torch.zeros(NUM_BLOCKS, dtype=torch.float32, device=DEV)
                        score_got = torch.zeros_like(score_ref)

                        scatter_int8_reference(key, value, slots, *ref, score_ref)
                        fn(key, value, slots, *got, score_got)

                        tag = (f"{label} bs={block_size} heads={kv_heads} d={head_dim} "
                              f"T={tokens} {order} {dtype_tag(dtype)}")
                        _check_case(report, tag, *ref, score_ref, *got, score_got)

    # 边界输入：全零、常量（退化 invalid 分支）、极值、outlier、单元素 NaN/Inf。
    for dtype in (torch.float16, torch.bfloat16):
        for kind in ("zero", "constant", "extreme", "outlier", "nan", "inf"):
            block_size, kv_heads, head_dim, tokens = 16, 4, 64, 8
            key, value = _make_kv(kind, tokens, kv_heads, head_dim, dtype, 2)
            slots = _make_slots(tokens, NUM_BLOCKS, block_size, "shuffled", 3)

            ref = _make_storage(NUM_BLOCKS, block_size, kv_heads, head_dim, dtype)
            got = _make_storage(NUM_BLOCKS, block_size, kv_heads, head_dim, dtype)
            score_ref = torch.zeros(NUM_BLOCKS, dtype=torch.float32, device=DEV)
            score_got = torch.zeros_like(score_ref)

            scatter_int8_reference(key, value, slots, *ref, score_ref)
            fn(key, value, slots, *got, score_got)
            tag = f"{label} boundary {kind} {dtype_tag(dtype)}"
            _check_case(report, tag, *ref, score_ref, *got, score_got)
            report.add(
                f"{tag} [score_sum finite]",
                0.0 if bool(torch.isfinite(score_ref).all() and torch.isfinite(score_got).all()) else 1.0,
                0.5,
            )

    # 无 score_sum 路径：传 None 不应报错，也不该产生任何统计副作用。
    for dtype in (torch.float16, torch.bfloat16):
        block_size, kv_heads, head_dim, tokens = 16, 4, 64, 8
        key, value = _make_kv("normal", tokens, kv_heads, head_dim, dtype, 4)
        slots = _make_slots(tokens, NUM_BLOCKS, block_size, "shuffled", 5)
        ref = _make_storage(NUM_BLOCKS, block_size, kv_heads, head_dim, dtype)
        got = _make_storage(NUM_BLOCKS, block_size, kv_heads, head_dim, dtype)
        scatter_int8_reference(key, value, slots, *ref, None)
        fn(key, value, slots, *got, None)
        _check_case(report, f"{label} score_sum=None {dtype_tag(dtype)}", *ref, None, *got, None)

    # 全部 slot 为 -1：storage 必须原封不动（不能因为"空批"而崩或误写）。
    for dtype in (torch.float16, torch.bfloat16):
        block_size, kv_heads, head_dim, tokens = 16, 4, 64, 4
        key, value = _make_kv("normal", tokens, kv_heads, head_dim, dtype, 6)
        slots = torch.full((tokens,), -1, device=DEV, dtype=torch.int32)
        ref = _make_storage(NUM_BLOCKS, block_size, kv_heads, head_dim, dtype)
        got = _make_storage(NUM_BLOCKS, block_size, kv_heads, head_dim, dtype)
        score_ref = torch.zeros(NUM_BLOCKS, dtype=torch.float32, device=DEV)
        score_got = torch.zeros_like(score_ref)
        scatter_int8_reference(key, value, slots, *ref, score_ref)
        fn(key, value, slots, *got, score_got)
        _check_case(report, f"{label} 全 -1 slot {dtype_tag(dtype)}", *ref, score_ref, *got,
                   score_got)


def _error_paths(report: Report, label: str, fn) -> None:
    """不支持的输入必须报错，而不是悄悄转换或走别的 backend。"""
    with report.guard(f"{label} 错误路径"):
        block_size, kv_heads, head_dim, tokens = 16, 4, 64, 4
        dtype = torch.float16
        key, value = _make_kv("normal", tokens, kv_heads, head_dim, dtype, 7)
        slots = _make_slots(tokens, NUM_BLOCKS, block_size, "sequential", 8)
        k_cache, v_cache, k_scales, v_scales = _make_storage(
            NUM_BLOCKS, block_size, kv_heads, head_dim, dtype
        )
        k_cache_uint8 = k_cache.view(torch.uint8)  # 旧契约的 unsigned payload，必须被拒绝

        checks = [
            ("fp32 key 被拒绝", lambda: fn(key.float(), value, slots, k_cache, v_cache,
                                        k_scales, v_scales, None)),
            ("unsigned uint8 payload 被拒绝", lambda: fn(key, value, slots, k_cache_uint8,
                                                      v_cache, k_scales, v_scales, None)),
            ("模型 dtype 缩放页被拒绝", lambda: fn(key, value, slots, k_cache, v_cache,
                                              k_scales.to(dtype), v_scales, None)),
        ]
        # 越界 slot 的边界检查刻意不测：triton 版 kernel 本身不做 slot 范围校验
        # （只有 pytorch oracle 显式抛 IndexError），block manager 保证调用方永远
        # 传合法 slot。给越界 slot 会直接越界写 GPU 内存，不是能安全捕获成
        # Python 异常的错误路径，cuda backend 保持与 triton 同样的前提不重复校验。
        for name, call in checks:
            raised = False
            try:
                call()
            except (AssertionError, RuntimeError, TypeError, ValueError, IndexError):
                raised = True
            report.add(f"{label} {name}", 0.0 if raised else 1.0, 0.5)


def _graph_replay(report: Report, label: str, fn) -> None:
    """CUDA graph capture/replay：捕获期不得有 host 同步或 `.item()`。

    store_int8 是原地写 storage 的算子，replay 必须复现同样的原地写入——用固定
    slot、变化的 key/value 内容驱动，逐位比较 replay 结果与 eager 重新执行的结果。
    """
    with report.guard(f"{label} CUDA graph"):
        block_size, kv_heads, head_dim, tokens = 16, 4, 64, 8
        dtype = torch.float16
        static_key, static_value = _make_kv("normal", tokens, kv_heads, head_dim, dtype, 9)
        slots = _make_slots(tokens, NUM_BLOCKS, block_size, "shuffled", 10)
        k_cache, v_cache, k_scales, v_scales = _make_storage(
            NUM_BLOCKS, block_size, kv_heads, head_dim, dtype
        )
        score_sum = torch.zeros(NUM_BLOCKS, dtype=torch.float32, device=DEV)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                fn(static_key, static_value, slots, k_cache, v_cache, k_scales, v_scales,
                   score_sum)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        score_sum.zero_()
        with torch.cuda.graph(graph):
            fn(static_key, static_value, slots, k_cache, v_cache, k_scales, v_scales,
               score_sum)

        for seed in range(3):
            new_key, new_value = _make_kv("normal", tokens, kv_heads, head_dim, dtype,
                                          seed + 100)
            static_key.copy_(new_key)
            static_value.copy_(new_value)
            score_sum.zero_()
            graph.replay()
            torch.cuda.synchronize()
            graph_kc, graph_vc = k_cache.clone(), v_cache.clone()
            graph_ks, graph_vs = k_scales.clone(), v_scales.clone()
            graph_score = score_sum.clone()

            eager_kc, eager_vc, eager_ks, eager_vs = _make_storage(
                NUM_BLOCKS, block_size, kv_heads, head_dim, dtype
            )
            eager_score = torch.zeros(NUM_BLOCKS, dtype=torch.float32, device=DEV)
            fn(new_key, new_value, slots, eager_kc, eager_vc, eager_ks, eager_vs, eager_score)

            _check_case(report, f"{label} graph replay seed={seed}", eager_kc, eager_vc,
                       eager_ks, eager_vs, eager_score, graph_kc, graph_vc, graph_ks, graph_vs,
                       graph_score)


def main() -> int:
    parser = make_arg_parser("operators.kv_cache store_int8 backend correctness")
    parser.set_defaults(backends="pytorch,triton,cuda")
    args = parser.parse_args()
    backends = selected(args)

    report = Report("operators.kv_cache correctness")
    if not require_cuda(report):
        return report.summary(allow_skip=args.allow_skip)

    if "triton" in backends:
        with report.guard("triton"):
            _numeric_cases(report, "triton", store_int8_triton)
        _error_paths(report, "triton", store_int8_triton)
        _graph_replay(report, "triton", store_int8_triton)

    if "cuda" in backends:
        from operators.kv_cache.cuda import store_int8 as store_int8_cuda

        with report.guard("cuda"):
            _numeric_cases(report, "cuda", store_int8_cuda)
        _error_paths(report, "cuda", store_int8_cuda)
        _graph_replay(report, "cuda", store_int8_cuda)

    return report.summary(allow_skip=args.allow_skip)


if __name__ == "__main__":
    raise SystemExit(main())
