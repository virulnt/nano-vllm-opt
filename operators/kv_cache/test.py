#!/usr/bin/env python3
"""kv_cache operator 的 backend correctness 入口（可直接运行）。

    uv run python operators/kv_cache/test.py
    uv run python operators/kv_cache/test.py --backends pytorch,triton

判据是 `operators.kv_cache.pytorch.scatter_int8_reference`。triton/cuda 各自独立
与它对齐，不互相当 oracle（`.claude/rules/kernels.md`）。

payload/qparams 判据是 **<=1 LSB 且仅限极少数元素**，不是要求逐位相等：量化公式
（先除后减求 scale、scale/zero 经存储 dtype 舍入、round-to-nearest 除法、
floor(x+0.5) 取整）在三个 backend 里完全同构，但 `zero_fp32 = -xmin/safe_scale`
的 FP32 除法在 CPU（oracle 默认跑在 CPU）与 CUDA 上可能有 1 ULP 差异——绝大多数
情况下这点差异不影响舍入结果，但当 FP32 结果恰好落在两个相邻 FP16/BF16 可表示值
的 round-to-even tie 上时，1 ULP 的输入差异会让舍入结果跳到 tie 另一侧，进而让
该 (token, kv_head) 行里卡在整数边界上的少数 payload 元素跳 1（详见下方
MAX_LSB 常量的注释，含一次实测复现）。这与 `operators/fused_quant/quant_test.py` 记录的
CPU/CUDA/Triton 除法精度差异是同一类现象，不是量化公式不一致。

score_sum 判据用 `max_abs_error`：多个 (token, kv_head) 原子加到同一物理块时，
浮点加法不满足结合律，累加顺序（由 CUDA/Triton 的调度决定）不保证与 oracle 的
`index_add_` 顺序一致，允许有界的浮点噪声，不要求逐位相等。

覆盖 `.claude/rules/kv-cache.md` 与迁移 spec §7.3 的边界：block_size 覆盖非 256
的合法值（16/32/64）、乱序物理块、``-1`` padding slot（跳过写入）、payload 必须是
``torch.uint8``、``score_sum`` 数值对齐、CUDA graph capture/replay。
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
    try_load,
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
# payload/qparams 的允许差异：1 LSB，且只能发生在极少数元素上。
#
# 这不是在放宽"三方同一算法应当逐位相等"的预期，而是同一个已经在
# operators/fused_quant/quant_test.py 里记录过的现象：zero_fp32 = -xmin/safe_scale 在
# CPU 和 CUDA 上的 FP32 除法结果可能有 1 ULP 差异（实测复现：CPU 除法给
# 143.43751525878906，CUDA 给 143.43748474121094），当这个 FP32 值恰好落在
# 两个相邻 FP16 可表示值的精确中点上（round-to-even 的 tie）时，1 ULP 的输入
# 差异会让舍入结果跳到 tie 的另一侧，进而让该 (token, kv_head) 行里恰好卡在
# 整数边界上的少数 payload 元素跳 1。这是 PyTorch CPU/CUDA 除法实现本身的
# 已知精度差异，不是三个 backend 的量化公式不一致——`operators.kv_cache.cuda`
# 走的是 CUDA `/`（本 extension 不开 `--use_fast_math`，即 IEEE `div.rn.f32`），
# 是三方里数值上最精确的一个。
MAX_LSB = 1
MAX_MISMATCH_RATIO = 2e-3


def _make_storage(num_blocks: int, block_size: int, kv_heads: int, head_dim: int,
                  dtype: torch.dtype):
    k_cache = torch.zeros(num_blocks, block_size, kv_heads, head_dim, dtype=torch.uint8,
                          device=DEV)
    v_cache = torch.zeros_like(k_cache)
    k_qparams = torch.zeros(num_blocks, block_size, kv_heads, 2, dtype=dtype, device=DEV)
    v_qparams = torch.zeros_like(k_qparams)
    return k_cache, v_cache, k_qparams, v_qparams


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
        # dtype 最大量级的交替正负值：打满 scale/zero 的动态范围，但不足以让
        # norm 平方和溢出 FP32（那属于 score_sum 公式自身在极端输入下的已知
        # 数值行为，oracle 与 backend 会一致地产出 NaN，不是可对拍的边界）。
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


def _check_case(report: Report, name: str, k_cache_a, v_cache_a, kq_a, vq_a, score_a,
                k_cache_b, v_cache_b, kq_b, vq_b, score_b) -> None:
    # payload：允许 <=1 LSB 且仅限极少数元素——见模块头部 MAX_LSB 的注释
    # （CPU/CUDA FP32 除法在 FP16 舍入 tie 边界上的已知 1 ULP 分歧）。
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

    # qparams：同一现象——scale/zero 本身是 FP16/BF16 的存储值，tie 边界上
    # 1 ULP 的除法差异会让个别 (token, head) 的 scale 或 zero 跳到相邻的
    # 可表示值，用相对误差而不是逐位比较。
    qparam_diff = torch.cat([
        (kq_a.float() - kq_b.float()).abs().reshape(-1),
        (vq_a.float() - vq_b.float()).abs().reshape(-1),
    ])
    qparam_ref = torch.cat([kq_a.float().reshape(-1), vq_a.float().reshape(-1)])
    denom = qparam_ref.abs().clamp_min(torch.finfo(torch.float32).tiny)
    qparam_rel = float((qparam_diff / denom).max()) if qparam_diff.numel() else 0.0
    qparam_mismatch = int((qparam_diff > 0).sum())
    report.add(f"{name} [qparams 相对误差]", qparam_rel, 5e-3,
              detail=f"mismatch={qparam_mismatch}/{qparam_diff.numel()}")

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

    # 边界输入：全零、常量（退化 invalid 分支）、极值、outlier。
    for dtype in (torch.float16, torch.bfloat16):
        for kind in ("zero", "constant", "extreme", "outlier"):
            block_size, kv_heads, head_dim, tokens = 16, 4, 64, 8
            key, value = _make_kv(kind, tokens, kv_heads, head_dim, dtype, 2)
            slots = _make_slots(tokens, NUM_BLOCKS, block_size, "shuffled", 3)

            ref = _make_storage(NUM_BLOCKS, block_size, kv_heads, head_dim, dtype)
            got = _make_storage(NUM_BLOCKS, block_size, kv_heads, head_dim, dtype)
            score_ref = torch.zeros(NUM_BLOCKS, dtype=torch.float32, device=DEV)
            score_got = torch.zeros_like(score_ref)

            scatter_int8_reference(key, value, slots, *ref, score_ref)
            fn(key, value, slots, *got, score_got)
            if kind == "extreme":
                # 见 _make_kv：极端输入下 score_sum 的 FP32 sumsq 可能溢出成
                # inf/nan，oracle 与 backend 会一致地产出同样的 NaN——只对拍
                # payload/qparams，score_sum 的相等性单独在下面显式验证。
                _check_case(report, f"{label} boundary {kind} {dtype_tag(dtype)}",
                           *ref, None, *got, None)
                same_nan_mask = torch.equal(torch.isnan(score_ref), torch.isnan(score_got))
                report.add(f"{label} boundary {kind} {dtype_tag(dtype)} [score NaN mask 一致]",
                          0.0 if same_nan_mask else 1.0, 0.5)
            else:
                _check_case(report, f"{label} boundary {kind} {dtype_tag(dtype)}",
                           *ref, score_ref, *got, score_got)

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
        k_cache, v_cache, k_qparams, v_qparams = _make_storage(
            NUM_BLOCKS, block_size, kv_heads, head_dim, dtype
        )
        k_cache_int8 = k_cache.to(torch.int8)  # signed，必须被拒绝

        checks = [
            ("fp32 key 被拒绝", lambda: fn(key.float(), value, slots, k_cache, v_cache,
                                        k_qparams, v_qparams, None)),
            ("signed int8 payload 被拒绝", lambda: fn(key, value, slots, k_cache_int8, v_cache,
                                                    k_qparams, v_qparams, None)),
            ("qparams dtype 不匹配被拒绝", lambda: fn(key, value, slots, k_cache, v_cache,
                                                  k_qparams.bfloat16() if dtype == torch.float16
                                                  else k_qparams.half(), v_qparams, None)),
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
        k_cache, v_cache, k_qparams, v_qparams = _make_storage(
            NUM_BLOCKS, block_size, kv_heads, head_dim, dtype
        )
        score_sum = torch.zeros(NUM_BLOCKS, dtype=torch.float32, device=DEV)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                fn(static_key, static_value, slots, k_cache, v_cache, k_qparams, v_qparams,
                   score_sum)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        score_sum.zero_()
        with torch.cuda.graph(graph):
            fn(static_key, static_value, slots, k_cache, v_cache, k_qparams, v_qparams,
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
            graph_kq, graph_vq = k_qparams.clone(), v_qparams.clone()
            graph_score = score_sum.clone()

            eager_kc, eager_vc, eager_kq, eager_vq = _make_storage(
                NUM_BLOCKS, block_size, kv_heads, head_dim, dtype
            )
            eager_score = torch.zeros(NUM_BLOCKS, dtype=torch.float32, device=DEV)
            fn(new_key, new_value, slots, eager_kc, eager_vc, eager_kq, eager_vq, eager_score)

            _check_case(report, f"{label} graph replay seed={seed}", eager_kc, eager_vc,
                       eager_kq, eager_vq, eager_score, graph_kc, graph_vc, graph_kq, graph_vq,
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
        from operators.kv_cache.cuda import load_extension, store_int8 as store_int8_cuda

        if try_load(report, load_extension, "operators.kv_cache.cuda extension"):
            with report.guard("cuda"):
                _numeric_cases(report, "cuda", store_int8_cuda)
            _error_paths(report, "cuda", store_int8_cuda)
            _graph_replay(report, "cuda", store_int8_cuda)

    return report.summary(allow_skip=args.allow_skip)


if __name__ == "__main__":
    raise SystemExit(main())
