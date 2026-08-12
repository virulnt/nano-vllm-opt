"""FP8 GEMM 的 PyTorch 实现：float64 oracle 与 ``torch._scaled_mm`` 后端。

用 float64 做矩阵乘：FP8 E4M3 每个值本身就是粗网格浮点数（256 个字节编码里
253 个有限值，见 `operators/fused_quant/triton/per_token_fp8.py` 的
``_fp8_grid``），转 float64 是精确转换（没有精度损失，float64 的 52 位尾数远超
FP8 的 3 位）。累加量级上限 ``448²·9728 ≈ 1.95e9``（Qwen3-4B 最大 K），float64
对这个量级的求和误差在 1e-8 相对量级，远小于 FP8/BF16 输出需要的对拍容差。

两个入口都先精确累加，**再**乘两侧 scale——顺序必须与 backend 一致，否则会把正确
实现判成错的。

``torch._scaled_mm`` 的 cuBLASLt 约束（实测钉死）：A 必须行主序、B 必须
列主序；``b: [N, K]`` 的 ``b.t()`` 是零拷贝的 ``[K, N]`` 列主序。逐行 ``scale_a``
和逐列 ``scale_b`` 必须为 ``[M, 1]`` / ``[1, N]``。调用固定启用
``use_fast_accum=True``；这是 FP8 原生主循环的执行策略，不改变输入、scale 或输出 ABI。
本机 torch 2.10.0+cu128、sm_89 下，逐行/列缩放配合 fp16 输出会静默产生错误结果，故
该入口只接受 bf16；K、N 也必须整除 16。所有这些条件都显式报错，绝不回退到另一 backend。
"""

from __future__ import annotations

import torch

__all__ = ["reference_fp8_gemm", "fp8_gemm_scaled_mm"]


def reference_fp8_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """精确参考：``(a @ b.T) * a_scale[:, None] * b_scale[None, :]``。

    Args:
        a: ``[M, K]`` float8_e4m3fn。
        b: ``[N, K]`` float8_e4m3fn，与 ``nn.Linear`` 权重同布局（算 ``a @ b.T``）。
        a_scale: ``[M]``，per-row 激活 scale（float32）。
        b_scale: ``[N]``，per-row 权重 scale（float32）。
        out_dtype: 输出浮点类型，需与调用方激活 dtype 一致。

    Returns:
        ``[M, N]`` 的 ``out_dtype`` 张量。
    """
    if a.dtype != torch.float8_e4m3fn or b.dtype != torch.float8_e4m3fn:
        raise TypeError(f"a/b 必须为 float8_e4m3fn，实际为 {a.dtype}/{b.dtype}")
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("a/b 必须为二维")
    if a.shape[1] != b.shape[1]:
        raise ValueError(f"K 不匹配：a={tuple(a.shape)} b={tuple(b.shape)}")

    acc = a.double() @ b.double().t()  # [M, N]，float64 精确累加
    out = acc * a_scale.to(torch.float64)[:, None] * b_scale.to(torch.float64)[None, :]
    return out.to(out_dtype)


def fp8_gemm_scaled_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """``a[float8_e4m3fn,(M,K)] @ b[float8_e4m3fn,(N,K)].T -> out_dtype (M,N)``。

    ``b`` 是 ``nn.Linear`` 权重布局，``a_scale``/``b_scale`` 都是一维 ``[M]``/``[N]``；
    本函数内部转换成 ``torch._scaled_mm`` 要求的 ``[M,1]``/``[1,N]``。
    """
    if a.dtype != torch.float8_e4m3fn or b.dtype != torch.float8_e4m3fn:
        raise TypeError(f"a/b 必须为 float8_e4m3fn，实际为 {a.dtype}/{b.dtype}")
    if out_dtype is not torch.bfloat16:
        raise ValueError(
            f"torch._scaled_mm 逐行/逐列缩放在本环境只验证过 bf16 输出，"
            f"fp16 已实测数值错误；收到 out_dtype={out_dtype}"
        )
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("a/b 必须为二维")
    m, k = a.shape
    n, kb = b.shape
    if k != kb:
        raise ValueError(f"K 不匹配：a={tuple(a.shape)} b={tuple(b.shape)}")
    if k % 16 != 0 or n % 16 != 0:
        raise ValueError(f"torch._scaled_mm 要求 K、N 都整除 16，实际 K={k} N={n}")
    if a_scale.shape != (m,) or b_scale.shape != (n,):
        raise ValueError(
            f"a_scale/b_scale 必须是一维 [{m}]/[{n}]，实际 "
            f"{tuple(a_scale.shape)}/{tuple(b_scale.shape)}"
        )
    if m == 0 or n == 0:
        return torch.empty((m, n), dtype=out_dtype, device=a.device)

    b_col = b.t()  # [K, N] 列主序，零拷贝。
    scale_a = a_scale.reshape(m, 1).float()
    scale_b = b_scale.reshape(1, n).float()
    return torch._scaled_mm(
        a,
        b_col,
        scale_a=scale_a,
        scale_b=scale_b,
        out_dtype=out_dtype,
        use_fast_accum=True,
    )
