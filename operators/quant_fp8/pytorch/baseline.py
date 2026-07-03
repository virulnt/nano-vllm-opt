"""FP8 GEMM 的 PyTorch float64 oracle 与 ``torch._scaled_mm`` backend，均先累加再乘两侧 scale。

``torch._scaled_mm`` 要求 A 行主序、``b.t()`` 列主序、scale 为 ``[M, 1]``/``[1, N]``、BF16 输出且 K、N 为 16 的倍数；不满足时显式报错且不回退。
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
