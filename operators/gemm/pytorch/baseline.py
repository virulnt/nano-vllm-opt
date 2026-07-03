"""INT8 GEMM 的独立 PyTorch oracle，以 float64 精确表示 INT32 范围内的整数累加。

先计算 ``a @ b.T`` 再乘两侧 scale，避免在累加前反量化引入额外舍入。
"""

from __future__ import annotations

import torch

__all__ = ["reference_int8_gemm"]


def reference_int8_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    out_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """精确整数参考：``(a @ b.T) * a_scale[:, None] * b_scale[None, :]``。

    Args:
        a: ``[M, K]`` int8。
        b: ``[N, K]`` int8，与 ``nn.Linear`` 权重同布局（算 ``a @ b.T``）。
        a_scale: ``[M]``，per-row 激活 scale。
        b_scale: ``[N]``，per-row 权重 scale。
        out_dtype: 输出浮点类型，需与调用方激活 dtype 一致。

    Returns:
        ``[M, N]`` 的 ``out_dtype`` 张量。
    """
    if a.dtype != torch.int8 or b.dtype != torch.int8:
        raise TypeError(f"a/b 必须为 int8，实际为 {a.dtype}/{b.dtype}")
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("a/b 必须为二维")
    if a.shape[1] != b.shape[1]:
        raise ValueError(f"K 不匹配：a={tuple(a.shape)} b={tuple(b.shape)}")

    acc = a.to(torch.float64) @ b.to(torch.float64).t()  # [M, N]，精确整数
    out = acc * a_scale.to(torch.float64)[:, None] * b_scale.to(torch.float64)[None, :]
    return out.to(out_dtype)
