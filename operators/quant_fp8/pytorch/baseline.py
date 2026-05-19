"""FP8 GEMM 的独立 PyTorch oracle。

用 float64 做矩阵乘：FP8 E4M3 每个值本身就是粗网格浮点数（256 个字节编码里
253 个有限值，见 `operators/fused_quant/triton/per_token_fp8.py` 的
``_fp8_grid``），转 float64 是精确转换（没有精度损失，float64 的 52 位尾数远超
FP8 的 3 位）。累加量级上限 ``448²·9728 ≈ 1.95e9``（Qwen3-4B 最大 K，见 spec §6
的溢出核算），float64 对这个量级的求和误差在 1e-8 相对量级，远小于 FP8/BF16
输出需要的对拍容差。

与 backend 的关系同 `operators/gemm/pytorch/baseline.py`（INT8 oracle）：先精确
累加，**再**乘两侧 scale——顺序必须与 backend 一致，否则会把正确实现判成错的。
"""

from __future__ import annotations

import torch

__all__ = ["reference_fp8_gemm"]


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
