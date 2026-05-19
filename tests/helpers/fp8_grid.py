"""FP8 E4M3 量化正确性测试共享的纯函数工具。

供 `tests/kernels/test_fused_quant_fp8.py`（Commit 3，独立 per-token 量化核）与
`tests/kernels/test_fused_producer_fp8.py`（Commit 5，RMSNorm/SiLU 融合量化核）
共用同一套「FP8 网格步数」与 SQNR 判据，避免两处各写一份。
"""

from __future__ import annotations

import torch

__all__ = ["fp8_grid", "grid_steps", "sqnr_db"]


def fp8_grid(device: torch.device) -> torch.Tensor:
    """FP8 E4M3 全部 256 个字节编码对应的有限值，升序去重（253 个）。"""
    codes = torch.arange(256, dtype=torch.uint8)
    values = codes.view(torch.float8_e4m3fn).float()
    finite = values[torch.isfinite(values)]
    return torch.unique(finite).to(device)


def grid_steps(got: torch.Tensor, exp: torch.Tensor) -> torch.Tensor:
    """got 与 exp 在 FP8 网格上相差的步数；0 表示逐位相等。

    只对有限值定义；调用方需先把 NaN 位置单独处理。
    """
    grid = fp8_grid(got.device)
    got_rank = torch.searchsorted(grid, got.reshape(-1).double())
    exp_rank = torch.searchsorted(grid, exp.reshape(-1).double())
    return (got_rank - exp_rank).abs().reshape(got.shape)


def sqnr_db(got: torch.Tensor, ref: torch.Tensor) -> float:
    signal = ref.double().pow(2).sum()
    noise = (got.double() - ref.double()).pow(2).sum()
    if noise == 0:
        return float("inf")
    return float(10.0 * torch.log10(signal / noise))
