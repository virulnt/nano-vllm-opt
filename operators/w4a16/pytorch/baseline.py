"""W4A16 分组权重 GEMM 的独立 PyTorch oracle。

解包与反量化用 float64 全程计算，matmul 也在 float64 下做：int4 权重是精确整数
（[-8, 7]），激活转 float64 不产生额外舍入，float64 matmul 相对 fp16/bf16 backend
的量化误差可以忽略，因此可以当作数学上的精确参考（`.claude/rules/kernels.md` 的
oracle 独立性——不复用 `operators.w4a16.triton` 的按位展开写法，这里用 unfold 式的
批量张量操作独立实现同一个数据契约）。

解包与 backend 遵守同一个打包契约（低位优先、零点固定 8），这是数据格式本身的定义，
不是"共享 helper"——两边各自独立实现这个契约。
"""

from __future__ import annotations

import torch

__all__ = ["w4a16_gemm_reference"]

_ZERO_POINT = 8.0


def _unpack_int4(qweight: torch.Tensor, k: int) -> torch.Tensor:
    """把 ``[K // 8, N]`` int32 packed 权重解包成 ``[K, N]`` 的有符号权重（已减零点）。

    每个 int32 按低位优先打包 8 个 int4：第 i 个（i=0..7）nibble 位于 bit
    ``[4i, 4i+4)``，对应 ``k = (word 行号) * 8 + i``。

    Returns:
        ``float64`` 张量，取值范围 ``[-8, 7]``。
    """
    k8, n = qweight.shape
    if k8 * 8 != k:
        raise ValueError(f"qweight 行数与 K 不匹配：qweight.shape[0]*8={k8 * 8}, k={k}")
    shifts = torch.arange(8, device=qweight.device, dtype=torch.int64) * 4
    # [K/8, 8, N] -> 展平前两维得到 [K, N]，k = 行号*8 + i 与打包约定一致。
    nibbles = (qweight.to(torch.int64)[:, None, :] >> shifts[None, :, None]) & 0xF
    return nibbles.reshape(k, n).to(torch.float64) - _ZERO_POINT


def w4a16_gemm_reference(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """计算 ``x @ dequant(qweight).T`` 的精确参考值。

    Args:
        x: ``[..., K]`` FP16/BF16 激活，最后一维为归约维。
        qweight: ``[K // 8, N]`` int32，低位优先打包 8 个 int4，零点固定 8。
        scales: ``[K // group_size, N]``，dtype 跟随 ``x``。
        group_size: 分组反量化的组大小，须整除 ``K``。

    Returns:
        ``[..., N]`` 张量，dtype 与 ``x`` 相同。
    """
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"W4A16 激活仅支持 fp16/bf16，实际为 {x.dtype}")
    if qweight.dtype != torch.int32:
        raise ValueError(f"W4A16 权重必须为 int32 packed，实际为 {qweight.dtype}")
    if scales.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"W4A16 scale 必须为 fp16/bf16，实际为 {scales.dtype}")

    k = qweight.shape[0] * 8
    n = qweight.shape[1]
    if x.shape[-1] != k:
        raise ValueError(f"K 不匹配：x 最后一维={x.shape[-1]}, qweight 推出 K={k}")
    if k % group_size != 0:
        raise ValueError(f"group_size={group_size} 不整除 K={k}")
    if tuple(scales.shape) != (k // group_size, n):
        raise ValueError(f"scale 形状应为 {(k // group_size, n)}，实际为 {tuple(scales.shape)}")

    signed = _unpack_int4(qweight, k)  # [K, N] float64
    group_idx = torch.arange(k, device=qweight.device) // group_size
    weight = signed * scales.to(torch.float64)[group_idx]  # [K, N] float64

    flat = x.reshape(-1, k).to(torch.float64)
    out = flat @ weight  # [M, N] float64
    return out.reshape(*x.shape[:-1], n).to(x.dtype)
