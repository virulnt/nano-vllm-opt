"""llm-compressor ``compressed-tensors`` 权重布局适配。

标准 ``pack-quantized`` 格式沿线性层权重的输入维打包：原始权重形状为
``[N, K]``，W4 保存为 ``weight_packed[N, K/8]``，W8 保存为
``weight_packed[N, K/4]``。本模块只做无损布局变换，不重新量化。
"""

from __future__ import annotations

import torch


def unpack_weight_packed(
    packed: torch.Tensor, weight_shape: tuple[int, int], num_bits: int
) -> torch.Tensor:
    """把标准 ``weight_packed`` 精确解包为有符号 int8 ``[N, K]``。"""
    if packed.dtype != torch.int32 or packed.ndim != 2:
        raise ValueError(f"weight_packed 必须是二维 int32，实际为 {packed.shape}/{packed.dtype}")
    if num_bits not in (4, 8):
        raise ValueError(f"当前仅支持 W4/W8，实际 num_bits={num_bits}")

    rows, cols = weight_shape
    values_per_word = 32 // num_bits
    expected = (rows, (cols + values_per_word - 1) // values_per_word)
    if tuple(packed.shape) != expected:
        raise ValueError(f"weight_packed 形状应为 {expected}，实际为 {tuple(packed.shape)}")

    shifts = torch.arange(
        0, 32, num_bits, dtype=torch.int32, device=packed.device
    )
    mask = (1 << num_bits) - 1
    unsigned = (packed.unsqueeze(-1) >> shifts) & mask
    unsigned = unsigned.reshape(rows, -1)[:, :cols]
    return (unsigned - (1 << (num_bits - 1))).to(torch.int8)


def w4_packed_to_internal(
    packed: torch.Tensor, weight_shape: tuple[int, int]
) -> torch.Tensor:
    """W4 标准布局 ``[N,K/8]`` 转成内部 kernel 布局 ``[K/8,N]``。"""
    rows, cols = weight_shape
    expected = (rows, (cols + 7) // 8)
    if packed.dtype != torch.int32 or tuple(packed.shape) != expected:
        raise ValueError(f"W4 weight_packed 应为 int32 {expected}，实际为 {packed.dtype} {tuple(packed.shape)}")
    return packed.transpose(0, 1).contiguous()


def scale_to_internal(scale: torch.Tensor, target_shape: tuple[int, ...]) -> torch.Tensor:
    """把标准 scale 布局转换成 nano-vllm 参数布局。"""
    if tuple(scale.shape) == target_shape:
        return scale.contiguous()
    if len(target_shape) == 1 and scale.numel() == target_shape[0]:
        return scale.reshape(target_shape).contiguous()
    if scale.ndim == 2 and tuple(scale.transpose(0, 1).shape) == target_shape:
        return scale.transpose(0, 1).contiguous()
    raise ValueError(f"weight_scale 无法从 {tuple(scale.shape)} 转为 {target_shape}")
