"""分页 KV 的 CUDA 入口，首次调用才加载 extension。

    FP16/BF16 K/V --+-> 按 slot 原样 scatter
                   +-> 按 (token,head) 量化 -> FP8 payload + FP32 scale

非有限向量编码为 scale=1、payload=0；launch 前不同步。
CUDA 或构建不可用时直接报错。
"""

from __future__ import annotations

from pathlib import Path

import torch

from operators.common.jit import LazyCudaExtension
from operators.kv.quant import KV_SCALE_MIN, KVQuantMode, quant_bounds

__all__ = [
    "load_extension",
    "store_fp8",
    "store_fp16",
]

_NATIVE_DIR = Path(__file__).resolve().parent
_EXTENSION_NAME = "nano_operators_kv_cuda"


_EXTENSION = LazyCudaExtension(
    name=_EXTENSION_NAME,
    owner="operators.kv.cuda",
    sources=[
        _NATIVE_DIR / "store_fp16.cu",
        _NATIVE_DIR / "store_quantized.cu",
        _NATIVE_DIR / "bindings.cpp",
    ],
    include_dirs=[_NATIVE_DIR],
)


def load_extension(verbose: bool = False):
    """编译或复用原生 KV scatter、FP8 写入 extension。

    Raises:
        RuntimeError: 没有 CUDA 设备。
        RuntimeError: PyTorch extension 编译或加载失败。
    """
    return _EXTENSION.load(verbose)


def store_fp16(
    key: torch.Tensor,
    value: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
) -> None:
    """按 slot mapping 原样 scatter FP16/BF16 K/V 到分页 cache。

    Args:
        key/value: ``(tokens, kv_heads, head_dim)`` FP16/BF16，token 内二维行连续。
        slot_mapping: ``(tokens,)`` int32；``-1`` 表示 padding，不修改对应 cache。
        k_cache/v_cache: 连续 ``(blocks, block_size, kv_heads, head_dim)``，dtype 与输入相同。

    Raises:
        RuntimeError: 输入不在同一 CUDA device 或违反原生 kernel 的 layout 契约。
    """
    load_extension().store_fp16(key, value, slot_mapping, k_cache, v_cache)


def _validate_fp8_store_dtypes(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
) -> None:
    if k_cache.dtype != torch.float8_e4m3fn or v_cache.dtype != torch.float8_e4m3fn:
        raise TypeError("FP8 CUDA backend 只接受 torch.float8_e4m3fn payload")
    if k_scales.dtype != torch.float32 or v_scales.dtype != torch.float32:
        raise TypeError("FP8 CUDA backend 要求 float32 缩放页")


def store_fp8(
    key: torch.Tensor,
    value: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
) -> None:
    """量化 K/V 为 E4M3FN payload 并按 slot 写入 FP32 缩放页。

    非有限向量写成 ``scale=1, payload=0``；FP8 转换前在有限 E4M3FN 区间钳位。
    """
    _validate_fp8_store_dtypes(k_cache, v_cache, k_scales, v_scales)
    qmin, qmax = quant_bounds(KVQuantMode.FP8_PER_TOKEN_HEAD)
    load_extension().store_fp8(
        key, value, slot_mapping, k_cache, v_cache, k_scales, v_scales, qmin, qmax, KV_SCALE_MIN
    )


