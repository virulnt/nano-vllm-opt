"""原生 CUDA FP16/BF16 scatter 与 scale-only INT8/FP8 分页 KV store 的惰性加载和 Python 包装。
缺 CUDA 或构建失败显式报错而不回退；量化写入将非有限向量编码为 ``scale=1, payload=0``，且不在 launch 前同步。
本模块入口不接受驱逐分数页；带 ``score_sum`` 的写入见 ``operators.kv_scoring.cuda``。"""

from __future__ import annotations

from pathlib import Path

import torch

from operators.common.jit import LazyCudaExtension
from operators.kv.contracts import KV_SCALE_MIN, KVQuantMode, quant_bounds

__all__ = [
    "load_extension",
    "materialize_quantized",
    "store_fp8",
    "store_fp16",
    "store_int8",
]

_NATIVE_DIR = Path(__file__).resolve().parent
_EXTENSION_NAME = "nano_operators_kv_cuda"


_EXTENSION = LazyCudaExtension(
    name=_EXTENSION_NAME,
    owner="operators.kv.cuda",
    sources=[
        _NATIVE_DIR / "store_fp16.cu",
        _NATIVE_DIR / "store_quantized.cu",
        _NATIVE_DIR / "materialize_quantized.cu",
        _NATIVE_DIR / "bindings.cpp",
    ],
    include_dirs=[_NATIVE_DIR],
)


def load_extension(verbose: bool = False):
    """编译或复用原生 KV scatter、INT8/FP8 写入 extension。

    Raises:
        RuntimeError: 没有 CUDA 设备。
        RuntimeError: PyTorch extension 编译或加载失败。
    """
    return _EXTENSION.load(verbose)


def materialize_quantized(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    block_table: torch.Tensor,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """物化 block table 引用的量化 K/V 为紧凑的 FP16/BF16 页。

    返回 ``[table.numel(), block, kv_heads, head_dim]`` 的 K/V（第 r 行第 j 列 block 落在
    ``r * max_blocks + j``）和同形连续重映射 block table；``-1`` 映射物理页 0。生产上只被
    ``quantized_prefill_backend='flash_attn'`` 的分页 prefill 使用，另作物化基线与 oracle 对照。
    """
    if out_dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("materialize_quantized 输出只能是 fp16/bf16")
    k_out, v_out = load_extension().materialize_quantized(
        k_cache, v_cache, k_scales, v_scales, block_table.contiguous(), out_dtype
    )
    remapped = torch.arange(block_table.numel(), device=block_table.device, dtype=torch.int32)
    return k_out, v_out, remapped.reshape_as(block_table)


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
    if k_cache.dtype != torch.float8_e4m3fn or v_cache.dtype != torch.float8_e4m3fn:
        raise TypeError("FP8 CUDA backend 只接受 torch.float8_e4m3fn payload")
    if k_scales.dtype != torch.float32 or v_scales.dtype != torch.float32:
        raise TypeError("FP8 CUDA backend 要求 float32 缩放页")
    qmin, qmax = quant_bounds(KVQuantMode.FP8_PER_TOKEN_HEAD)
    # extension ABI 保留可选分数页参数（kernel 内融合分支），主线固定传 None；score_eps 只在有分数页时生效。
    load_extension().store_fp8(
        key, value, slot_mapping, k_cache, v_cache, k_scales, v_scales, None, qmin, qmax, 0.0, KV_SCALE_MIN, True
    )


def store_int8(
    key: torch.Tensor,
    value: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
) -> None:
    """融合量化 K/V 并按 slot 写入 scale-only 对称 INT8 payload 与 FP32 缩放页。

    Args:
        key/value: ``(tokens, kv_heads, head_dim)`` fp16/bf16, 最后一维连续。
        slot_mapping: ``(tokens,)`` int32; ``-1`` 表示 padding, 不写 cache。
        k_cache/v_cache: ``(num_blocks, block_size, kv_heads, head_dim)`` signed int8。
        k_scales/v_scales: ``payload.shape[:-1]`` float32。

    Kernel 内部按 (token, kv_head) 向量定义非有限输入：任一元素为 NaN/Inf 时该
    向量整体收敛到 ``scale=1, payload=0``，与 PyTorch oracle、Triton 写核同一
    定义；wrapper 不做 launch 前的主机同步拒绝。

    Raises:
        TypeError: payload 或缩放页 dtype 不满足对称 INT8 契约。
        RuntimeError: CUDA 不可用或 extension 不能构建。
    """
    if k_cache.dtype != torch.int8 or v_cache.dtype != torch.int8:
        raise TypeError("INT8 CUDA backend 只接受 signed torch.int8 payload")
    if k_scales.dtype != torch.float32 or v_scales.dtype != torch.float32:
        raise TypeError("INT8 CUDA backend 要求 float32 缩放页")
    qmin, qmax = quant_bounds(KVQuantMode.INT8_PER_TOKEN_HEAD)
    # 同 store_fp8：分数页参数固定 None，score_eps 无效。
    load_extension().store_int8(
        key, value, slot_mapping, k_cache, v_cache, k_scales, v_scales, None, qmin, qmax, 0.0, KV_SCALE_MIN, True
    )
