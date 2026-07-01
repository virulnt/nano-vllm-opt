"""native CUDA FP16/BF16 scatter、INT8/FP8 KV store backend 的加载与包装。

import 不编译 extension；缺 CUDA 或编译失败直接报错，不回落到 Triton。``store_fp16``
写入原精度分页 payload，并在显式提供 sidecar 时统计驱逐分数；``store_int8`` 与 ``store_fp8`` 分别写入 scale-only 对称
INT8 和 E4M3FN KV；``fused_qk_norm_rope_quant_store`` 只接受冻结的 Qwen3 decode
工作点。量化 kernel 都将非有限 K/V 向量收敛为
``scale=1, payload=0``，wrapper 不做 launch 前主机同步，因此可 CUDA graph capture。
"""

from __future__ import annotations

import threading
from pathlib import Path

import torch

from myvllm.engine.kv_quant import KVQuantMode, quant_bounds
from operators.kv_cache.contracts import KV_SCALE_MIN, SCORE_EPS

__all__ = [
    "fused_qk_norm_rope_quant_store",
    "store_fp16",
    "store_int8",
    "store_fp8",
    "materialize_quantized",
    "load_extension",
]

_NATIVE_DIR = Path(__file__).resolve().parent
_EXTENSION_NAME = "nano_operators_kv_cache_cuda"

_ext_lock = threading.Lock()
_ext = None


def load_extension(verbose: bool = False):
    """编译或复用原生 KV scatter、INT8/FP8 写入 extension。

    Raises:
        RuntimeError: 没有 CUDA 设备。
        RuntimeError: PyTorch extension 编译或加载失败。
    """
    global _ext
    if _ext is not None:
        return _ext
    with _ext_lock:
        if _ext is not None:
            return _ext
        if not torch.cuda.is_available():
            raise RuntimeError("operators.kv_cache.cuda requires a CUDA device")

        from torch.utils.cpp_extension import load

        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}"
        _ext = load(
            name=_EXTENSION_NAME,
            sources=[
                str(_NATIVE_DIR / "store_fp16.cu"),
                str(_NATIVE_DIR / "store_int8.cu"),
                str(_NATIVE_DIR / "fused_qk_norm_rope_store.cu"),
                str(_NATIVE_DIR / "store_fp8.cu"),
                str(_NATIVE_DIR / "materialize_quantized.cu"),
            ],
            extra_include_paths=[str(_NATIVE_DIR)],
            extra_cflags=["-O3", "-std=c++17"],
            extra_cuda_cflags=[
                "-O3",
                "-std=c++17",
                f"-gencode=arch=compute_{arch},code=sm_{arch}",
            ],
            verbose=verbose,
        )
        return _ext


def fused_qk_norm_rope_quant_store(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    eps: float,
    cos_sin_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    score_sum: torch.Tensor | None = None,
    *,
    layer_id: int,
) -> torch.Tensor:
    """融合 Qwen3 decode Q/K Norm、RoPE 与量化 KV 分页写入。

    Args:
        qkv: 连续 ``(M, 6144)`` FP16/BF16 projection 输出；Q 段原地改写。
        positions: 连续 CUDA int64 ``(M,)`` 绝对位置。
        q_norm_weight/k_norm_weight: 连续 ``(128,)`` RMSNorm weight。
        eps: Q/K RMSNorm epsilon。
        cos_sin_cache: 连续 FP32 ``(max_position, 1, 128)`` NeoX cache。
        slot_mapping: 连续 CUDA int32 ``(M,)``；-1 只屏蔽 KV 写入。
        k_cache/v_cache: 连续 ``(blocks, 16, 8, 128)`` 量化 payload。
        k_scales/v_scales: 连续 FP32 ``payload.shape[:-1]`` 缩放页。
        score_sum: 可选连续 FP32 ``(blocks, 16, 8)`` 驱逐分数页。
        layer_id: 当前 attention 层号；0 覆盖，后续层 atomic accumulate。

    Returns:
        与 ``qkv`` 共享 storage 的 ``(M, 32, 128)`` query view。

    Raises:
        TypeError: payload 不是 INT8/E4M3FN，或 scale dtype 错误。
        ValueError: score layout 或 layer_id 非法。
        RuntimeError: native 层检测到非 sm_89 或冻结 shape/layout/device 不满足。
    """
    if k_cache.dtype == torch.int8 and v_cache.dtype == torch.int8:
        mode = KVQuantMode.INT8_PER_TOKEN_HEAD
    elif k_cache.dtype == torch.float8_e4m3fn and v_cache.dtype == torch.float8_e4m3fn:
        mode = KVQuantMode.FP8_PER_TOKEN_HEAD
    else:
        raise TypeError("fused QK preprocess 只接受同 dtype INT8/E4M3FN payload")
    if k_scales.dtype != torch.float32 or v_scales.dtype != torch.float32:
        raise TypeError("fused QK preprocess 要求 float32 缩放页")
    if type(layer_id) is not int or layer_id < 0:
        raise ValueError("layer_id 必须是非负 int")
    target = _validate_score_sum(qkv, k_cache, score_sum, layer_id)
    qmin, qmax = quant_bounds(mode)
    return load_extension().fused_qk_norm_rope_quant_store(
        qkv,
        positions,
        q_norm_weight,
        k_norm_weight,
        float(eps),
        cos_sin_cache,
        slot_mapping,
        k_cache,
        v_cache,
        k_scales,
        v_scales,
        target,
        qmin,
        qmax,
        KV_SCALE_MIN,
        SCORE_EPS,
        layer_id == 0,
    )


def materialize_quantized(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    block_table: torch.Tensor,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """物化 block table 引用的量化 K/V，供乙档 benchmark 与 oracle 对照。

    返回紧凑的 FP16/BF16 K/V 和同形连续重映射 block table；此入口不接生产 attention。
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
    score_sum: torch.Tensor | None = None,
    *,
    layer_id: int = 0,
) -> None:
    """按 slot mapping 原样 scatter FP16/BF16 K/V 到分页 cache。

    Args:
        key/value: ``(tokens, kv_heads, head_dim)`` FP16/BF16，token 内二维行连续。
        slot_mapping: ``(tokens,)`` int32；``-1`` 表示 padding，不修改对应 cache。
        k_cache/v_cache: 连续 ``(blocks, block_size, kv_heads, head_dim)``，dtype 与输入相同。
        score_sum: 可选连续 FP32 ``(blocks, block_size, kv_heads)`` 分数页。
        layer_id: 当前 attention 层号；0 覆盖重用物理槽，后续层累加。

    Raises:
        RuntimeError: 输入不在同一 CUDA device 或违反原生 kernel 的 layout 契约。
    """
    target = _validate_score_sum(key, k_cache, score_sum, layer_id)
    load_extension().store_fp16(key, value, slot_mapping, k_cache, v_cache, target, SCORE_EPS, layer_id == 0)


def _validate_score_sum(
    key: torch.Tensor,
    k_cache: torch.Tensor,
    score_sum: torch.Tensor | None,
    layer_id: int,
) -> torch.Tensor | None:
    if score_sum is None:
        return None
    if score_sum.dtype != torch.float32:
        raise TypeError("score_sum 必须为 float32")
    if tuple(score_sum.shape) != tuple(k_cache.shape[:-1]) or not score_sum.is_contiguous():
        raise ValueError("score_sum 必须为连续 [num_blocks, block_size, kv_heads]")
    if score_sum.device != key.device:
        raise ValueError("score_sum 必须与输入位于同一 CUDA device")
    if type(layer_id) is not int or layer_id < 0:
        raise ValueError("启用 score_sum 时 layer_id 必须是非负 int")
    return score_sum


def store_fp8(
    key: torch.Tensor,
    value: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    score_sum: torch.Tensor | None = None,
    *,
    layer_id: int = 0,
) -> None:
    """量化 K/V 为 E4M3FN payload 并按 slot 写入 FP32 缩放页。

    非有限向量写成 ``scale=1, payload=0``；FP8 转换前在有限 E4M3FN 区间钳位。
    """
    if k_cache.dtype != torch.float8_e4m3fn or v_cache.dtype != torch.float8_e4m3fn:
        raise TypeError("FP8 CUDA backend 只接受 torch.float8_e4m3fn payload")
    if k_scales.dtype != torch.float32 or v_scales.dtype != torch.float32:
        raise TypeError("FP8 CUDA backend 要求 float32 缩放页")
    target = _validate_score_sum(key, k_cache, score_sum, layer_id)
    qmin, qmax = quant_bounds(KVQuantMode.FP8_PER_TOKEN_HEAD)
    load_extension().store_fp8(
        key,
        value,
        slot_mapping,
        k_cache,
        v_cache,
        k_scales,
        v_scales,
        target,
        qmin,
        qmax,
        SCORE_EPS,
        KV_SCALE_MIN,
        layer_id == 0,
    )


def store_int8(
    key: torch.Tensor,
    value: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    score_sum: torch.Tensor | None = None,
    *,
    layer_id: int = 0,
) -> None:
    """融合量化 K/V 并按 slot 写入 scale-only 对称 INT8 payload 与 FP32 缩放页。

    Args:
        key/value: ``(tokens, kv_heads, head_dim)`` fp16/bf16, 最后一维连续。
        slot_mapping: ``(tokens,)`` int32; ``-1`` 表示 padding, 不写 cache。
        k_cache/v_cache: ``(num_blocks, block_size, kv_heads, head_dim)`` signed int8。
        k_scales/v_scales: ``payload.shape[:-1]`` float32。
        score_sum: 可选连续 ``(num_blocks, block_size, kv_heads)`` float32 分数表。
        layer_id: 当前 attention 层号；0 覆盖，后续层累加。

    Kernel 内部按 (token, kv_head) 向量定义非有限输入：任一元素为 NaN/Inf 时该
    向量整体收敛到 ``scale=1, payload=0``，与 PyTorch oracle、Triton 写核同一
    定义（不再由本 wrapper 主机同步拒绝，见模块 docstring）。

    Raises:
        TypeError: payload 或缩放页 dtype 不满足对称 INT8 契约。
        RuntimeError: CUDA 不可用或 extension 不能构建。
    """
    if k_cache.dtype != torch.int8 or v_cache.dtype != torch.int8:
        raise TypeError("INT8 CUDA backend 只接受 signed torch.int8 payload")
    if k_scales.dtype != torch.float32 or v_scales.dtype != torch.float32:
        raise TypeError("INT8 CUDA backend 要求 float32 缩放页")
    target = _validate_score_sum(key, k_cache, score_sum, layer_id)
    qmin, qmax = quant_bounds(KVQuantMode.INT8_PER_TOKEN_HEAD)
    extension = load_extension()
    extension.store_int8(
        key,
        value,
        slot_mapping,
        k_cache,
        v_cache,
        k_scales,
        v_scales,
        target,
        qmin,
        qmax,
        SCORE_EPS,
        KV_SCALE_MIN,
        layer_id == 0,
    )
