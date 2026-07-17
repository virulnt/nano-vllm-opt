"""驱逐分数页的 CUDA 入口：原精度 K/V 的分数由本包独立 extension 归约；INT8 / FP8 / fused QK 的分数由
``operators.kv.cuda`` 与 ``operators.attention.preprocess.cuda`` 的 store kernel 内融合分支产出，本模块只校验分数页并
把它交给同一个 extension ABI。缺 CUDA 或构建失败显式报错而不回退。"""

from __future__ import annotations

import threading
from pathlib import Path

import torch

from operators.kv.contracts import KV_SCALE_MIN, KVQuantMode, quant_bounds
from operators.kv_scoring.contracts import SCORE_EPS, validate_score_sum

__all__ = [
    "fused_qk_norm_rope_quant_store_with_score",
    "load_extension",
    "store_fp16_score",
    "store_fp8_with_score",
    "store_int8_with_score",
]

_NATIVE_DIR = Path(__file__).resolve().parent
# reduce.cuh（block_reduce / score_ratio / atomic_add_score）与 KV store kernel 共用一份，随 kv/cuda 维护。
_KV_NATIVE_DIR = _NATIVE_DIR.parents[1] / "kv" / "cuda"
_EXTENSION_NAME = "nano_operators_kv_scoring_cuda"

_ext_lock = threading.Lock()
_ext = None


def load_extension(verbose: bool = False):
    """编译或复用原精度 K/V 分数归约 extension。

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
            raise RuntimeError("operators.kv_scoring.cuda requires a CUDA device")

        from torch.utils.cpp_extension import load

        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}"
        _ext = load(
            name=_EXTENSION_NAME,
            sources=[str(_NATIVE_DIR / "store_fp16_score.cu")],
            extra_include_paths=[str(_NATIVE_DIR), str(_KV_NATIVE_DIR)],
            extra_cflags=["-O3", "-std=c++17"],
            extra_cuda_cflags=[
                "-O3",
                "-std=c++17",
                f"-gencode=arch=compute_{arch},code=sm_{arch}",
            ],
            verbose=verbose,
        )
        return _ext


def store_fp16_score(
    key: torch.Tensor,
    value: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_cache: torch.Tensor,
    score_sum: torch.Tensor,
    *,
    layer_id: int,
) -> None:
    """按 (token, kv_head) 归约写入前 FP16/BF16 K/V 的驱逐分数到分数页。

    Args:
        key/value: ``(tokens, kv_heads, head_dim)`` FP16/BF16，head_dim 连续。
        slot_mapping: ``(tokens,)`` 连续 int32；-1 表示 padding，不写分数。
        k_cache: 只用来核对分数页 layout ``payload.shape[:-1]``，不读写。
        score_sum: 连续 FP32 ``(blocks, block_size, kv_heads)`` 分数页；layer 0 覆盖，后续层累加。
        layer_id: 当前 attention 层号。

    Raises:
        TypeError / ValueError: 分数页 layout、device 或 layer_id 不满足契约。
        RuntimeError: 输入违反原生 kernel 的 layout 契约。
    """
    validate_score_sum(score_sum, k_cache=k_cache, device=key.device, layer_id=layer_id)
    load_extension().store_fp16_score(key, value, slot_mapping, score_sum, SCORE_EPS, layer_id == 0)


def store_int8_with_score(
    key: torch.Tensor,
    value: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    score_sum: torch.Tensor,
    *,
    layer_id: int,
) -> None:
    """``operators.kv.cuda.store_int8`` 的带分数页变体：同一个 kernel，打开融合的分数归约分支。"""
    from operators.kv.cuda import load_extension as load_kv_extension

    if k_cache.dtype != torch.int8 or v_cache.dtype != torch.int8:
        raise TypeError("INT8 CUDA backend 只接受 signed torch.int8 payload")
    if k_scales.dtype != torch.float32 or v_scales.dtype != torch.float32:
        raise TypeError("INT8 CUDA backend 要求 float32 缩放页")
    validate_score_sum(score_sum, k_cache=k_cache, device=key.device, layer_id=layer_id)
    qmin, qmax = quant_bounds(KVQuantMode.INT8_PER_TOKEN_HEAD)
    load_kv_extension().store_int8(
        key, value, slot_mapping, k_cache, v_cache, k_scales, v_scales, score_sum, qmin, qmax, SCORE_EPS,
        KV_SCALE_MIN, layer_id == 0,
    )


def store_fp8_with_score(
    key: torch.Tensor,
    value: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    score_sum: torch.Tensor,
    *,
    layer_id: int,
) -> None:
    """``operators.kv.cuda.store_fp8`` 的带分数页变体：同一个 kernel，打开融合的分数归约分支。"""
    from operators.kv.cuda import load_extension as load_kv_extension

    if k_cache.dtype != torch.float8_e4m3fn or v_cache.dtype != torch.float8_e4m3fn:
        raise TypeError("FP8 CUDA backend 只接受 torch.float8_e4m3fn payload")
    if k_scales.dtype != torch.float32 or v_scales.dtype != torch.float32:
        raise TypeError("FP8 CUDA backend 要求 float32 缩放页")
    validate_score_sum(score_sum, k_cache=k_cache, device=key.device, layer_id=layer_id)
    qmin, qmax = quant_bounds(KVQuantMode.FP8_PER_TOKEN_HEAD)
    load_kv_extension().store_fp8(
        key, value, slot_mapping, k_cache, v_cache, k_scales, v_scales, score_sum, qmin, qmax, SCORE_EPS,
        KV_SCALE_MIN, layer_id == 0,
    )


def fused_qk_norm_rope_quant_store_with_score(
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
    score_sum: torch.Tensor,
    *,
    layer_id: int,
) -> torch.Tensor:
    """``operators.attention.preprocess.cuda.fused_qk_norm_rope_quant_store`` 的带分数页变体：同一个 kernel。"""
    from operators.attention.preprocess.cuda import load_extension as load_preprocess_extension

    if k_cache.dtype == torch.int8 and v_cache.dtype == torch.int8:
        mode = KVQuantMode.INT8_PER_TOKEN_HEAD
    elif k_cache.dtype == torch.float8_e4m3fn and v_cache.dtype == torch.float8_e4m3fn:
        mode = KVQuantMode.FP8_PER_TOKEN_HEAD
    else:
        raise TypeError("fused QK preprocess 只接受同 dtype INT8/E4M3FN payload")
    if k_scales.dtype != torch.float32 or v_scales.dtype != torch.float32:
        raise TypeError("fused QK preprocess 要求 float32 缩放页")
    validate_score_sum(score_sum, k_cache=k_cache, device=qkv.device, layer_id=layer_id)
    qmin, qmax = quant_bounds(mode)
    return load_preprocess_extension().fused_qk_norm_rope_quant_store(
        qkv, positions, q_norm_weight, k_norm_weight, float(eps), cos_sin_cache, slot_mapping,
        k_cache, v_cache, k_scales, v_scales, score_sum, qmin, qmax, KV_SCALE_MIN, SCORE_EPS, layer_id == 0,
    )
