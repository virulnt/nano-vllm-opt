"""Qwen3 decode 融合 Q/K RMSNorm、NeoX RoPE 与 scale-only INT8/FP8 分页 KV 写入的惰性加载和 Python 包装。
缺 CUDA 或构建失败显式报错而不回退；非有限向量编码为 ``scale=1, payload=0``，且不在 launch 前同步。
本模块入口不接受驱逐分数页；带 ``score_sum`` 的写入见 ``operators.kv_scoring.cuda``。"""

from __future__ import annotations

import threading
from pathlib import Path

import torch

from operators.kv.contracts import KV_SCALE_MIN, KVQuantMode, quant_bounds

__all__ = ["fused_qk_norm_rope_quant_store", "load_extension"]

_NATIVE_DIR = Path(__file__).resolve().parent
# reduce.cuh（block_reduce / score_ratio / atomic_add_score）与 KV store kernel 共用一份，随 kv/cuda 维护。
_KV_NATIVE_DIR = _NATIVE_DIR.parents[1] / "kv" / "cuda"
_EXTENSION_NAME = "nano_operators_attention_preprocess_cuda"

_ext_lock = threading.Lock()
_ext = None


def load_extension(verbose: bool = False):
    """编译或复用 fused QK preprocess extension。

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
            raise RuntimeError("operators.attention.cuda.qk_norm_rope_store requires a CUDA device")

        from torch.utils.cpp_extension import load

        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}"
        _ext = load(
            name=_EXTENSION_NAME,
            sources=[str(_NATIVE_DIR / "qk_norm_rope_store.cu")],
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

    Returns:
        与 ``qkv`` 共享 storage 的 ``(M, 32, 128)`` query view。

    Raises:
        TypeError: payload 不是 INT8/E4M3FN，或 scale dtype 错误。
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
    qmin, qmax = quant_bounds(mode)
    # extension ABI 保留可选分数页参数（kernel 内融合分支），主线固定传 None；score_eps 只在有分数页时生效。
    return load_extension().fused_qk_norm_rope_quant_store(
        qkv, positions, q_norm_weight, k_norm_weight, float(eps), cos_sin_cache, slot_mapping,
        k_cache, v_cache, k_scales, v_scales, None, qmin, qmax, KV_SCALE_MIN, 0.0, True,
    )


