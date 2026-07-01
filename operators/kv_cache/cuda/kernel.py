"""native CUDA INT8 KV store backend 的加载与包装。

import 不编译 extension; 缺 CUDA 或编译失败显式报错, 不回落到 Triton。该 backend 只覆盖
scale-only 对称 signed INT8 写入; FP8 继续由 Triton 生产核处理, 原生 CUDA FP8 明确不在
契约重构范围内。kernel 内部已定义非有限 key/value 的行为(scale=1, payload=0, 与
PyTorch oracle、Triton 写核同一定义), wrapper 不再做 launch 前的主机同步拒绝, 因而
该 backend 支持 CUDA graph capture。
"""

from __future__ import annotations

import threading
from pathlib import Path

import torch

from myvllm.engine.kv_quant import KVQuantMode, quant_bounds
from operators.kv_cache.triton.store_per_token_head import KV_SCALE_MIN, SCORE_EPS

__all__ = ["store_int8", "load_extension"]

_CSRC_DIR = Path(__file__).resolve().parent / "csrc"
_EXTENSION_NAME = "nano_operators_kv_cache_cuda"

_ext_lock = threading.Lock()
_ext = None


def load_extension(verbose: bool = False):
    """编译或复用对称 INT8 写入 extension。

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
                str(_CSRC_DIR / "bindings.cpp"),
                str(_CSRC_DIR / "store_int8.cu"),
            ],
            extra_include_paths=[str(_CSRC_DIR)],
            extra_cflags=["-O3", "-std=c++17"],
            extra_cuda_cflags=[
                "-O3",
                "-std=c++17",
                f"-gencode=arch=compute_{arch},code=sm_{arch}",
            ],
            verbose=verbose,
        )
        return _ext


def store_int8(
    key: torch.Tensor,
    value: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    score_sum: torch.Tensor | None = None,
) -> None:
    """融合量化 K/V 并按 slot 写入 scale-only 对称 INT8 payload 与 FP32 缩放页。

    Args:
        key/value: ``(tokens, kv_heads, head_dim)`` fp16/bf16, 最后一维连续。
        slot_mapping: ``(tokens,)`` int32; ``-1`` 表示 padding, 不写 cache。
        k_cache/v_cache: ``(num_blocks, block_size, kv_heads, head_dim)`` signed int8。
        k_scales/v_scales: ``payload.shape[:-1]`` float32。
        score_sum: 可选 ``(num_blocks,)`` float32; 非 None 时旁挂驱逐分数。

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
        score_sum,
        qmin,
        qmax,
        SCORE_EPS,
        KV_SCALE_MIN,
    )
