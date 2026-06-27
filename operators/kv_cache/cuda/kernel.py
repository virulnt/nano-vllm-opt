"""native CUDA INT8 KV store backend 的加载与包装。

与 `operators.gemm.cuda`、`operators.w4a16.cuda` 同一套约束：import 不编译、缺 CUDA
显式报错、不静默 fallback 到 triton、走当前 CUDA stream。数学契约与
`operators.kv_cache.pytorch`/`.triton.store_int8` 完全一致，见
`csrc/store_int8.cu` 模块头部注释。

只覆盖 `store_int8`（含 score_sum）——这是 T4 里唯一标为"核心/高风险"的 CUDA
kernel；`store_fp16`（纯 scatter，无数值变换）与 `dequant_int8`（"乙档"评测基准，
非生产路径）优先级更低，是否值得单独写 CUDA backend 留给后续按 spec §11 第 5 项
评估，本 family 暂不提供。
"""

from __future__ import annotations

import threading
from pathlib import Path

import torch

__all__ = ["store_int8", "load_extension"]

_CSRC_DIR = Path(__file__).resolve().parent / "csrc"
_EXTENSION_NAME = "nano_operators_kv_cache_cuda"

_ext_lock = threading.Lock()
_ext = None


def load_extension(verbose: bool = False):
    """编译（或复用缓存）并返回 CUDA extension 模块。"""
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
                "--expt-relaxed-constexpr",
                "--expt-extended-lambda",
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
    k_qparams: torch.Tensor,
    v_qparams: torch.Tensor,
    score_sum: torch.Tensor | None = None,
) -> None:
    """融合量化 K/V 并写入共享 physical slot 的 payload 与 qparams 页（原地写）。

    Args:
        key: ``[tokens, kv_heads, head_dim]`` fp16/bf16，最后一维连续。
        value: 与 ``key`` 同 shape/dtype。
        slot_mapping: ``[tokens]`` int32，``-1`` 表示跳过该 token。
        k_cache: ``[num_blocks, block_size, kv_heads, head_dim]`` uint8，连续，原地写。
        v_cache: 与 ``k_cache`` 同 shape/dtype，原地写。
        k_qparams: ``[num_blocks, block_size, kv_heads, 2]``，dtype 跟随 ``key``，原地写。
        v_qparams: 同 ``k_qparams``，dtype 跟随 ``value``，原地写。
        score_sum: 可选，``[num_blocks]`` float32；非 ``None`` 时原地原子累加
            ``‖V‖₂/(‖K‖₂+eps)`` 到 ``slot // block_size`` 对应的物理块。
    """
    from operators.kv_cache.triton.store_int8 import SCORE_EPS

    load_extension().store_int8(
        key, value, slot_mapping, k_cache, v_cache, k_qparams, v_qparams, score_sum, SCORE_EPS
    )
