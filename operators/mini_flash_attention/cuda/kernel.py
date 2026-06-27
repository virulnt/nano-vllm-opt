"""native CUDA/CuTe FlashAttention backend 的加载与 Python 包装。

数学核心迁自 mini-flash-attention（见 ``csrc/bindings.cpp`` 顶部的来源说明），本模块只
负责三件事：定位 CUTLASS、按需编译 extension、把 Python 侧的参数契约固定下来。

设计约束：

* **import 不编译。** ``operators.mini_flash_attention.cuda`` 的 ``__init__`` 只做符号导出，
  extension 在第一次真正调用 kernel 时才构建。CPU-only 环境和 CI 收集测试都不会因此触发
  nvcc。要提前构建请显式跑 ``build.sh``。
* **不静默 fallback。** 缺 CUTLASS、缺 CUDA、dtype/page size 不支持时一律抛异常，
  绝不改走 Triton 或 PyTorch 路径——那会让 backend 对照实验失去意义。
* **不硬编码绝对路径。** CUTLASS 按 ``CUTLASS_DIR`` 环境变量、仓库自带的
  ``third_party/cutlass`` submodule 顺序查找。
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

import torch

__all__ = [
    "flash_attn_func_cuda",
    "flash_attn_varlen_func_cuda",
    "flash_attn_with_kvcache_cuda",
    "cutlass_include_dir",
    "load_extension",
]

_THIS_DIR = Path(__file__).resolve().parent
_CSRC_DIR = _THIS_DIR / "csrc"
_REPO_ROOT = _THIS_DIR.parents[2]

_EXTENSION_NAME = "nano_operators_mini_flash_attention_cuda"

# extension 是进程级单例：torch.utils.cpp_extension.load 自带磁盘缓存，但并发首次调用仍
# 可能重复进入编译，用锁把它收敛成一次。
_ext_lock = threading.Lock()
_ext = None


def cutlass_include_dir() -> Path:
    """返回 CUTLASS/CuTe 的 ``include`` 目录。

    查找顺序：``CUTLASS_DIR`` 环境变量 → 仓库内 ``third_party/cutlass``。两者都不存在时
    抛 ``RuntimeError`` 并给出获取方式，不静默跳过 CUDA backend。

    Raises:
        RuntimeError: 找不到 CUTLASS，或找到的目录里没有 ``include/cute``。
    """
    candidates: list[Path] = []
    env_dir = os.environ.get("CUTLASS_DIR")
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    candidates.append(_REPO_ROOT / "third_party" / "cutlass")

    for root in candidates:
        include = root / "include"
        if (include / "cute" / "tensor.hpp").is_file():
            return include

    searched = "\n  ".join(str(c) for c in candidates)
    raise RuntimeError(
        "operators.mini_flash_attention.cuda needs CUTLASS/CuTe headers but none were found.\n"
        f"Searched:\n  {searched}\n"
        "Fix it by either:\n"
        "  export CUTLASS_DIR=/path/to/cutlass\n"
        "or\n"
        "  git clone --depth 1 https://github.com/NVIDIA/cutlass third_party/cutlass"
    )


def _source_files() -> list[str]:
    names = [
        "bindings.cpp",
        "flash.cu",
        "flash_prefill_fp16.cu",
        "flash_prefill_bf16.cu",
        "flash_decode_fp16.cu",
        "flash_decode_bf16.cu",
    ]
    return [str(_CSRC_DIR / name) for name in names]


def load_extension(verbose: bool = False):
    """编译（或复用缓存）并返回 CUDA extension 模块。

    首次调用会触发 nvcc，可能耗时数分钟；因此 benchmark 必须在计时前先调用一次，
    不要把编译计入稳态。
    """
    global _ext
    if _ext is not None:
        return _ext
    with _ext_lock:
        if _ext is not None:
            return _ext

        if not torch.cuda.is_available():
            raise RuntimeError("operators.mini_flash_attention.cuda requires a CUDA device")

        from torch.utils.cpp_extension import load

        include = cutlass_include_dir()
        major, minor = torch.cuda.get_device_capability()
        # kernel 用 SM80 的 mma.m16n8k16 与 cp.async，Ampere 以下没有这两条指令。
        if (major, minor) < (8, 0):
            raise RuntimeError(
                f"operators.mini_flash_attention.cuda requires compute capability >= 8.0, got {major}.{minor}"
            )
        arch = f"{major}{minor}"

        _ext = load(
            name=_EXTENSION_NAME,
            sources=_source_files(),
            extra_include_paths=[str(include), str(_CSRC_DIR)],
            # C++20 是硬要求，不是偏好：CuTe traits 里大量 `using X = Traits::Y;` 依赖
            # C++20 放宽的 typename 规则，用 C++17 编译会在几十处报 "is not a type name"。
            extra_cflags=["-O3", "-std=c++20"],
            extra_cuda_cflags=[
                "-O3",
                "-std=c++20",
                f"-gencode=arch=compute_{arch},code=sm_{arch}",
                "--expt-relaxed-constexpr",
                "--expt-extended-lambda",
                "--use_fast_math",
                # CuTe 的模板深度远超 nvcc 默认告警阈值，不关掉会淹没真实告警。
                "-Xcudafe",
                "--diag_suppress=declared_but_not_referenced",
            ],
            verbose=verbose,
        )
        return _ext


def _check_scale(softmax_scale: float | None) -> float | None:
    if softmax_scale is None:
        return None
    return float(softmax_scale)


def flash_attn_func_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = False,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """dense FlashAttention 前向。

    Args:
        q: ``[batch, seqlen_q, heads, head_dim]``，fp16/bf16，最后一维连续。
        k: ``[batch, seqlen_k, kv_heads, head_dim]``。
        v: 与 ``k`` 同形。
        causal: 是否使用因果掩码（按 ``seqlen_k`` 右对齐，与 Triton backend 一致）。
        softmax_scale: 默认 ``1/sqrt(head_dim)``。

    Returns:
        与 ``q`` 同形同 dtype 的输出。
    """
    return load_extension().flash_attn_func(q, k, v, causal, _check_scale(softmax_scale))


def flash_attn_varlen_func_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    causal: bool = False,
    softmax_scale: float | None = None,
    block_table: torch.Tensor | None = None,
) -> torch.Tensor:
    """varlen / paged prefill。

    Args:
        q: ``[total_q, heads, head_dim]``。
        k: 无 ``block_table`` 时 ``[total_k, kv_heads, head_dim]``；有则为
            ``[num_blocks, page_block_size, kv_heads, head_dim]``。
        v: 与 ``k`` 同形。
        cu_seqlens_q: ``[batch+1]`` int32 前缀和。
        cu_seqlens_k: ``[batch+1]`` int32 前缀和。
        max_seqlen_q: batch 内 Q 的最大长度。
        max_seqlen_k: batch 内 K 的最大长度。
        causal: 因果掩码。
        softmax_scale: 默认 ``1/sqrt(head_dim)``。
        block_table: ``[batch, max_blocks_per_seq]`` int32；给出时走 paged KV。
            ``page_block_size`` 必须是 >=16 的 2 的幂。

    Returns:
        ``[total_q, heads, head_dim]``。
    """
    return load_extension().flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        int(max_seqlen_q),
        int(max_seqlen_k),
        causal,
        _check_scale(softmax_scale),
        block_table,
    )


def flash_attn_with_kvcache_cuda(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    seqlens_k: torch.Tensor | None = None,
    block_table: torch.Tensor | None = None,
    causal: bool = False,
    softmax_scale: float | None = None,
    num_splits: int = 0,
) -> torch.Tensor:
    """flash decoding（``seqlen_q == 1``）。

    Args:
        q: ``[batch, 1, heads, head_dim]``。生产 Triton decode 用的是 ``[batch, heads,
            head_dim]``；这里不按维度猜语义，由调用方显式 ``unsqueeze(1)``。
        k_cache: 无 ``block_table`` 时 ``[batch, seqlen_k, kv_heads, head_dim]``；
            有则为 ``[num_blocks, page_block_size, kv_heads, head_dim]``。
        v_cache: 与 ``k_cache`` 同形。
        seqlens_k: ``[batch]`` int32 实际 context 长度；``None`` 表示用满整个 cache。
        block_table: ``[batch, max_blocks_per_seq]`` int32。
        causal: decode 只有一行 query，通常为 False。
        softmax_scale: 默认 ``1/sqrt(head_dim)``。
        num_splits: ``0`` 表示按占用率启发式自动选择，``1`` 表示禁用 split-KV。

    Returns:
        ``[batch, 1, heads, head_dim]``。
    """
    return load_extension().flash_attn_with_kvcache(
        q,
        k_cache,
        v_cache,
        seqlens_k,
        block_table,
        causal,
        _check_scale(softmax_scale),
        int(num_splits),
    )
