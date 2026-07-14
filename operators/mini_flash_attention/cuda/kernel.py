"""原生 CUDA/CuTe FlashAttention backend 的惰性 extension 加载和 Python 参数包装。
CUTLASS、CUDA、dtype 或 page size 不可用时显式报错，不回退到 Triton 或 PyTorch。"""

from __future__ import annotations

import functools
import os
import threading
from pathlib import Path

import torch

from operators.mini_flash_attention.quantized_decode import auto_quantized_decode_num_splits

__all__ = [
    "cutlass_include_dir",
    "flash_attn_func_cuda",
    "flash_attn_varlen_func_cuda",
    "flash_attn_with_kvcache_cuda",
    "load_extension",
    "paged_decode_quantized_cuda",
    "paged_decode_quantized_cuda_auto",
    "paged_decode_quantized_fp8_cuda",
    "paged_decode_quantized_fp8_cuda_auto",
    "paged_prefill_quantized_cuda",
]

_THIS_DIR = Path(__file__).resolve().parent
_NATIVE_DIR = _THIS_DIR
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
        "kernel.cu",
        "flash.cu",
        "flash_prefill_fp16.cu",
        "flash_prefill_bf16.cu",
        "flash_decode_fp16.cu",
        "flash_decode_bf16.cu",
        "paged_decode_quantized.cu",
        "paged_prefill_quantized.cu",
        "paged_decode_quantized_splitk.cu",
        "paged_decode_quantized_merge.cu",
    ]
    return [str(_NATIVE_DIR / name) for name in names]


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
            extra_include_paths=[str(include), str(_NATIVE_DIR)],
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


# SM89 上 D=256 变体使用 127/128 registers per thread，128-thread CTA 因此最多 4 个同时驻留。
# neutral heuristic 仍决定总工作量；这里只把它产生的 CTA 总数向下贴到完整 wave，避免低 batch
# 多出一个很短的尾 wave。D=128、其它架构以及不足一个 wave 的网格保持原路由。
_SM89_D256_RESIDENT_CTAS_PER_SM = 4


@functools.cache
def _cuda_device_geometry(device_index: int) -> tuple[tuple[int, int], int]:
    props = torch.cuda.get_device_properties(device_index)
    return (props.major, props.minor), props.multi_processor_count


def _wave_align_quantized_decode_splits(
    num_splits: int,
    *,
    batch: int,
    num_q_heads: int,
    head_dim: int,
    compute_capability: tuple[int, int],
    sm_count: int,
) -> int:
    """把 SM89/D=256 的 split-K CTA 数收敛到完整 residency wave。"""
    if compute_capability != (8, 9) or head_dim != 256:
        return num_splits

    ctas_per_split = batch * num_q_heads
    ctas_per_wave = sm_count * _SM89_D256_RESIDENT_CTAS_PER_SM
    full_waves = ctas_per_split * num_splits // ctas_per_wave
    if full_waves == 0:
        return num_splits

    aligned_splits = full_waves * ctas_per_wave // ctas_per_split
    return max(1, min(num_splits, aligned_splits))


def _auto_quantized_decode_num_splits_cuda(max_context_len: int, q: torch.Tensor) -> int:
    num_splits = auto_quantized_decode_num_splits(max_context_len, q.shape[1], q.shape[0])
    if not q.is_cuda:
        return num_splits
    device_index = q.device.index if q.device.index is not None else torch.cuda.current_device()
    compute_capability, sm_count = _cuda_device_geometry(device_index)
    return _wave_align_quantized_decode_splits(
        num_splits,
        batch=q.shape[0],
        num_q_heads=q.shape[1],
        head_dim=q.shape[-1],
        compute_capability=compute_capability,
        sm_count=sm_count,
    )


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


def paged_prefill_quantized_cuda(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    block_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """Fused scale-only INT8/FP8 paged prefill CUDA kernel.

    Directly dereferences physical block table and FP32 scale pages; it neither
    materializes dense K/V nor substitutes another backend. One CTA computes a
    64-row query tile for one ``q_head``: the K/V tile is dequantized into shared
    memory once and shared by all 64 rows, and QK/PV run on ``mma.m16n8k16``
    through the CuTe prefill template. Dequantized K/V round to the model dtype
    before the MMA (tensor-core operand precision, same as the Triton path), so
    this is not bit-identical to an FP32-accumulating scalar implementation.
    Because a CTA streams a full KV tile regardless of query length, ``q_len == 1``
    rows in a mixed batch cost several times the dedicated decode kernel. The
    causal mask is right-aligned for cached-prefix/chunked prefill and the call is
    graph-capturable after the extension is built.

    Requires ``head_dim`` in {64, 128, 256}, a power-of-two page ``block_size >= 16``,
    and 16-byte aligned ``q`` rows; anything else raises instead of falling back.

    Args:
        q: FP16/BF16 ``[total_q, q_heads, head_dim]`` query rows.
        k_cache: INT8 or E4M3FN ``[blocks, block_size, kv_heads, head_dim]``.
        v_cache: Matching V payload pages.
        k_scales: FP32 ``k_cache.shape[:-1]`` scale pages.
        v_scales: FP32 ``v_cache.shape[:-1]`` scale pages.
        block_table: int32 ``[batch, max_blocks]`` physical page indices.
        cu_seqlens_q: int32 ``[batch + 1]`` new-query prefix sums.
        cu_seqlens_k: int32 ``[batch + 1]`` total-KV prefix sums.
        softmax_scale: Optional attention scale; defaults to ``1/sqrt(head_dim)``.

    Returns:
        ``[total_q, q_heads, head_dim]`` in ``q.dtype``.

    Raises:
        TypeError: K/V payload dtypes do not form a supported matching pair.
    """
    if k_cache.dtype not in (torch.int8, torch.float8_e4m3fn) or v_cache.dtype != k_cache.dtype:
        raise TypeError("quantized CUDA paged prefill requires matching int8 or float8_e4m3fn K/V payload")
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** -0.5
    return load_extension().paged_prefill_quantized(
        q,
        k_cache,
        v_cache,
        k_scales,
        v_scales,
        block_table,
        cu_seqlens_q,
        cu_seqlens_k,
        float(softmax_scale),
    )


def paged_decode_quantized_fp8_cuda(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    block_table: torch.Tensor,
    context_lens: torch.Tensor,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """FP8 E4M3FN scale-only paged decode 的原生 CUDA warp 协作入口。

    FP8 与 INT8 共享分页寻址、online softmax 和四 warp 协作映射，仅 payload widening
    不同；保留独立入口用于在调用边界锁定 FP8 dtype。
    """
    if k_cache.dtype != torch.float8_e4m3fn or v_cache.dtype != torch.float8_e4m3fn:
        raise TypeError("FP8 CUDA decode requires float8_e4m3fn K/V payload")
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** -0.5
    return paged_decode_quantized_cuda(
        q, k_cache, v_cache, k_scales, v_scales, block_table, context_lens, softmax_scale
    )


def paged_decode_quantized_fp8_cuda_auto(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    block_table: torch.Tensor,
    context_lens: torch.Tensor,
    softmax_scale: float | None = None,
    *,
    max_context_len: int | None = None,
    num_splits: int | None = None,
) -> torch.Tensor:
    """FP8 CUDA decode，按显式 host 元数据在单核与 split-K 之间路由。

    split 数先由 backend-neutral 的 ``auto_quantized_decode_num_splits`` 决定；原生 CUDA
    再按已知的 SM89/D=256 residency wave 收敛低 batch 尾波。FP8 与 INT8 仍共用 CUDA
    kernel 和修正规则，不读取 device ``context_lens`` 做同步。

    Raises:
        TypeError: K/V 不是匹配的 E4M3FN payload。
        ValueError: 请求 split-K 却未提供 host-side ``max_context_len``。
    """
    if k_cache.dtype != torch.float8_e4m3fn or v_cache.dtype != torch.float8_e4m3fn:
        raise TypeError("FP8 CUDA decode requires float8_e4m3fn K/V payload")
    return paged_decode_quantized_cuda_auto(
        q,
        k_cache,
        v_cache,
        k_scales,
        v_scales,
        block_table,
        context_lens,
        softmax_scale,
        max_context_len=max_context_len,
        num_splits=num_splits,
    )


def paged_decode_quantized_cuda(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    block_table: torch.Tensor,
    context_lens: torch.Tensor,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """原生 CUDA 融合量化（INT8/FP8）paged decode（单核，无 split-K）。

    冻结工作点之外显式报错，不静默降级或走近似档位：payload 为 signed INT8 或
    E4M3FN、head_dim∈{128, 256}、block_size=16、num_q_heads 整除 num_kv_heads。

    Args:
        q: ``[batch, num_q_heads, head_dim]``，fp16/bf16，最后一维连续。
        k_cache/v_cache: ``[num_blocks, block_size, num_kv_heads, head_dim]``，
            signed ``torch.int8`` 或 ``torch.float8_e4m3fn``，必须连续，且基址 16 字节对齐——
            kernel 每 lane 做一次 128 位向量载入，连续性不蕴含对齐（非零
            ``storage_offset`` 的 1-byte 视图可能错位），错位输入显式报错而非退回窄载入。
        k_scales/v_scales: ``payload.shape[:-1]``，``float32``，必须连续。
        block_table: ``[batch, max_blocks]``，int32。
        context_lens: ``[batch]``，int32。
        softmax_scale: 默认 ``1/sqrt(head_dim)``。

    Returns:
        ``[batch, num_q_heads, head_dim]``，与 ``q`` 同 dtype。

    Raises:
        RuntimeError: shape/dtype 不满足 v1 冻结工作点、payload 未 16 字节对齐，或
            CUDA 不可用/extension 编译失败。
    """
    return load_extension().paged_decode_quantized(
        q,
        k_cache,
        v_cache,
        k_scales,
        v_scales,
        block_table,
        context_lens,
        _check_scale(softmax_scale),
    )


def paged_decode_quantized_cuda_auto(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    block_table: torch.Tensor,
    context_lens: torch.Tensor,
    softmax_scale: float | None = None,
    *,
    max_context_len: int | None = None,
    num_splits: int | None = None,
) -> torch.Tensor:
    """原生 CUDA INT8/FP8 量化 decode，自动在单核与 split-K 之间路由。

    路由先使用 backend-neutral 的 ``auto_quantized_decode_num_splits``，再对 SM89/D=256
    按当前 kernel 的 residency wave 收敛 CTA 总数；两步都只依赖 host 元数据。
    ``max_context_len`` 语义与 Triton 版一致：runner 已知的 host-side 整数，提供它才会在
    长上下文启用 split-K；不提供则固定单核，避免为设备 ``context_lens`` 做 host 同步。
    ``num_splits`` 显式给出时跳过启发式，便于复现 benchmark 或强制某条路径。

    Raises:
        ValueError: ``num_splits > 1`` 但未提供 ``max_context_len``。
        RuntimeError: shape/dtype 不满足 v1 冻结工作点，或 CUDA 不可用。
    """
    if num_splits is None:
        num_splits = (
            _auto_quantized_decode_num_splits_cuda(max_context_len, q) if max_context_len is not None else 1
        )
    if num_splits <= 1:
        return paged_decode_quantized_cuda(
            q, k_cache, v_cache, k_scales, v_scales, block_table, context_lens, softmax_scale
        )
    if max_context_len is None:
        raise ValueError("split-K decode 需要调用方提供 max_context_len")

    block_size = 16  # v1 冻结工作点
    # 对齐到 block_size，保证一个 split 内的 tile 不跨两个物理页；对齐后 splits 数
    # 可能比启发式给出的更小，与 Triton 版 paged_decode_quantized_splitk 同一处理。
    kv_per_split = -(-max_context_len // num_splits // block_size) * block_size
    num_splits = -(-max_context_len // kv_per_split)

    partial_out, partial_lse = load_extension().paged_decode_quantized_splitk(
        q,
        k_cache,
        v_cache,
        k_scales,
        v_scales,
        block_table,
        context_lens,
        kv_per_split,
        num_splits,
        _check_scale(softmax_scale),
    )
    return load_extension().paged_decode_quantized_merge(partial_out, partial_lse)
