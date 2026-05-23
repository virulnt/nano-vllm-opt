"""Hugging Face Kernel Hub 预编译 Marlin W4A16 后端。

量化工具与推理 kernel 完全解耦：权重来自 llm-compressor 的标准产物，加载器
转换为内部布局后，本模块只负责一次性 Marlin 重排和 GEMM 调用。
"""

from __future__ import annotations

import weakref

import torch

_KERNEL_REPO = "RedHatAI/quantization"
# 固定到包含 Torch 2.10/CUDA 12.8 x86_64 预编译产物的提交，避免跟随 Hub main 漂移。
_KERNEL_REVISION = "ba53cf71feee9278fb97cd070564c70bfc16702e"
_quantization = None
_IMPORT_ERROR: Exception | None = None


def _load_quantization_kernel():
    global _quantization, _IMPORT_ERROR
    if _quantization is not None:
        return _quantization
    try:
        from kernels import get_kernel

        _quantization = get_kernel(_KERNEL_REPO, revision=_KERNEL_REVISION)
    except Exception as exc:
        _IMPORT_ERROR = exc
        raise RuntimeError(
            "无法加载预编译 Marlin kernel；请先执行 "
            "`uv sync --extra quant --extra marlin`，并确认可访问 Hugging Face Hub。"
        ) from exc
    return _quantization


def marlin_available() -> bool:
    """当前环境是否具备加载预编译 Marlin kernel 的基础条件。"""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        return False
    try:
        from kernels import has_kernel

        return has_kernel(_KERNEL_REPO, revision=_KERNEL_REVISION)
    except Exception:
        return False


def _permute_scales(scales: torch.Tensor, size_k: int, size_n: int, group_size: int):
    # Marlin MMA tile 要求的列置换，与 vLLM 的公开 marlin_utils 契约一致。
    scale_perm: list[int] = []
    for i in range(8):
        scale_perm.extend(i + 8 * j for j in range(8))
    scale_perm_single: list[int] = []
    for i in range(4):
        scale_perm_single.extend(2 * i + j for j in (0, 1, 8, 9, 16, 17, 24, 25))
    perm = scale_perm if group_size < size_k and group_size != -1 else scale_perm_single
    return scales.reshape(-1, len(perm))[:, perm].reshape(-1, size_n).contiguous()


_CACHE: dict[tuple[int, torch.dtype], tuple[torch.Tensor, ...]] = {}


def _prepare(qweight: torch.Tensor, scales: torch.Tensor, group_size: int, dtype: torch.dtype):
    key = (id(qweight), dtype)
    if key in _CACHE:
        return _CACHE[key]
    quantization = _load_quantization_kernel()

    size_k = qweight.shape[0] * 8
    size_n = qweight.shape[1]
    empty = torch.empty(0, dtype=torch.int32, device=qweight.device)
    repacked = quantization.gptq_marlin_repack(
        qweight.contiguous(), empty, size_k, size_n, 4
    )
    permuted_scales = _permute_scales(
        scales.to(dtype).contiguous(), size_k, size_n, group_size
    )
    workspace = torch.zeros(size_n // 64 * 16, dtype=torch.int32, device=qweight.device)
    result = (repacked, permuted_scales, empty, workspace)
    _CACHE[key] = result
    weakref.finalize(qweight, _CACHE.pop, key, None)
    return result


def marlin_gemm(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """调用独立 Marlin kernel 计算 W4A16 线性层。"""
    repacked, permuted_scales, empty, workspace = _prepare(
        qweight, scales, group_size, x.dtype
    )
    quantization = _load_quantization_kernel()
    size_k = qweight.shape[0] * 8
    size_n = qweight.shape[1]
    flat = x.reshape(-1, size_k)
    out = quantization.gptq_marlin_gemm(
        flat,
        None,
        repacked,
        permuted_scales,
        None,
        None,
        None,
        None,
        workspace,
        quantization.scalar_types.uint4b8,
        flat.shape[0],
        size_n,
        size_k,
        True,
        False,
        True,
        False,
    )
    return out.reshape(*x.shape[:-1], size_n)
