"""动态激活量化与后端选择。"""

import torch

from operators.quant import SYM_MAX as _SYM_MAX

_INT8_QUANT_BACKEND: str | None = None
_FP8_QUANT_BACKEND: str | None = None


def set_int8_quant_backend(backend: str) -> None:
    global _INT8_QUANT_BACKEND
    if backend not in ("triton", "cuda"):
        raise ValueError("INT8 激活量化 backend 必须是 'triton' 或 'cuda'")
    _INT8_QUANT_BACKEND = backend


def get_int8_quant_backend() -> str:
    if _INT8_QUANT_BACKEND is None:
        raise RuntimeError("INT8 激活量化 backend 未初始化，需先由 install_process_backends 调用 set_int8_quant_backend")
    return _INT8_QUANT_BACKEND


def set_fp8_quant_backend(backend: str) -> None:
    global _FP8_QUANT_BACKEND
    if backend not in ("triton", "cuda"):
        raise ValueError("FP8 激活量化 backend 必须是 'triton' 或 'cuda'")
    _FP8_QUANT_BACKEND = backend


def get_fp8_quant_backend() -> str:
    if _FP8_QUANT_BACKEND is None:
        raise RuntimeError("FP8 激活量化 backend 未初始化，需先由 install_process_backends 调用 set_fp8_quant_backend")
    return _FP8_QUANT_BACKEND


def quant_per_token(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token INT8 量化，返回 payload 与 FP32 scale。"""
    if get_int8_quant_backend() == "cuda":
        from operators.quant.cuda import quant_per_token as impl
    else:
        from operators.quant.triton import quant_per_token as impl
    return impl(x)


def fp8_quant_per_token(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token FP8 E4M3 量化，返回 payload 与 FP32 scale。"""
    if get_fp8_quant_backend() == "cuda":
        from operators.quant.cuda import fp8_quant_per_token as impl
    else:
        from operators.quant.triton import fp8_quant_per_token as impl
    return impl(x)


def quant_per_channel(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-output-channel INT8 RTN 权重量化；只供 SmoothQuant 等离线 oracle 使用，运行时不在线量化。"""
    absmax = w.abs().amax(dim=-1)
    scale = (absmax / _SYM_MAX).clamp(min=torch.finfo(torch.float16).tiny)
    w_q = (w / scale[:, None]).round().clamp(-_SYM_MAX, _SYM_MAX).to(torch.int8)
    return w_q, scale.to(torch.float16)
