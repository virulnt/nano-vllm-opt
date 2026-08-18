"""动态激活量化与后端选择。"""

import torch

_FP8_QUANT_BACKEND = "cuda"


def set_fp8_quant_backend(backend: str) -> None:
    global _FP8_QUANT_BACKEND
    if backend != "cuda":
        raise ValueError("FP8 激活量化 backend 必须是 'cuda'")
    _FP8_QUANT_BACKEND = backend


def get_fp8_quant_backend() -> str:
    if _FP8_QUANT_BACKEND is None:
        raise RuntimeError("FP8 激活量化 backend 未初始化，需先由 install_process_backends 调用 set_fp8_quant_backend")
    return _FP8_QUANT_BACKEND


def fp8_quant_per_token(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token FP8 E4M3 量化，返回 payload 与 FP32 scale。"""
    from operators.quant.cuda import fp8_quant_per_token as impl
    return impl(x)


