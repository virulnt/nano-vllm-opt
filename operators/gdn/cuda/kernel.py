"""CUDA Gated RMSNorm + dynamic FP8 activation quant 的加载与包装。

入口只接受 Qwen3.5 GDN 的 ``x/gate: [M, H, K]`` FP16/BF16 CUDA layout；每个 head
独立 RMSNorm，同一 token 的全部 heads 共用一个 FP8 scale。结果可直接展平为
``[M, H*K]`` 交给 out_proj。不支持的布局显式报错，不转交 PyTorch 或 Triton。
"""

from __future__ import annotations

import threading
from pathlib import Path

import torch

__all__ = ["gated_rmsnorm_quantized_fp8", "load_extension"]

_NATIVE_DIR = Path(__file__).resolve().parent
_EXTENSION_NAME = "nano_operators_gdn_cuda"

_ext_lock = threading.Lock()
_ext = None


def load_extension(verbose: bool = False):
    """编译（或复用缓存）并返回 GDN CUDA extension 模块。"""
    global _ext
    if _ext is not None:
        return _ext
    with _ext_lock:
        if _ext is not None:
            return _ext
        if not torch.cuda.is_available():
            raise RuntimeError("operators.gdn.cuda requires a CUDA device")

        from torch.utils.cpp_extension import load

        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}"
        _ext = load(
            name=_EXTENSION_NAME,
            sources=[str(_NATIVE_DIR / "gated_rmsnorm_quant.cu")],
            extra_cflags=["-O3", "-std=c++17"],
            extra_cuda_cflags=[
                "-O3",
                "-std=c++17",
                f"-gencode=arch=compute_{arch},code=sm_{arch}",
                "--expt-relaxed-constexpr",
                "--expt-extended-lambda",
                # 不开 --use_fast_math：SiLU 的 expf 结果进入量化边界，必须与 oracle 保持同一精度口径。
            ],
            verbose=verbose,
        )
        return _ext


def gated_rmsnorm_quantized_fp8(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """融合 Qwen3.5 GDN 的 Gated RMSNorm 与 per-token FP8 E4M3 量化。

    Args:
        x: ``[M, H, K]`` FP16/BF16 CUDA recurrent readout，最后一维连续。
        gate: 与 ``x`` 同 shape/dtype/device 的 GDN gate ``z``，最后一维连续。
        weight: ``[K]``，与 ``x`` 同 dtype/device 且连续。
        eps: RMSNorm 方差 epsilon。

    Returns:
        ``(q, scale)``：``q`` 是 ``[M, H, K]`` 的 ``float8_e4m3fn`` activation，
        ``scale`` 是 ``[M]`` 的 FP32 per-token scale。NaN 不进入 absmax 但保留 payload；
        Inf gated 输出饱和到 +/-448，scale 可为 Inf；全零/全 NaN token 的 scale 为 1。
        极小 BF16 输出保留 FP32 subnormal scale，reciprocal 溢出时直接除以 scale。

    Raises:
        RuntimeError: CUDA 不可用，或输入不满足 native kernel 的 dtype/layout 契约时。
    """
    return tuple(load_extension().gated_rmsnorm_quantized_fp8(x, gate, weight, float(eps)))
