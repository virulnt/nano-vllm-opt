"""FP8 GEMM 微基准的 vLLM CUTLASS 对照。"""

from __future__ import annotations

from collections.abc import Callable
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

# 基线 wheel 须与项目锁定的 torch 匹配；两臂在同一环境运行。
VLLM_VERSION = "0.32.0"
SUPPORTED_VLLM_TORCH = {"0.32.0": "2.13.0"}
# CUPTI 中 SM120 CUTLASS wrapper 名称的公共前缀（0.32 为 enable_sm120_family）。
VLLM_SM120_KERNEL_MARKER = "enable_sm120"


def load_vllm_rowwise(expected: str = VLLM_VERSION) -> Callable[..., torch.Tensor]:
    """返回 vLLM 的 cutlass_scaled_mm，供已对齐的 CUDA FP8 输入调用。

    A 为 [M, K] 行主序，B 为 [K, N] 列主序。K 和 N 均需 16 对齐，
    避免上游 Python wrapper 改用 Triton。scale 为连续 FP32，
    A 每行一个、B 每列一个。调用者指定 BF16 输出。
    """
    if expected not in SUPPORTED_VLLM_TORCH:
        raise RuntimeError(f"Unsupported vLLM baseline {expected}; known: {sorted(SUPPORTED_VLLM_TORCH)}.")
    try:
        installed_version = version("vllm")
    except PackageNotFoundError as exc:
        raise RuntimeError(f"Install vLLM {expected} with CUDA support.") from exc
    if installed_version.split("+", 1)[0] != expected:
        raise RuntimeError(f"Expected vLLM {expected}, found {installed_version}.")

    import torch

    torch_version = SUPPORTED_VLLM_TORCH[expected]
    cuda_version = tuple(map(int, (torch.version.cuda or "0.0").split(".")))
    if torch.__version__.split("+", 1)[0] != torch_version or cuda_version < (12, 8):
        raise RuntimeError(
            f"vLLM {expected} rowwise requires PyTorch {torch_version} with CUDA >= 12.8, "
            f"found torch {torch.__version__} with CUDA {torch.version.cuda}."
        )

    from vllm import _custom_ops

    if not hasattr(torch.ops._C, "cutlass_scaled_mm"):
        raise RuntimeError("vLLM did not register the CUDA cutlass_scaled_mm operator.")
    return _custom_ops.cutlass_scaled_mm
