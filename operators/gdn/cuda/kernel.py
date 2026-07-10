"""Qwen3.5 GDN CUDA backend 的加载与包装。

包含两个算子，共用同一个 extension：

- `gated_rmsnorm_quantized_fp8`：入口只接受 ``x/gate: [M, H, K]`` FP16/BF16 CUDA layout；
  每个 head 独立 RMSNorm，同一 token 的全部 heads 共用一个 FP8 scale，结果可直接展平为
  ``[M, H*K]`` 交给 out_proj。
- `causal_conv_update_qkv`：decode frontend，按 slot 原地更新 conv state 并直接产出连续
  grouped Q/K/V，工作点冻结为 BF16、conv kernel 宽度 4。

不支持的布局、dtype 或宽度显式报错，不转交 PyTorch 或 Triton。
"""

from __future__ import annotations

import threading
from pathlib import Path

import torch

__all__ = ["causal_conv_update_qkv", "gated_rmsnorm_quantized_fp8", "load_extension"]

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
            sources=[
                str(_NATIVE_DIR / "gated_rmsnorm_quant.cu"),
                str(_NATIVE_DIR / "causal_conv_update_qkv.cu"),
            ],
            extra_cflags=["-O3", "-std=c++17"],
            extra_cuda_cflags=[
                "-O3",
                "-std=c++17",
                f"-gencode=arch=compute_{arch},code=sm_{arch}",
                "--expt-relaxed-constexpr",
                "--expt-extended-lambda",
                # 不开 --use_fast_math：SiLU 的 expf 结果进入量化边界，必须与 oracle 保持同一精度口径。
                # -UNDEBUG：causal_conv_update_qkv 的 slot 越界防护是 device assert，
                # 一旦 NDEBUG 生效就会被整条删掉，非法索引会静默写坏别的请求的 state。
                "-UNDEBUG",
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


def causal_conv_update_qkv(
    projected_qkv: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    state_slots: torch.Tensor,
    *,
    num_key_heads: int = 16,
    head_dim: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """按 slot 原地更新 GDN conv state，并直接产出连续 grouped Q/K/V。

    Args:
        projected_qkv: ``[B, C]`` BF16 CUDA contiguous，本轮 raw projection。
        conv_state: ``[capacity, C, 4]`` BF16 CUDA contiguous，当前层的 conv state pool
            slice。**原地**改写 `state_slots` 指向的行，其余行逐位不变；不触碰
            recurrent state。
        weight: ``[C, 4]`` BF16 CUDA contiguous，即 ``conv1d.weight.squeeze(1)``。
        state_slots: ``[B]`` int64 CUDA contiguous，必须互异且落在 ``[0, capacity)``。
            互异性由请求所有权与批次构建保证（`ModelRunner._hybrid_state_slots`），这里
            不做需要 host 同步的 GPU 侧去重；越界由 device assert 拦截。
        num_key_heads: Q/K 的 head 数，默认 Qwen3.5-4B 的 16。
        head_dim: 每个 head 的维度，Q/K/V 相同，默认 128。

    Returns:
        ``(query, key, value)``：Q/K 为 ``[1, B, num_key_heads, head_dim]``，V 为
        ``[1, B, num_value_heads, head_dim]``，均 BF16 且各自连续，不与输入 alias。
        ``B=0`` 时不 launch、不写 state，返回空张量。

    Raises:
        RuntimeError: CUDA 不可用，或输入不满足 dtype/宽度/layout/device 契约时。

    Note:
        计划 §3.1 的入口草案没有 head 几何参数；这里补上两个 keyword-only 参数并以冻结的
        Qwen3.5-4B 值为默认，既保持调用点与草案一致，又让 head 几何是显式契约而不是
        kernel 里的隐藏常量（小几何的 kernel 用例需要它）。
    """
    return tuple(
        load_extension().causal_conv_update_qkv(
            projected_qkv, conv_state, weight, state_slots, int(num_key_heads), int(head_dim)
        )
    )
