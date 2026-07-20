"""Qwen3.5 GDN CUDA backend 的加载与包装。

包含八个入口，共用同一个 extension：

- `gated_rmsnorm_quantized_fp8` / `gated_rmsnorm_quantized`：入口只接受
  ``x/gate: [M, H, K]`` FP16/BF16 CUDA layout；每个 head 独立 RMSNorm，同一 token 的
  全部 heads 共用一个 scale（FP8 E4M3 或对称 INT8），结果可直接展平为 ``[M, H*K]``
  交给 out_proj。
- `causal_conv_update_qkv`：decode frontend，按 slot 原地更新 conv state 并直接产出连续
  grouped Q/K/V，工作点冻结为 BF16、conv kernel 宽度 4。
- `causal_conv_update_packed`：同一 frontend 的原地 packed 变体，输出留在 ``projected_qkv``。
- `gdn_decode_core_packed`：单 token decode 的 recurrent core（Raw epilogue），按 slot 直接
  原地读写 recurrent pool，gate 以 ``[b | a]`` packed 布局传入（`in_proj_ba` 的输出）。
- `gdn_decode_core_gated_norm_packed`：V2 primitive，recurrent core + Gated RMSNorm epilogue，
  返回 BF16 gated 输出。
- `gdn_decode_core_quantized_packed` / `gdn_decode_core_quantized_fp8_packed`：V3 primitive，
  在 V2 基础上继续产出 token 级 INT8/FP8 payload + scale。

V2/V3 primitive 尚未完成 oracle / tolerance 验证，也未接生产 dispatch；生产 decode 路径仍使用
`gdn_decode_core_packed` + standalone producer。

不支持的布局、dtype 或宽度显式报错，不转交 PyTorch 或 Triton。
"""

from __future__ import annotations

import threading
from pathlib import Path

import torch

__all__ = [
    "causal_conv_update_packed",
    "causal_conv_update_qkv",
    "gated_rmsnorm_quantized",
    "gated_rmsnorm_quantized_fp8",
    "gdn_decode_core_gated_norm_kernel_attributes",
    "gdn_decode_core_gated_norm_packed",
    "gdn_decode_core_kernel_attributes",
    "gdn_decode_core_packed",
    "gdn_decode_core_quant_prep_kernel_attributes",
    "gdn_decode_core_quantized_fp8_packed",
    "gdn_decode_core_quantized_packed",
    "load_extension",
]

_NATIVE_DIR = Path(__file__).resolve().parent
_EXTENSION_NAME = "nano_operators_recurrent_gdn_cuda"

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
            raise RuntimeError("operators.recurrent.gdn.cuda requires a CUDA device")

        from torch.utils.cpp_extension import load

        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}"
        _ext = load(
            name=_EXTENSION_NAME,
            sources=[
                str(_NATIVE_DIR / "gated_rmsnorm_quant.cu"),
                str(_NATIVE_DIR / "causal_conv_update_qkv.cu"),
                str(_NATIVE_DIR / "gdn_decode_core.cu"),
            ],
            extra_cflags=["-O3", "-std=c++17"],
            extra_cuda_cflags=[
                "-O3",
                "-std=c++17",
                f"-gencode=arch=compute_{arch},code=sm_{arch}",
                "--expt-relaxed-constexpr",
                "--expt-extended-lambda",
                # 不开 --use_fast_math：SiLU 的 expf 结果进入量化边界，必须与 oracle 保持同一精度口径。
                # -UNDEBUG：causal_conv_update_* 与 gdn_decode_core 的 slot 越界防护是 device assert，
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


def gated_rmsnorm_quantized(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """融合 Qwen3.5 GDN 的 Gated RMSNorm 与 per-token 对称 INT8 量化。

    Args:
        x: ``[M, H, K]`` FP16/BF16 CUDA recurrent readout，最后一维连续。
        gate: 与 ``x`` 同 shape/dtype/device 的 GDN gate ``z``，最后一维连续。
        weight: ``[K]``，与 ``x`` 同 dtype/device 且连续。
        eps: RMSNorm 方差 epsilon。

    Returns:
        ``(q, scale)``：``q`` 是 ``[M, H, K]`` 的 ``int8`` activation，``scale`` 是
        ``[M]`` 的 FP32 per-token scale。量化尾段口径与 rmsnorm/silu_mul 的 INT8
        producer 一致（对称、全零/全 NaN token 的 scale 为 1）。

    Raises:
        RuntimeError: CUDA 不可用，或输入不满足 native kernel 的 dtype/layout 契约时。
    """
    return tuple(load_extension().gated_rmsnorm_quantized(x, gate, weight, float(eps)))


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
        projected_qkv: ``[B, C]`` BF16 CUDA，本轮 raw projection；最后维连续，行步长可大于 C
            （`in_proj_qkvz` 输出 ``[B, C + value_dim]`` 的前 C 列视图），wrapper 取 ``stride(0)`` 寻址。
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


def causal_conv_update_packed(
    projected_qkv: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    state_slots: torch.Tensor,
) -> torch.Tensor:
    """`causal_conv_update_qkv` 的原地变体：SiLU 结果写回 ``projected_qkv`` 自身并返回它。

    ``projected_qkv`` 的布局契约与 `causal_conv_update_qkv` 相同（最后维连续、行步长可大于 C）；
    传 strided 视图时原地写回的就是 ``qkvz`` 的前 C 列。

    数值、conv state 更新与 slot 契约与 `causal_conv_update_qkv` 逐位一致（共用同一 device
    helper）；区别只是输出保持 packed ``[B, C]`` 布局，供 `gdn_decode_core_packed` 按 stride 直接寻址，
    不再物化三块 Q/K/V。``B=0`` 时不 launch、不写 state。
    """
    return load_extension().causal_conv_update_packed(projected_qkv, conv_state, weight, state_slots)


def gdn_decode_core_packed(
    mixed_qkv: torch.Tensor,
    ba: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    recurrent_state: torch.Tensor,
    state_slots: torch.Tensor,
    *,
    num_key_heads: int = 16,
    head_dim: int = 128,
    scale: float | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """按 ``state_slots`` 原地更新 GDN recurrent pool 并返回 ``[B, HV, V]`` BF16 输出。

    Args:
        mixed_qkv: ``[B, C]`` BF16，`causal_conv_update_packed` 的原地输出；最后维连续，行步长
            可大于 C（与 conv 入口同一契约）。
        ba: ``[B, 2*HV]`` BF16 contiguous，前 HV 列是 b、后 HV 列是 a（`in_proj_ba` 的输出）。
        A_log: ``[HV]`` FP32。
        dt_bias: ``[HV]``，BF16 或 FP32（按参数实际 dtype）。
        recurrent_state: ``[capacity, HV, K, V]`` FP32，**原地**改写 ``state_slots`` 指向的行。
        state_slots: ``[B]`` int64，互异且落在 ``[0, capacity)``；越界由 device assert 拦截。
        scale: ``None`` 表示 ``head_dim ** -0.5``。

    ``B=0`` 在解析 packed 指针偏移之前返回空结果、不写 state。

    Raises:
        RuntimeError: dtype / layout / 几何不满足 v1 冻结契约（K = V = 128）。
        ValueError: 显式传入非正 ``scale``（C++ 侧用非正值表示"取默认"，这里拦住避免静默改写）。
    """
    return load_extension().gdn_decode_core_packed(
        mixed_qkv, ba, A_log, dt_bias, recurrent_state, state_slots,
        int(num_key_heads), int(head_dim), _check_scale(scale), float(eps),
    )


def gdn_decode_core_kernel_attributes() -> dict[str, int]:
    """Raw decode core kernel（现有生产 core）的资源属性：``threads_per_block`` / ``num_regs`` /
    ``local_size_bytes`` / ``shared_size_bytes`` / ``max_threads_per_block``（两个 dt_bias dtype
    实例取更差一侧）。

    只覆盖 Raw epilogue；GatedNorm / QuantPrep 变体各有独立入口，互不复用属性结果。
    ``local_size_bytes == 0`` 是该 kernel 的零 spill 性能不变式：生产 launch 首次调用时用同一组属性
    做门禁，这里把它暴露给 benchmark / 测试记录寄存器预算。
    """
    torch.cuda.init()
    return dict(load_extension().gdn_decode_core_kernel_attributes())


def gdn_decode_core_gated_norm_kernel_attributes() -> dict[str, int]:
    """GatedNorm（V2）epilogue 变体的资源属性，字段与口径同 `gdn_decode_core_kernel_attributes`。

    V2 launch 首次调用时用这组属性做独立的零 spill 门禁；V2 的寄存器增长不会让 Raw 路径失效。
    """
    torch.cuda.init()
    return dict(load_extension().gdn_decode_core_gated_norm_kernel_attributes())


def gdn_decode_core_quant_prep_kernel_attributes() -> dict[str, int]:
    """GatedNormWithHeadAbsmax（V3 stage 1）变体的资源属性，字段与口径同上。"""
    torch.cuda.init()
    return dict(load_extension().gdn_decode_core_quant_prep_kernel_attributes())


def _check_scale(scale: float | None) -> float:
    if scale is not None and not scale > 0:
        raise ValueError(f"scale 必须为正，得到 {scale!r}；None 表示 head_dim ** -0.5")
    return -1.0 if scale is None else float(scale)


def gdn_decode_core_gated_norm_packed(
    mixed_qkv: torch.Tensor,
    ba: torch.Tensor,
    output_gate: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    recurrent_state: torch.Tensor,
    state_slots: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    num_key_heads: int = 16,
    head_dim: int = 128,
    scale: float | None = None,
    recurrence_eps: float = 1e-6,
    norm_eps: float = 1e-6,
) -> torch.Tensor:
    """V2 primitive：recurrent core + Gated RMSNorm epilogue，返回 ``[B, HV, V]`` BF16 gated 输出。

    Args:
        mixed_qkv / ba / A_log / dt_bias / recurrent_state / state_slots: 同 `gdn_decode_core_packed`。
        output_gate: ``[B, HV, V]`` BF16，``qkvz`` split 后 ``z`` 的 view；``stride(2)==1``、
            ``stride(1)==V``，``stride(0)`` 允许大于 ``HV*V``，不要求 contiguous。
        norm_weight: ``[V]`` BF16 contiguous，即 ``Qwen3_5RMSNormGated.weight``。
        recurrence_eps: Q/K L2 norm 的 epsilon。
        norm_eps: Gated RMSNorm 的 epsilon（与 ``recurrence_eps`` 是两个独立数学含义）。

    数值边界与「`gdn_decode_core_packed` → standalone `gated_rmsnorm_quant_*` 的 norm/gate 段」一致：
    head 输出先舍到 BF16 再升回 FP32，normalize / ×weight / ×SiLU(z) 逐级舍回 BF16。

    该 primitive 尚未完成 oracle / tolerance 验证，未接生产 dispatch；生产路径仍使用
    `gdn_decode_core_packed` + `Qwen3_5GatedDeltaNet._project_output`。
    """
    return load_extension().gdn_decode_core_gated_norm_packed(
        mixed_qkv, ba, output_gate, A_log, dt_bias, recurrent_state, state_slots, norm_weight,
        int(num_key_heads), int(head_dim), _check_scale(scale), float(recurrence_eps), float(norm_eps),
    )


def gdn_decode_core_quantized_packed(
    mixed_qkv: torch.Tensor,
    ba: torch.Tensor,
    output_gate: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    recurrent_state: torch.Tensor,
    state_slots: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    num_key_heads: int = 16,
    head_dim: int = 128,
    scale: float | None = None,
    recurrence_eps: float = 1e-6,
    norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """V3 primitive（INT8）：recurrent core + Gated RMSNorm + per-token 对称 INT8 量化。

    Returns:
        ``(q, scale)``：``q`` 是 ``[B, HV, V]`` 的 ``int8`` activation，``scale`` 是 ``[B]`` 的
        FP32 per-token scale；``q.flatten(1)`` 直接符合 ``LinearBase.forward_quantized()`` 的 ABI。
        量化尾段口径与 standalone `gated_rmsnorm_quantized` 一致（对称、无零点）。

    内部两段 launch（stage 1 recurrent+norm+per-head absmax、stage 2 token 级 finalize）在同一
    stream 上异步执行，无 host 同步，可被 CUDA graph 捕获。该 primitive 尚未完成
    oracle / tolerance 验证，未接生产 dispatch。
    """
    return tuple(
        load_extension().gdn_decode_core_quantized_packed(
            mixed_qkv, ba, output_gate, A_log, dt_bias, recurrent_state, state_slots, norm_weight,
            int(num_key_heads), int(head_dim), _check_scale(scale), float(recurrence_eps), float(norm_eps),
        )
    )


def gdn_decode_core_quantized_fp8_packed(
    mixed_qkv: torch.Tensor,
    ba: torch.Tensor,
    output_gate: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    recurrent_state: torch.Tensor,
    state_slots: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    num_key_heads: int = 16,
    head_dim: int = 128,
    scale: float | None = None,
    recurrence_eps: float = 1e-6,
    norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """V3 primitive（FP8 E4M3）：与 INT8 版共用 stage 1 / finalize 结构，只有量化尾段不同。

    Returns:
        ``(q, scale)``：``q`` 是 ``[B, HV, V]`` 的 ``float8_e4m3fn`` activation，``scale`` 是
        ``[B]`` 的 FP32 per-token scale。量化尾段口径与 standalone `gated_rmsnorm_quantized_fp8`
        一致。

    该 primitive 尚未完成 oracle / tolerance 验证，未接生产 dispatch。
    """
    return tuple(
        load_extension().gdn_decode_core_quantized_fp8_packed(
            mixed_qkv, ba, output_gate, A_log, dt_bias, recurrent_state, state_slots, norm_weight,
            int(num_key_heads), int(head_dim), _check_scale(scale), float(recurrence_eps), float(norm_eps),
        )
    )
