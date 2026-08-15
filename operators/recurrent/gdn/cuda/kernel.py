"""Qwen3.5 GDN CUDA 入口，共用一个惰性加载的 extension。

    projected Q/K/V -> conv + SiLU -> decode core -> Gated RMSNorm -> INT8/FP8
                          |               |                              |
                      conv pool      recurrent pool                   out_proj

conv 支持拆分 Q/K/V 或原地 packed 输出；core 可直接返回 BF16，也可融合归一化与激活量化。
单 token core 可在 sm_90+ 融合 conv；packed conv / core 可选 PDL，依赖见 programmatic_launch.cuh。
``*_multi`` 用于投机验证，逐 token 将状态写入 ``out_slots[b, t]``。
检查点编解码支持 INT8/FP8，每 (层, 头, v) 沿 K 共用一个 FP32 scale。
不支持的 dtype、布局或宽度直接报错，不切换后端。
"""

from __future__ import annotations

from pathlib import Path

import torch

from operators.common.jit import LazyCudaExtension
from operators.recurrent.gdn.checkpoint_contracts import GDN_CKPT_FP8_QMAX, GDN_CKPT_QMAX, GDN_CKPT_SCALE_MIN

__all__ = [
    "causal_conv1d_prefill_varlen",
    "causal_conv_update_packed",
    "causal_conv_update_packed_multi",
    "causal_conv_update_qkv",
    "checkpoint_dequantize_state",
    "checkpoint_gather_flashinfer",
    "checkpoint_quantize_state",
    "checkpoint_scatter_flashinfer",
    "gated_rmsnorm_quantized",
    "gated_rmsnorm_quantized_fp8",
    "gdn_decode_core_gated_norm_fp8_fp8_quant_fused_conv_kernel_attributes",
    "gdn_decode_core_gated_norm_fp8_fp8_quant_kernel_attributes",
    "gdn_decode_core_gated_norm_fp8_kernel_attributes",
    "gdn_decode_core_gated_norm_int8_fp8_quant_fused_conv_kernel_attributes",
    "gdn_decode_core_gated_norm_int8_fp8_quant_kernel_attributes",
    "gdn_decode_core_gated_norm_int8_kernel_attributes",
    "gdn_decode_core_gated_norm_kernel_attributes",
    "gdn_decode_core_gated_norm_multi_fp8_kernel_attributes",
    "gdn_decode_core_gated_norm_multi_int8_kernel_attributes",
    "gdn_decode_core_gated_norm_multi_kernel_attributes",
    "gdn_decode_core_gated_norm_multi_packed",
    "gdn_decode_core_gated_norm_packed",
    "gdn_decode_core_gated_norm_quant_multi_packed",
    "gdn_decode_core_gated_norm_quant_packed",
    "gdn_decode_core_kernel_attributes",
    "gdn_decode_core_packed",
    "load_extension",
]

_NATIVE_DIR = Path(__file__).resolve().parent
_EXTENSION_NAME = "nano_operators_recurrent_gdn_cuda"


_EXTENSION = LazyCudaExtension(
    name=_EXTENSION_NAME,
    owner="operators.recurrent.gdn.cuda",
    sources=[
        _NATIVE_DIR / "gated_rmsnorm_quant.cu",
        _NATIVE_DIR / "causal_conv_update_qkv.cu",
        _NATIVE_DIR / "causal_conv_prefill.cu",
        _NATIVE_DIR / "gdn_decode_core.cu",
        _NATIVE_DIR / "checkpoint_quant.cu",
    ],
    extra_cuda_cflags=[
        "--expt-relaxed-constexpr",
        "--expt-extended-lambda",
        # 不开 --use_fast_math：SiLU 的 expf 结果进入量化边界，必须与 oracle 保持同一精度口径。
        # -UNDEBUG：causal_conv_update_* 与 gdn_decode_core 的 slot 越界防护是 device assert，
        # 一旦 NDEBUG 生效就会被整条删掉，非法索引会静默写坏别的请求的 state。
        "-UNDEBUG",
    ],
)


def load_extension(verbose: bool = False):
    """编译（或复用缓存）并返回 GDN CUDA extension 模块。"""
    return _EXTENSION.load(verbose)


def _state_qmax(payload: torch.Tensor) -> float:
    """按 state 负载 dtype 取量化上界；FP32 state 不读该值，dtype 校验留给 native 入口。"""
    return GDN_CKPT_FP8_QMAX if payload.dtype == torch.float8_e4m3fn else GDN_CKPT_QMAX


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


def causal_conv1d_prefill_varlen(
    x: torch.Tensor,
    weight: torch.Tensor,
    cu_seqlens: torch.Tensor,
    conv_state: torch.Tensor | None,
    state_slots: torch.Tensor | None,
) -> torch.Tensor:
    """按 packed 边界执行 W=4 卷积 + SiLU，并原地写回指定状态槽。

    Args:
        x: ``(T,C)`` BF16 CUDA，最后维连续，允许投影视图的行步长。
        weight: ``(C,4)`` BF16 contiguous，与状态池首地址均须 8 字节对齐。
        cu_seqlens: ``(N+1,)`` int32/int64 contiguous CUDA，单调且覆盖 ``[0,T]``。
        conv_state: ``(S,C,4)`` BF16 contiguous 状态池，或 None（零历史）。
        state_slots: ``(N,)`` int64 contiguous CUDA，互异且在池范围内；无状态池时必须为 None。

    Returns:
        ``(T,C)`` BF16 连续输出，先把 FP32 卷积舍回 BF16 再计算 SiLU。
        非空序列的最后 4 列原始历史直接写回 pool；空序列与未选槽保持逐位不变。
        x 不被修改；在当前 stream 上异步执行并支持 CUDA graph。C 为 8 的倍数且行步长、
        起始地址满足 16 字节对齐时，每线程用 8 字节处理 4 个 channel；其余布局走标量滑窗。
        先生成全部输出，
        再由第二个 kernel 写回 pool；这个同 stream 顺序保证首部仍在读取旧 history 时不会被
        尾部写回覆盖。不能直接合并两个 kernel 或放到不同 stream，除非另加跨 CTA/stream 排序。

    Raises:
        RuntimeError: dtype、shape、device 或布局不满足 native 契约。
    """
    return load_extension().causal_conv1d_prefill_varlen(x, weight, cu_seqlens, conv_state, state_slots)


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
    *,
    programmatic: bool = False,
) -> torch.Tensor:
    """`causal_conv_update_qkv` 的原地变体：SiLU 结果写回 ``projected_qkv`` 自身并返回它。

    ``projected_qkv`` 的布局契约与 `causal_conv_update_qkv` 相同（最后维连续、行步长可大于 C）；
    传 strided 视图时原地写回的就是 ``qkvz`` 的前 C 列。

    数值、conv state 更新与 slot 契约与 `causal_conv_update_qkv` 逐位一致（共用同一 device
    helper）；区别只是输出保持 packed ``[B, C]`` 布局，供 `gdn_decode_core_packed` 按 stride 直接寻址，
    不再物化三块 Q/K/V。``B=0`` 时不 launch、不写 state。

    ``programmatic=True`` 以 Programmatic Dependent Launch 发射（sm_90+，其它架构忽略）：kernel 在
    griddepcontrol.wait 之前只读 conv 权重，等前驱完成后才放行后继的 decode core，因此对前驱没有额外要求；
    数值与普通 launch 逐位相同。
    """
    return load_extension().causal_conv_update_packed(
        projected_qkv, conv_state, weight, state_slots, bool(programmatic)
    )


def gdn_decode_core_packed(
    mixed_qkv: torch.Tensor,
    ba: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    recurrent_state: torch.Tensor,
    state_slots: torch.Tensor,
    *,
    state_scale: torch.Tensor | None = None,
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
        recurrent_state: ``[capacity, HV, K, V]``，**原地**改写 ``state_slots`` 指向的行。FP32 原样读写；
            int8 / float8_e4m3fn 为 GDN 同格式检查点的负载，每步反量化 → 更新 → 按列 absmax 重新量化写回。
        state_slots: ``[B]`` int64，互异且落在 ``[0, capacity)``；越界由 device assert 拦截。
        state_scale: 8-bit state 必传的 ``[capacity, HV, V]`` FP32 列缩放因子（与负载同步原地改写）；
            FP32 state 必须为 ``None``。
        scale: ``None`` 表示 ``head_dim ** -0.5``。

    ``B=0`` 在解析 packed 指针偏移之前返回空结果、不写 state。

    Raises:
        RuntimeError: dtype / layout / 几何不满足冻结契约（K = V = 128）。
        ValueError: 显式传入非正 ``scale``（C++ 侧用非正值表示"取默认"，这里拦住避免静默改写）。
    """
    return load_extension().gdn_decode_core_packed(
        mixed_qkv, ba, A_log, dt_bias, recurrent_state, state_scale, _state_qmax(recurrent_state), GDN_CKPT_SCALE_MIN,
        state_slots,
        int(num_key_heads), int(head_dim), _check_scale(scale), float(eps),
    )


def gdn_decode_core_kernel_attributes() -> dict[str, int]:
    """Raw epilogue decode core kernel（独立基线，生产走 GatedNorm）的资源属性：``threads_per_block`` / ``num_regs`` /
    ``local_size_bytes`` / ``shared_size_bytes`` / ``max_threads_per_block``（两个 dt_bias dtype
    实例取更差一侧）。

    只覆盖 Raw epilogue；GatedNorm 有独立入口，互不复用属性结果。
    ``local_size_bytes == 0`` 是该 kernel 的零 spill 性能不变式：生产 launch 首次调用时用同一组属性
    做门禁，这里把它暴露给 benchmark / 测试记录寄存器预算。
    """
    torch.cuda.init()
    return dict(load_extension().gdn_decode_core_kernel_attributes())


def gdn_decode_core_gated_norm_kernel_attributes() -> dict[str, int]:
    """GatedNorm epilogue 变体的资源属性，字段与口径同 `gdn_decode_core_kernel_attributes`。

    生产 launch 首次调用时用这组属性做独立的零 spill 门禁；其寄存器增长不会让 Raw 路径失效。
    """
    torch.cuda.init()
    return dict(load_extension().gdn_decode_core_gated_norm_kernel_attributes())


def gdn_decode_core_gated_norm_int8_kernel_attributes() -> dict[str, int]:
    """INT8 state 的 GatedNorm 变体（INT8 活动态路径）资源属性，字段与口径同上。"""
    torch.cuda.init()
    return dict(load_extension().gdn_decode_core_gated_norm_int8_kernel_attributes())


def gdn_decode_core_gated_norm_fp8_kernel_attributes() -> dict[str, int]:
    """FP8 state 的 GatedNorm 变体（FP8 活动态路径）资源属性，字段与口径同上。"""
    torch.cuda.init()
    return dict(load_extension().gdn_decode_core_gated_norm_fp8_kernel_attributes())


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
    state_scale: torch.Tensor | None = None,
    num_key_heads: int = 16,
    head_dim: int = 128,
    scale: float | None = None,
    recurrence_eps: float = 1e-6,
    norm_eps: float = 1e-6,
    conv_state: torch.Tensor | None = None,
    conv_weight: torch.Tensor | None = None,
    programmatic: bool = False,
) -> torch.Tensor:
    """融合 recurrent core 与 Gated RMSNorm epilogue，返回 ``[B, HV, V]`` BF16 gated 输出。

    Args:
        mixed_qkv / ba / A_log / dt_bias / recurrent_state / state_slots / state_scale: 同 `gdn_decode_core_packed`。
        output_gate: ``[B, HV, V]`` BF16，``qkvz`` split 后 ``z`` 的 view；``stride(2)==1``、
            ``stride(1)==V``，``stride(0)`` 允许大于 ``HV*V``，不要求 contiguous。
        norm_weight: ``[V]`` BF16 contiguous，即 ``Qwen3_5RMSNormGated.weight``。
        recurrence_eps: Q/K L2 norm 的 epsilon。
        norm_eps: Gated RMSNorm 的 epsilon（与 ``recurrence_eps`` 是两个独立数学含义）。
        conv_state / conv_weight: 可选、须同时给出。给出时 ``mixed_qkv`` 是 conv 之前的 raw projection
            （``qkvz`` 的前 C 列视图），conv + SiLU 在 core 内完成并原地更新 ``conv_state``
            （``[capacity, C, 4]`` BF16，与 ``recurrent_state`` 同一 slot 空间），数值与先调用
            `causal_conv_update_packed` 逐位相同；需要 sm_90+（thread block cluster），其它设备报错。
        programmatic: 以 Programmatic Dependent Launch 发射（sm_90+，其它架构忽略）。调用方保证流内前驱
            不写 ``state_slots``，且前驱若同为 PDL kernel（``causal_conv_update_packed``），它在等待自己的
            前驱之后才放行本 kernel；数值与普通 launch 逐位相同。

    数值边界与「`gdn_decode_core_packed` → standalone `gated_rmsnorm_quant_*` 的 norm/gate 段」一致：
    head 输出先舍到 BF16 再升回 FP32，normalize / ×weight / ×SiLU(z) 逐级舍回 BF16。

    此入口只返回 BF16；W8A8 调用方需另做 per-token 量化，或改用融合量化入口 *_quant_packed。
    """
    return load_extension().gdn_decode_core_gated_norm_packed(
        mixed_qkv, ba, output_gate, A_log, dt_bias, recurrent_state, state_scale, _state_qmax(recurrent_state),
        GDN_CKPT_SCALE_MIN, state_slots, norm_weight, int(num_key_heads), int(head_dim), _check_scale(scale), float(recurrence_eps),
        float(norm_eps), conv_state, conv_weight, bool(programmatic),
    )


def causal_conv_update_packed_multi(
    projected_qkv: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    state_slots: torch.Tensor,
    out_slots: torch.Tensor,
    verify_cu: torch.Tensor,
    *,
    programmatic: bool = False,
) -> torch.Tensor:
    """投机验证的逐位置 conv 更新，原地覆盖 ``projected_qkv`` 并返回它。

    Args:
        projected_qkv: ``[N, C]`` BF16，序列 b 占行 ``[verify_cu[b], verify_cu[b+1])``。
        conv_state / weight: 同 `causal_conv_update_packed`。
        state_slots: ``[B]`` int64，初始 history 所在槽，只读。
        out_slots: ``[B, T_max]`` int64 contiguous，第 t 个 token 之后的 history 写到 ``out_slots[b, t]``。
        verify_cu: ``[B+1]`` int64 device，各序列行区间的前缀和，``1 <= T_b <= T_max``。
        programmatic: 同 `causal_conv_update_packed`；前驱同样不得写 ``out_slots`` / ``verify_cu``。
    """
    return load_extension().causal_conv_update_packed_multi(
        projected_qkv, conv_state, weight, state_slots, out_slots, verify_cu, bool(programmatic)
    )


def gdn_decode_core_gated_norm_multi_packed(
    mixed_qkv: torch.Tensor,
    ba: torch.Tensor,
    output_gate: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    recurrent_state: torch.Tensor,
    state_slots: torch.Tensor,
    out_slots: torch.Tensor,
    verify_cu: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    state_scale: torch.Tensor | None = None,
    num_key_heads: int = 16,
    head_dim: int = 128,
    scale: float | None = None,
    recurrence_eps: float = 1e-6,
    norm_eps: float = 1e-6,
    programmatic: bool = False,
) -> torch.Tensor:
    """投机验证的逐位置 decode core，返回 ``[B*T, HV, V]`` BF16 gated 输出。

    布局与 `gdn_decode_core_gated_norm_packed` 相同，序列 b 占行 ``[verify_cu[b], verify_cu[b+1])``；
    ``state_slots [B]`` 是初始状态槽（只读），第 t 个 token 之后的 recurrent state 写进 ``out_slots[b, t]``。

    ``recurrent_state`` 为 int8 / float8_e4m3fn 负载时必须带 ``state_scale [capacity, HV, V]``（同 `gdn_decode_core_packed`）：
    每个位置各自按列 absmax 量化，负载与缩放因子都写进 ``out_slots[b, t]``；后一个 token 从量化后再反量化的
    值起步，所以与逐 token 单次调用逐位一致。FP32 state 不传 ``state_scale``。

    ``programmatic`` 同 `gdn_decode_core_gated_norm_packed`；前驱同样不得写 ``out_slots`` / ``verify_cu``。
    """
    return load_extension().gdn_decode_core_gated_norm_multi_packed(
        mixed_qkv, ba, output_gate, A_log, dt_bias, recurrent_state, state_scale, _state_qmax(recurrent_state),
        GDN_CKPT_SCALE_MIN, state_slots, out_slots, verify_cu, norm_weight, int(num_key_heads), int(head_dim), _check_scale(scale),
        float(recurrence_eps), float(norm_eps), bool(programmatic),
    )


def gdn_decode_core_gated_norm_multi_kernel_attributes() -> dict[str, int]:
    """逐位置 GatedNorm 变体（FP32 state）的资源属性，口径同 `gdn_decode_core_gated_norm_kernel_attributes`。"""
    return dict(load_extension().gdn_decode_core_gated_norm_multi_kernel_attributes())


def gdn_decode_core_gated_norm_multi_int8_kernel_attributes() -> dict[str, int]:
    """逐位置 GatedNorm 变体（INT8 state）的资源属性，口径同上。"""
    return dict(load_extension().gdn_decode_core_gated_norm_multi_int8_kernel_attributes())


def gdn_decode_core_gated_norm_multi_fp8_kernel_attributes() -> dict[str, int]:
    """逐位置 GatedNorm 变体（FP8 state）的资源属性，口径同上。"""
    return dict(load_extension().gdn_decode_core_gated_norm_multi_fp8_kernel_attributes())


def checkpoint_gather_flashinfer(pool, scales, rows, dst) -> None:
    """按 CUDA int64 rows 从池 (capacity,H,K,V) 反量化并转置到连续 FP32 dst (N,H,V,K)。

    FP32 池要求 scales=None；8-bit 池要求 FP32 scales (capacity,H,V)。池行内连续，
    当前 stream 原地写 dst，无同步或分配，可捕获 graph；越界行由 device assert 拒绝。
    """
    load_extension().checkpoint_gather_flashinfer(pool, scales, rows, dst)


def checkpoint_scatter_flashinfer(src, pool, scales, rows) -> None:
    """将连续 FP32 src (N,H,V,K) 转置/量化后直接写到池的唯一 rows 行。

    池布局和 stream 契约同 gather，未选择行不变。8-bit 量化要求 K=128，舍入复用
    状态 codec 和 KV policy，与转置后 checkpoint_quantize_state 逐位相同。
    """
    load_extension().checkpoint_scatter_flashinfer(src, pool, scales, rows, _state_qmax(pool), GDN_CKPT_SCALE_MIN)


def checkpoint_quantize_state(src: torch.Tensor, q: torch.Tensor, scale: torch.Tensor) -> None:
    """把 FP32 递归状态量化写入 ``q``（int8 或 float8_e4m3fn）与 ``scale``（每（层，头，v）一个 FP32）。

    Args:
        src: ``(层, 头, K, V)`` FP32 CUDA；层内连续，层维可带步长（检查点池 ``[:, slot]`` 视图）。
        q: 与 ``src`` 同形状的 int8 / float8_e4m3fn 目标，布局约束同 ``src``；dtype 决定负载格式与 qmax。
        scale: ``(层, 头, V)`` FP32 目标，层内连续。

    Raises:
        RuntimeError: CUDA 不可用，或 dtype、形状、设备、层内布局不符。
    """
    load_extension().checkpoint_quantize_state(src, q, scale, _state_qmax(q), GDN_CKPT_SCALE_MIN)


def checkpoint_dequantize_state(q: torch.Tensor, scale: torch.Tensor, dst: torch.Tensor) -> None:
    """``checkpoint_quantize_state`` 的逆：``dst = float(q) * scale``，写入 FP32 ``dst``（形状同 ``q``）。

    Raises:
        RuntimeError: CUDA 不可用，或 dtype、形状、设备、层内布局不符。
    """
    load_extension().checkpoint_dequantize_state(q, scale, dst)


def gdn_decode_core_gated_norm_quant_packed(
    mixed_qkv: torch.Tensor,
    ba: torch.Tensor,
    output_gate: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    recurrent_state: torch.Tensor,
    state_slots: torch.Tensor,
    norm_weight: torch.Tensor,
    token_counters: torch.Tensor,
    *,
    fp8: bool,
    state_scale: torch.Tensor | None = None,
    num_key_heads: int = 16,
    head_dim: int = 128,
    scale: float | None = None,
    recurrence_eps: float = 1e-6,
    norm_eps: float = 1e-6,
    conv_state: torch.Tensor | None = None,
    conv_weight: torch.Tensor | None = None,
    programmatic: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """decode core + Gated RMSNorm + per-token 激活量化，返回 out_proj 的 W8A8 输入 ``(payload, scale)``。

    Args:
        mixed_qkv / ba / output_gate / A_log / dt_bias / recurrent_state / state_slots / norm_weight / state_scale /
            scale / recurrence_eps / norm_eps / conv_state / conv_weight / programmatic: 同
            `gdn_decode_core_gated_norm_packed`。
        token_counters: ``[>= B]`` int32 CUDA、初值全 0 的计数器；每个 token 的最后一个 CTA 用完后复位为 0，
            可跨层、跨步复用，但不能被并发执行的两个 launch 共用。CUDA graph 捕获其地址，必须常驻。
        fp8: True 为 FP8 E4M3 payload，False 为对称 INT8 payload。

    Returns:
        ``(payload [B, HV*V], scale [B] FP32)``，与 `gdn_decode_core_gated_norm_packed` 的输出展平后交给
        ``operators.quant.cuda`` 的 ``fp8_quant_per_token`` / ``quant_per_token`` 逐位相同。
    """
    return tuple(
        load_extension().gdn_decode_core_gated_norm_quant_packed(
            mixed_qkv, ba, output_gate, A_log, dt_bias, recurrent_state, state_scale, _state_qmax(recurrent_state),
            GDN_CKPT_SCALE_MIN, state_slots, norm_weight, token_counters, int(num_key_heads), int(head_dim),
            _check_scale(scale), float(recurrence_eps), float(norm_eps), bool(fp8), conv_state, conv_weight,
            bool(programmatic),
        )
    )


def gdn_decode_core_gated_norm_quant_multi_packed(
    mixed_qkv: torch.Tensor,
    ba: torch.Tensor,
    output_gate: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    recurrent_state: torch.Tensor,
    state_slots: torch.Tensor,
    out_slots: torch.Tensor,
    verify_cu: torch.Tensor,
    norm_weight: torch.Tensor,
    token_counters: torch.Tensor,
    *,
    fp8: bool,
    state_scale: torch.Tensor | None = None,
    num_key_heads: int = 16,
    head_dim: int = 128,
    scale: float | None = None,
    recurrence_eps: float = 1e-6,
    norm_eps: float = 1e-6,
    programmatic: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """投机验证逐位置变体的融合量化入口：参数同 `gdn_decode_core_gated_norm_multi_packed`，另加
    ``token_counters``（``[>= N]``）与 ``fp8``；返回 ``(payload [N, HV*V], scale [N])``。"""
    return tuple(
        load_extension().gdn_decode_core_gated_norm_quant_multi_packed(
            mixed_qkv, ba, output_gate, A_log, dt_bias, recurrent_state, state_scale, _state_qmax(recurrent_state),
            GDN_CKPT_SCALE_MIN, state_slots, out_slots, verify_cu, norm_weight, token_counters,
            int(num_key_heads), int(head_dim), _check_scale(scale), float(recurrence_eps), float(norm_eps),
            bool(fp8), bool(programmatic),
        )
    )


def gdn_decode_core_gated_norm_int8_fp8_quant_kernel_attributes() -> dict[str, int]:
    """融合量化变体（INT8 state、FP8 payload）的资源属性，字段与口径同其它 attributes 入口。"""
    torch.cuda.init()
    return dict(load_extension().gdn_decode_core_gated_norm_int8_fp8_quant_kernel_attributes())


def gdn_decode_core_gated_norm_int8_fp8_quant_fused_conv_kernel_attributes() -> dict[str, int]:
    """融合 conv + INT8 state + FP8 payload 的资源属性，字段与口径同其它 attributes 入口。"""
    torch.cuda.init()
    return dict(load_extension().gdn_decode_core_gated_norm_int8_fp8_quant_fused_conv_kernel_attributes())


def gdn_decode_core_gated_norm_fp8_fp8_quant_kernel_attributes() -> dict[str, int]:
    """融合量化变体（FP8 state、FP8 payload）的资源属性，字段与口径同其它 attributes 入口。"""
    torch.cuda.init()
    return dict(load_extension().gdn_decode_core_gated_norm_fp8_fp8_quant_kernel_attributes())


def gdn_decode_core_gated_norm_fp8_fp8_quant_fused_conv_kernel_attributes() -> dict[str, int]:
    """sm_120 生产组合（融合 conv + FP8 state + FP8 payload）的资源属性，字段与口径同其它 attributes 入口。"""
    torch.cuda.init()
    return dict(load_extension().gdn_decode_core_gated_norm_fp8_fp8_quant_fused_conv_kernel_attributes())
