"""Qwen3.5 GDN decode frontend（causal conv state update + SiLU + grouped QKV）的独立 oracle。

刻意不导入 `myvllm.models.qwen3_5`、FLA conv 或任何 native extension：生产路径用
`F.conv1d` 做 depthwise valid convolution，这里显式写出四项点积和 history 移位，才能
把 accumulation 顺序、两次 BF16 舍入和 SiLU 的误差各自定位到来源。

数值口径按 `.superpowers/specs/2026-09-09-gdn-decode-frontend-fusion-plan.md` §3.2：

    u32    = s1*w0 + s2*w1 + s3*w2 + x*w3     （FP32 顺序累加）
    u_bf16 = BF16(u32)
    y_bf16 = BF16(SiLU(float(u_bf16)))
    next   = [s1, s2, s3, x]

`u32 -> BF16 -> FP32` 的中间舍入必须保留：生产路径的 conv1d 输出落到 BF16 之后才进
SiLU，跳过这一步会让 oracle 系统性偏离，且偏离方向随输入符号变化，不是可以用容差
吸收的常数偏差。

这里刻意写成「先乘后加」而不是 FMA。两者对本 kernel 的取值范围等价：BF16 各有 8 位
有效位，乘积至多 16 位，在 FP32 里精确，所以 FMA 少掉的那一次乘积舍入本来就不存在。
唯一的分歧区是**乘积本身溢出 FP32**（|x·w| > 3.4e38）——FMA 不舍中间积因而不会在这
一步变成 Inf。该区间超出 BF16 activation 的实际动态范围，由 T0 的边界用例显式界定，
不纳入冻结门限。
"""

from __future__ import annotations

import torch

__all__ = [
    "GdnFrontendGeometry",
    "QWEN35_4B_GEOMETRY",
    "bf16_grid_steps",
    "causal_conv_update_qkv_ref",
    "conv_accumulator_ref",
    "conv_state_next_ref",
    "split_grouped_qkv",
]


def bf16_grid_steps(got: torch.Tensor, expected: torch.Tensor) -> torch.Tensor:
    """两个 BF16 张量在 BF16 网格上相差的步数；0 表示逐位相等。

    这是本条工作线冻结的 ULP 判据。BF16 的位模式与 IEEE754 一样对正数单调，负数
    需要先翻成对称编码，否则 -0.0 与 +0.0 会被算成相差 32768 步。只对有限值有定义，
    调用方须先单独处理 NaN/Inf。
    """
    if got.dtype != torch.bfloat16 or expected.dtype != torch.bfloat16:
        raise ValueError("bf16_grid_steps 只接受 BF16 张量")

    def monotonic_key(tensor: torch.Tensor) -> torch.Tensor:
        bits = tensor.contiguous().view(torch.int16).to(torch.int32)
        return torch.where(bits < 0, -32768 - bits, bits)

    return (monotonic_key(got) - monotonic_key(expected)).abs()


class GdnFrontendGeometry:
    """一层 GDN frontend 的 head 几何；`conv_dim` 由 key/value 维度导出。"""

    __slots__ = ("num_key_heads", "num_value_heads", "key_head_dim", "value_head_dim")

    def __init__(
        self,
        num_key_heads: int,
        num_value_heads: int,
        key_head_dim: int,
        value_head_dim: int,
    ) -> None:
        if num_key_heads <= 0 or num_value_heads <= 0 or key_head_dim <= 0 or value_head_dim <= 0:
            raise ValueError("GDN geometry 的 head 数与 head dim 必须为正")
        if num_value_heads % num_key_heads:
            raise ValueError(
                f"value heads {num_value_heads} 必须是 key heads {num_key_heads} 的整数倍"
            )
        self.num_key_heads = num_key_heads
        self.num_value_heads = num_value_heads
        self.key_head_dim = key_head_dim
        self.value_head_dim = value_head_dim

    @property
    def key_dim(self) -> int:
        return self.num_key_heads * self.key_head_dim

    @property
    def value_dim(self) -> int:
        return self.num_value_heads * self.value_head_dim

    @property
    def conv_dim(self) -> int:
        return 2 * self.key_dim + self.value_dim

    @property
    def repeats(self) -> int:
        return self.num_value_heads // self.num_key_heads


QWEN35_4B_GEOMETRY = GdnFrontendGeometry(
    num_key_heads=16, num_value_heads=32, key_head_dim=128, value_head_dim=128
)


def _check_inputs(
    projected_qkv: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    state_slots: torch.Tensor,
) -> None:
    if projected_qkv.ndim != 2:
        raise ValueError(f"projected_qkv 必须为 [B, C]，得到 {projected_qkv.ndim} 维")
    if conv_state.ndim != 3:
        raise ValueError(f"conv_state 必须为 [capacity, C, W]，得到 {conv_state.ndim} 维")
    if weight.ndim != 2:
        raise ValueError(f"weight 必须为 [C, W]，得到 {weight.ndim} 维")
    if state_slots.ndim != 1:
        raise ValueError(f"state_slots 必须为 [B]，得到 {state_slots.ndim} 维")
    batch, conv_dim = projected_qkv.shape
    if state_slots.numel() != batch:
        raise ValueError(f"state_slots 长度 {state_slots.numel()} 与 batch {batch} 不一致")
    if conv_state.shape[1] != conv_dim or weight.shape[0] != conv_dim:
        raise ValueError(
            f"conv 通道数不一致：projected_qkv={conv_dim}, "
            f"conv_state={conv_state.shape[1]}, weight={weight.shape[0]}"
        )
    if conv_state.shape[2] != weight.shape[1]:
        raise ValueError(
            f"kernel 宽度不一致：conv_state={conv_state.shape[2]}, weight={weight.shape[1]}"
        )
    if batch and state_slots.numel():
        # 越界 slot 在 oracle 里必须报错而不是被 index_select 的隐式行为掩盖；
        # native kernel 的同一前置条件由 wrapper 与 device 侧防护各自覆盖。
        if int(state_slots.min()) < 0 or int(state_slots.max()) >= conv_state.shape[0]:
            raise ValueError("state_slots 超出 conv_state capacity 范围")
        if torch.unique(state_slots).numel() != state_slots.numel():
            raise ValueError("state_slots 必须互异；重复 slot 的写回顺序未定义")


def conv_accumulator_ref(
    projected_qkv: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    state_slots: torch.Tensor,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """按 §3.2 的顺序算出 SiLU 前、未舍回 BF16 的 conv 累加值 ``[B, C]``。

    Args:
        projected_qkv: ``[B, C]`` 本轮 raw projection。
        conv_state: ``[capacity, C, W]`` 当前层的 conv state pool slice。
        weight: ``[C, W]`` depthwise conv 权重（``conv1d.weight.squeeze(1)``）。
        state_slots: ``[B]`` 互异且在 capacity 内的 slot 下标。
        dtype: 累加 dtype。FP32 是生产口径；FP64 只用于定位 accumulation 误差。

    Returns:
        ``[B, C]`` 的 `dtype` 张量。
    """
    _check_inputs(projected_qkv, conv_state, weight, state_slots)
    width = conv_state.shape[2]
    history = conv_state.index_select(0, state_slots).to(dtype)
    taps = weight.to(dtype)

    accumulator = torch.zeros(projected_qkv.shape, dtype=dtype, device=projected_qkv.device)
    # 显式左到右顺序累加：每一步各自舍入，才能复现 kernel 的 FMA 链而不是一次性归约。
    for tap in range(width - 1):
        accumulator = accumulator + history[:, :, tap + 1] * taps[:, tap]
    return accumulator + projected_qkv.to(dtype) * taps[:, width - 1]


def conv_state_next_ref(
    projected_qkv: torch.Tensor,
    conv_state: torch.Tensor,
    state_slots: torch.Tensor,
) -> torch.Tensor:
    """返回移位后的 ``[B, C, W]`` state；只做移位与拷贝，要求逐位一致。"""
    if conv_state.ndim != 3 or projected_qkv.ndim != 2:
        raise ValueError("conv_state 必须为 [capacity, C, W]，projected_qkv 必须为 [B, C]")
    history = conv_state.index_select(0, state_slots)
    return torch.cat((history[:, :, 1:], projected_qkv.unsqueeze(-1)), dim=-1)


def split_grouped_qkv(
    activated: torch.Tensor, geometry: GdnFrontendGeometry
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """把 ``[B, C]`` 的 conv 输出按 channel 区间切成连续 grouped Q/K/V。

    返回 ``[1, B, H, D]``——FLA 的 packed varlen 布局；Q/K 保持 Hk 个 head，不做
    `repeat_interleave`，由 FLA 的 grouped-head 支持消费。

    三块各自 `contiguous`：native 入口写的是三块独立 buffer，oracle 必须给出同一
    layout 契约，否则 T3 比对 stride 时会把 channel 区间的 strided view 当成合规输出。
    """
    key_dim = geometry.key_dim
    query = activated[:, :key_dim]
    key = activated[:, key_dim : 2 * key_dim]
    value = activated[:, 2 * key_dim :]
    batch = activated.shape[0]
    return (
        query.reshape(1, batch, geometry.num_key_heads, geometry.key_head_dim).contiguous(),
        key.reshape(1, batch, geometry.num_key_heads, geometry.key_head_dim).contiguous(),
        value.reshape(1, batch, geometry.num_value_heads, geometry.value_head_dim).contiguous(),
    )


def causal_conv_update_qkv_ref(
    projected_qkv: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    state_slots: torch.Tensor,
    geometry: GdnFrontendGeometry = QWEN35_4B_GEOMETRY,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """decode frontend 的完整独立 oracle。

    与计划中的 native 入口不同，这里**不**原地写 ``conv_state``；调用方自行
    `index_copy_`，测试因此可以同时比较输出和写回前后的 state。

    Args:
        projected_qkv: ``[B, C]`` BF16（或 FP16/FP32）raw projection。
        conv_state: ``[capacity, C, W]``，与 `projected_qkv` 同 dtype/device。
        weight: ``[C, W]``，同 dtype/device。
        state_slots: ``[B]`` int64，互异且在 capacity 内。
        geometry: head 几何，默认 Qwen3.5-4B。

    Returns:
        ``(query, key, value, next_state)``：Q/K 为 ``[1, B, Hk, Dk]``，V 为
        ``[1, B, Hv, Dv]``，均与输入同 dtype；``next_state`` 为 ``[B, C, W]``。
    """
    if projected_qkv.shape[1] != geometry.conv_dim:
        raise ValueError(
            f"projected_qkv 通道数 {projected_qkv.shape[1]} 与 geometry conv_dim "
            f"{geometry.conv_dim} 不一致"
        )
    accumulator = conv_accumulator_ref(projected_qkv, conv_state, weight, state_slots)
    convolved = accumulator.to(projected_qkv.dtype)
    activated = torch.nn.functional.silu(convolved.float()).to(projected_qkv.dtype)
    query, key, value = split_grouped_qkv(activated, geometry)
    return query, key, value, conv_state_next_ref(projected_qkv, conv_state, state_slots)
