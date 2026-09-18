"""GDN 分块预填充 + 块起点 FP32 状态的紧凑旁路导出。

血缘：``flash-linear-attention==0.5.2`` 的 ``chunk_gated_delta_rule`` 前向
（``fla/ops/gated_delta_rule/chunk.py`` 的 ``ChunkGatedDeltaRuleFunction.forward`` →
``chunk_gated_delta_rule_fwd``）。除块间 recurrence 外全部原样调用 FLA；recurrence kernel 复制自
``fla/ops/common/chunk_delta_h.py::chunk_gated_delta_rule_fwd_kernel_h_blockdim64``，只保留模型用到的
分支（varlen、标量门 ``g``、无 ``gk``、``state_v_first=False``、保存 ``v_new``），算术与存储顺序不变，
并加一处旁路：块起点若被选为导出点，把寄存器里的 FP32 状态额外写进紧凑缓冲区；目标为 INT8 / FP8 检查点池时，
同一旁路就地按每（头，v）列量化后写 8-bit 负载与 FP32 缩放因子（``EXPORT_QUANT``，``EXPORT_FP8`` 选负载格式；
量化 helper 取自 ``checkpoint_quant.py``，与 PyTorch oracle、引擎 CUDA kernel 逐位一致）。``h`` 仍按
``k.dtype`` 写出、原样交给 ``chunk_fwd_o``，所以输出与末态应与公共入口逐位相同——由逐 config
对拍测试证明。

为什么不整份物化 FP32 ``h``：它额外写出与 ``h`` 等大的 FP32 流量，GDN 核心明显变慢；那条参考实现
留在 ``chunk_states_ref.py`` 作 oracle。旁路只写被选中的块：每个导出点
``HV × K × V × 4`` 字节（Qwen3.5-4B 为 2 MiB/层）。

只覆盖推理前向；公共入口会被 FLA 派发到可选 backend 时本入口不再与它等价，检测到即报错。
FLA 升级后必须重新核对 kernel 与调用顺序并重跑对拍。
"""

from __future__ import annotations

import importlib.metadata
from collections.abc import Sequence

import torch
import triton
import triton.language as tl
from fla.modules.l2norm import l2norm_fwd
from fla.ops.backends import BackendRegistry
from fla.ops.common.chunk_o import chunk_fwd_o
from fla.ops.gated_delta_rule.chunk_fwd import chunk_gated_delta_rule_fwd_intra
from fla.ops.utils import chunk_local_cumsum
from fla.ops.utils.constant import RCP_LN2
from fla.ops.utils.index import prepare_chunk_indices, prepare_chunk_offsets
from fla.ops.utils.op import exp2
from fla.utils import IS_NVIDIA_BLACKWELL, check_shared_mem

from operators.recurrent.gdn.triton.checkpoint_quant import column_absmax, column_scale, quantize_columns

__all__ = [
    "CHUNK_SIZE",
    "FWD_H_CONFIGS",
    "build_export_slot",
    "chunk_gated_delta_rule_export_into",
    "chunk_gated_delta_rule_with_exports",
    "require_fla_reference_path",
]

CHUNK_SIZE = 64
_FLA_VERSION = "0.5.2"
_checked_dispatch = False

# 与 FLA 0.5.2 的 autotune 空间逐项相同（同一组硬件判定）：不同 BV / warp 数只改变 V 方向的
# 切分与线程映射，逐 config 对拍覆盖它们是否改变数值。key 在 FLA 之外多 ``EXPORT_QUANT`` / ``EXPORT_FP8``：
# 8-bit 旁路多出列 absmax 与量化的寄存器压力，最优 config 不必与 FP32 旁路相同。
FWD_H_CONFIGS = [
    triton.Config({"BV": BV}, num_warps=num_warps, num_stages=num_stages)
    for num_warps in ([2] if IS_NVIDIA_BLACKWELL else [2, 4])
    for num_stages in ([2, 3, 4] if check_shared_mem("ampere") else [2, 1])
    for BV in ([32, 64] if check_shared_mem("ada") else [32])
]


def require_fla_reference_path() -> None:
    """确认 FLA 版本与公共入口的派发路径就是本文件复刻的 Triton 实现。"""
    global _checked_dispatch
    if _checked_dispatch:
        return
    version = importlib.metadata.version("flash-linear-attention")
    if version != _FLA_VERSION:
        raise RuntimeError(f"GDN chunk export 复刻自 FLA {_FLA_VERSION}，当前为 {version}；须重新核对 kernel")
    for operation in ("gated_delta_rule", "common"):
        BackendRegistry.ensure_initialized(operation)
        registry = BackendRegistry._registries.get(operation)
        if registry is None:
            continue
        active = [be.backend_type for be in registry._get_sorted_backends() if be.is_available() and be.is_enabled()]
        if active:
            raise RuntimeError(f"FLA {operation} 启用了可选 backend {active}，公共入口不再是本入口复刻的 Triton 路径")
    _checked_dispatch = True


# constexpr 约束：K ≤ 256（状态按 64 行一段、至多 4 段放寄存器）；HV 是 H 的整数倍（GVA，k 行按
# i_h // (HV // H) 共享）；BT 固定为 64，与 FLA chunk_size 一致；BV 取自 FWD_H_CONFIGS。
# USE_INITIAL_STATE=False 时 h0 为 None；HAS_EXPORT=False 时 export_slot / export_states 为 None 且不被访问。
# EXPORT_QUANT=True 时 export_states 为 int8（EXPORT_FP8=False）或 float8_e4m3fn（EXPORT_FP8=True）的 (R, HV, K, V)，
# export_scales 为 FP32 (R, HV, V)；否则 export_scales 为 None。
@triton.jit(do_not_specialize=["T"])
def _fwd_h_export_kernel(
    k,
    v,
    w,
    v_new,
    g,
    h,
    h0,
    ht,
    cu_seqlens,
    chunk_offsets,
    export_slot,
    export_states,
    export_scales,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    HAS_EXPORT: tl.constexpr,
    EXPORT_QUANT: tl.constexpr,
    EXPORT_FP8: tl.constexpr,
):
    # 程序映射：program (i_v, i_nh) 负责序列 i_n、value head i_h 的 V 方向第 i_v 个 BV 切片，
    # 沿本序列的块顺序串行推进；状态按 K 方向 64 行一段存在寄存器 b_h1..b_h4（K ≤ 256）。
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_h = i_nh // HV, i_nh % HV
    bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(cu_seqlens + i_n + 1).to(tl.int32)
    T = eos - bos
    NT = tl.cdiv(T, BT)
    boh = tl.load(chunk_offsets + i_n).to(tl.int32)

    b_h1 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 64:
        b_h2 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 128:
        b_h3 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 192:
        b_h4 = tl.zeros([64, BV], dtype=tl.float32)

    h += (boh * HV + i_h).to(tl.int64) * K * V
    v += (bos * HV + i_h).to(tl.int64) * V
    k += (bos * H + i_h // (HV // H)).to(tl.int64) * K
    w += (bos * HV + i_h).to(tl.int64) * K
    v_new += (bos * HV + i_h).to(tl.int64) * V
    if USE_INITIAL_STATE:
        h0 = h0 + i_nh * K * V
    ht = ht + i_nh * K * V

    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    o_k1 = tl.arange(0, 64)
    m_k1 = o_k1 < K
    o_k2 = 64 + o_k1
    m_k2 = o_k2 < K
    o_k3 = 128 + o_k1
    m_k3 = o_k3 < K
    o_k4 = 192 + o_k1
    m_k4 = o_k4 < K
    # 阶段 1: 载入 FP32 初态。
    if USE_INITIAL_STATE:
        b_h1 += tl.load(h0 + o_k1[:, None] * V + o_v[None, :], mask=m_k1[:, None] & m_v[None, :], other=0.0).to(
            tl.float32
        )
        if K > 64:
            b_h2 += tl.load(h0 + o_k2[:, None] * V + o_v[None, :], mask=m_k2[:, None] & m_v[None, :], other=0.0).to(
                tl.float32
            )
        if K > 128:
            b_h3 += tl.load(h0 + o_k3[:, None] * V + o_v[None, :], mask=m_k3[:, None] & m_v[None, :], other=0.0).to(
                tl.float32
            )
        if K > 192:
            b_h4 += tl.load(h0 + o_k4[:, None] * V + o_v[None, :], mask=m_k4[:, None] & m_v[None, :], other=0.0).to(
                tl.float32
            )

    for i_t in range(NT):
        i_t_int64 = i_t.to(tl.int64)
        o_t = i_t * BT + tl.arange(0, BT)
        m_t = o_t < T
        # 阶段 2: 块起点状态写入 h（k.dtype，供 chunk_fwd_o 读）。
        p_h1 = h + i_t_int64 * HV * K * V + o_k1[:, None] * V + o_v[None, :]
        tl.store(p_h1, b_h1.to(p_h1.dtype.element_ty), mask=m_k1[:, None] & m_v[None, :])
        if K > 64:
            p_h2 = h + i_t_int64 * HV * K * V + o_k2[:, None] * V + o_v[None, :]
            tl.store(p_h2, b_h2.to(p_h2.dtype.element_ty), mask=m_k2[:, None] & m_v[None, :])
        if K > 128:
            p_h3 = h + i_t_int64 * HV * K * V + o_k3[:, None] * V + o_v[None, :]
            tl.store(p_h3, b_h3.to(p_h3.dtype.element_ty), mask=m_k3[:, None] & m_v[None, :])
        if K > 192:
            p_h4 = h + i_t_int64 * HV * K * V + o_k4[:, None] * V + o_v[None, :]
            tl.store(p_h4, b_h4.to(p_h4.dtype.element_ty), mask=m_k4[:, None] & m_v[None, :])

        # 阶段 2b（旁路）: 被选中的块起点把同一份寄存器状态写进紧凑缓冲区的第 i_e 行。
        # 只读寄存器、不改 b_h，后续 recurrence 与不导出时完全相同。
        if HAS_EXPORT:
            i_e = tl.load(export_slot + boh + i_t)
            if i_e >= 0:
                p_e = export_states + (i_e.to(tl.int64) * HV + i_h) * K * V
                if EXPORT_QUANT:
                    # 程序持有本头全部 K 行与一段 BV 列，列 absmax 在寄存器里跨各 64 行段合并，不跨程序。
                    amax = column_absmax(b_h1, m_k1[:, None] & m_v[None, :])
                    if K > 64:
                        amax = tl.maximum(amax, column_absmax(b_h2, m_k2[:, None] & m_v[None, :]))
                    if K > 128:
                        amax = tl.maximum(amax, column_absmax(b_h3, m_k3[:, None] & m_v[None, :]))
                    if K > 192:
                        amax = tl.maximum(amax, column_absmax(b_h4, m_k4[:, None] & m_v[None, :]))
                    scales, invalid = column_scale(amax, EXPORT_FP8)
                    tl.store(export_scales + (i_e.to(tl.int64) * HV + i_h) * V + o_v, scales, mask=m_v)
                    b_e1 = quantize_columns(b_h1, scales, invalid, EXPORT_FP8)
                    if K > 64:
                        b_e2 = quantize_columns(b_h2, scales, invalid, EXPORT_FP8)
                    if K > 128:
                        b_e3 = quantize_columns(b_h3, scales, invalid, EXPORT_FP8)
                    if K > 192:
                        b_e4 = quantize_columns(b_h4, scales, invalid, EXPORT_FP8)
                else:
                    b_e1 = b_h1
                    if K > 64:
                        b_e2 = b_h2
                    if K > 128:
                        b_e3 = b_h3
                    if K > 192:
                        b_e4 = b_h4
                tl.store(p_e + o_k1[:, None] * V + o_v[None, :], b_e1, mask=m_k1[:, None] & m_v[None, :])
                if K > 64:
                    tl.store(p_e + o_k2[:, None] * V + o_v[None, :], b_e2, mask=m_k2[:, None] & m_v[None, :])
                if K > 128:
                    tl.store(p_e + o_k3[:, None] * V + o_v[None, :], b_e3, mask=m_k3[:, None] & m_v[None, :])
                if K > 192:
                    tl.store(p_e + o_k4[:, None] * V + o_v[None, :], b_e4, mask=m_k4[:, None] & m_v[None, :])

        # 阶段 3: v_new = v - w @ h（WY 表示下本块的新值）。
        p_w = w + o_t[:, None] * (HV * K) + o_k1[None, :]
        b_w = tl.load(p_w, mask=m_t[:, None] & m_k1[None, :], other=0.0)
        b_v = tl.dot(b_w, b_h1.to(b_w.dtype))
        if K > 64:
            p_w = w + o_t[:, None] * (HV * K) + o_k2[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & m_k2[None, :], other=0.0)
            b_v += tl.dot(b_w, b_h2.to(b_w.dtype))
        if K > 128:
            p_w = w + o_t[:, None] * (HV * K) + o_k3[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & m_k3[None, :], other=0.0)
            b_v += tl.dot(b_w, b_h3.to(b_w.dtype))
        if K > 192:
            p_w = w + o_t[:, None] * (HV * K) + o_k4[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & m_k4[None, :], other=0.0)
            b_v += tl.dot(b_w, b_h4.to(b_w.dtype))
        p_v = v + o_t[:, None] * (HV * V) + o_v[None, :]
        b_v = tl.load(p_v, mask=m_t[:, None] & m_v[None, :], other=0.0) - b_v

        p_v = v_new + o_t[:, None] * (HV * V) + o_v[None, :]
        tl.store(p_v, b_v.to(p_v.dtype.element_ty), mask=m_t[:, None] & m_v[None, :])

        # 阶段 4: 门控衰减；块尾之外的行由 m_t 置零（中性值 0）。
        last_idx = min((i_t + 1) * BT, T) - 1
        b_g_last = tl.load(g + (bos * HV + last_idx * HV + i_h).to(tl.int64)).to(tl.float32)
        p_g = g + (bos * HV + i_h).to(tl.int64) + o_t * HV
        b_g = tl.load(p_g, mask=m_t, other=0.0).to(tl.float32)
        b_v = b_v * tl.where(m_t, exp2(b_g_last - b_g), 0)[:, None]
        b_g_last = exp2(b_g_last)
        b_h1 *= b_g_last
        if K > 64:
            b_h2 *= b_g_last
        if K > 128:
            b_h3 *= b_g_last
        if K > 192:
            b_h4 *= b_g_last
        b_v = b_v.to(k.dtype.element_ty)

        # 阶段 5: h += k^T @ v_new。
        p_k = k + o_k1[:, None] + o_t[None, :] * (H * K)
        b_k = tl.load(p_k, mask=m_k1[:, None] & m_t[None, :], other=0.0)
        b_h1 += tl.dot(b_k, b_v)
        if K > 64:
            p_k = k + o_k2[:, None] + o_t[None, :] * (H * K)
            b_k = tl.load(p_k, mask=m_k2[:, None] & m_t[None, :], other=0.0)
            b_h2 += tl.dot(b_k, b_v)
        if K > 128:
            p_k = k + o_k3[:, None] + o_t[None, :] * (H * K)
            b_k = tl.load(p_k, mask=m_k3[:, None] & m_t[None, :], other=0.0)
            b_h3 += tl.dot(b_k, b_v)
        if K > 192:
            p_k = k + o_k4[:, None] + o_t[None, :] * (H * K)
            b_k = tl.load(p_k, mask=m_k4[:, None] & m_t[None, :], other=0.0)
            b_h4 += tl.dot(b_k, b_v)

    # 阶段 6: FP32 末态。
    tl.store(ht + o_k1[:, None] * V + o_v[None, :], b_h1.to(ht.dtype.element_ty), mask=m_k1[:, None] & m_v[None, :])
    if K > 64:
        tl.store(ht + o_k2[:, None] * V + o_v[None, :], b_h2.to(ht.dtype.element_ty), mask=m_k2[:, None] & m_v[None, :])
    if K > 128:
        tl.store(ht + o_k3[:, None] * V + o_v[None, :], b_h3.to(ht.dtype.element_ty), mask=m_k3[:, None] & m_v[None, :])
    if K > 192:
        tl.store(ht + o_k4[:, None] * V + o_v[None, :], b_h4.to(ht.dtype.element_ty), mask=m_k4[:, None] & m_v[None, :])


_fwd_h_export_autotuned = triton.autotune(configs=FWD_H_CONFIGS, key=["H", "HV", "K", "V", "BT", "EXPORT_QUANT", "EXPORT_FP8"])(_fwd_h_export_kernel)


def build_export_slot(
    num_chunks: int,
    exports: Sequence[tuple[int, int]],
    num_rows: int,
    device: torch.device,
) -> torch.Tensor:
    """把 host 端「全局块号 → 目标行」编成设备映射表 ``(NT,)`` int32，-1 表示不导出。

    Args:
        num_chunks: 本批全部序列的块数之和，即 ``sum(ceil(len_n / 64))``。
        exports: ``(全局块号, 目标行)`` 对；块号互不相同，行号互不相同。
        num_rows: 目标张量的行数，行号必须落在 ``[0, num_rows)``。
        device: 映射表所在设备。

    Raises:
        ValueError: 块号或行号越界 / 重复。
    """
    slot_of_chunk = [-1] * num_chunks
    rows = set()
    for chunk, row in exports:
        if not 0 <= chunk < num_chunks:
            raise ValueError(f"导出块号 {chunk} 越界，本批共 {num_chunks} 块")
        if slot_of_chunk[chunk] != -1:
            raise ValueError(f"导出块号 {chunk} 重复")
        if not 0 <= row < num_rows or row in rows:
            raise ValueError(f"导出目标行 {row} 越界或重复（共 {num_rows} 行）")
        slot_of_chunk[chunk] = row
        rows.add(row)
    # pageable 内存的 H2D 会让 host 等设备队列排空，之后的 kernel 全部变成现排现跑；
    # 经 pinned 缓冲异步拷贝，host 不等设备。
    return torch.tensor(slot_of_chunk, dtype=torch.int32, pin_memory=True).to(device, non_blocking=True)


def chunk_gated_delta_rule_export_into(
    q: torch.Tensor,  # (1, T, H, K)
    k: torch.Tensor,  # (1, T, H, K)
    v: torch.Tensor,  # (1, T, HV, V)
    g: torch.Tensor,  # (1, T, HV)          FP32 对数门
    beta: torch.Tensor,  # (1, T, HV)
    initial_state: torch.Tensor | None,  # (N, HV, K, V)       FP32
    cu_seqlens: torch.LongTensor,  # (N + 1,)
    export_slot: torch.Tensor | None = None,  # (NT,)               int32，见 build_export_slot
    export_states: torch.Tensor | None = None,  # (R, HV, K, V)       FP32 / int8 / float8_e4m3fn，导出目标
    scale: float | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    config: triton.Config | None = None,
    *,
    export_scales: torch.Tensor | None = None,  # (R, HV, V)          FP32，仅 8-bit 目标
) -> tuple[torch.Tensor, torch.Tensor]:
    """与 ``chunk_gated_delta_rule(..., output_final_state=True, cu_seqlens=...)`` 相同的前向，并按映射表导出块起点状态。

    Args:
        q, k, v, g, beta: packed varlen 输入，batch 维必须为 1，与公共入口同语义。
        initial_state: 每条序列的 FP32 初态；``None`` 视为零初态。
        cu_seqlens: 各序列在 packed 维上的起止偏移。
        export_slot: 全局块号到 ``export_states`` 行的映射。序列 ``n`` 的本地块 ``c`` 的全局块号是
            ``chunk_offsets[n] + c``（``chunk_offsets`` 即 FLA ``prepare_chunk_offsets(cu_seqlens, 64)``）；
            写出的是**进入该块之前**的状态，即位置 ``cu_seqlens[n] + 64 c`` 之前全部前缀的状态，
            ``c=0`` 等于初态。序列末态不在任何块起点上，只能取返回的 ``final_state``。
            ``None`` 时不导出，kernel 编译为无旁路版本。
        export_states: 导出目标，例如检查点池某一层 ``(capacity, HV, K, V)``；只写映射到的行。FP32 时写原状态；
            int8 / float8_e4m3fn 时按每（头，v）列量化，缩放因子写进 ``export_scales`` 的同一行。
        scale: 缺省为 ``K ** -0.5``。
        use_qk_l2norm_in_kernel: 与公共入口同名参数一致。
        config: 只供对拍固定 kernel config；缺省走 autotune。
        export_scales: ``export_states`` 为 8-bit 时必填，``(R, HV, V)`` FP32 连续；FP32 目标时必须为 ``None``。

    Returns:
        ``(o, final_state)``：``o`` 形状同 ``v``、dtype 同 ``k``；``final_state`` 为 ``(N, HV, K, V)`` FP32。

    Raises:
        RuntimeError: FLA 版本不符，或公共入口会被派发到非 Triton backend。
        ValueError: 输入形状违反上面的约束。
    """
    require_fla_reference_path()
    if q.shape[0] != 1:
        raise ValueError(f"packed varlen 要求 batch 维为 1，实际 {q.shape[0]}")
    num_seqs = len(cu_seqlens) - 1
    if initial_state is not None and initial_state.shape[0] != num_seqs:
        raise ValueError(f"initial_state 条数 {initial_state.shape[0]} 与序列数 {num_seqs} 不一致")
    head_k = k.shape[-1]
    if head_k > 256:
        raise ValueError(f"recurrence kernel 只支持 K ≤ 256，实际 {head_k}")
    if (export_slot is None) != (export_states is None):
        raise ValueError("export_slot 与 export_states 必须同时给出")
    if scale is None:
        scale = head_k**-0.5
    # 公共入口的 input_guard 会把输入转成 contiguous；kernel 按连续步长寻址。
    q, k, v, g, beta = (t.contiguous() for t in (q, k, v, g, beta))
    if initial_state is not None:
        initial_state = initial_state.contiguous()

    # 阶段 1: 与 ChunkGatedDeltaRuleFunction.forward 相同的预处理（L2 norm、块索引）。
    if use_qk_l2norm_in_kernel:
        q, _ = l2norm_fwd(q)
        k, _ = l2norm_fwd(k)
    chunk_indices = prepare_chunk_indices(cu_seqlens, CHUNK_SIZE)
    num_chunks = len(chunk_indices)

    # 阶段 2: 块内累积门与 WY 表示，原样调用 FLA。
    g = chunk_local_cumsum(g, chunk_size=CHUNK_SIZE, scale=RCP_LN2, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices)
    w, u, _ = chunk_gated_delta_rule_fwd_intra(
        k=k, v=v, g=g, beta=beta, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, chunk_size=CHUNK_SIZE
    )

    # 阶段 3: 块间 recurrence 与旁路导出。
    _, total_tokens, num_heads, _ = k.shape
    head_v, num_v_heads = u.shape[-1], u.shape[2]
    has_export = export_slot is not None
    quantized_export = has_export and export_states.dtype in (torch.int8, torch.float8_e4m3fn)
    if has_export:
        # 形状全部是 host 已知量，校验不引入同步。kernel 按 (row, HV, K, V) 连续步长寻址目标行。
        if export_slot.shape != (num_chunks,) or export_slot.dtype != torch.int32:
            raise ValueError(
                f"export_slot 应为 ({num_chunks},) int32，实际 {tuple(export_slot.shape)} {export_slot.dtype}"
            )
        if (
            export_states.dtype not in (torch.float32, torch.int8, torch.float8_e4m3fn)
            or export_states.dim() != 4
            or tuple(export_states.shape[1:]) != (num_v_heads, head_k, head_v)
            or not export_states.is_contiguous()
        ):
            raise ValueError(
                f"export_states 应为连续 (R, {num_v_heads}, {head_k}, {head_v}) FP32 / int8 / float8_e4m3fn，"
                f"实际 {tuple(export_states.shape)} {export_states.dtype}"
            )
        expected_scales = (export_states.shape[0], num_v_heads, head_v)
        if quantized_export and (
            export_scales is None
            or export_scales.dtype != torch.float32
            or tuple(export_scales.shape) != expected_scales
            or not export_scales.is_contiguous()
        ):
            raise ValueError(f"8-bit 导出目标需要连续 {expected_scales} FP32 的 export_scales")
    if export_scales is not None and not quantized_export:
        raise ValueError("export_scales 只配合 int8 / float8_e4m3fn export_states 使用")
    h = k.new_empty(1, num_chunks, num_v_heads, head_k, head_v)  # (1, NT, HV, K, V)
    final_state = k.new_zeros(num_seqs, num_v_heads, head_k, head_v, dtype=torch.float32)  # (N, HV, K, V)
    v_new = torch.empty_like(u)  # (1, T, HV, V)

    args = {
        "k": k,
        "v": u,
        "w": w,
        "v_new": v_new,
        "g": g,
        "h": h,
        "h0": initial_state,
        "ht": final_state,
        "cu_seqlens": cu_seqlens,
        "chunk_offsets": prepare_chunk_offsets(cu_seqlens, CHUNK_SIZE),
        "export_slot": export_slot,
        "export_states": export_states,
        "export_scales": export_scales,
        "T": total_tokens,
        "H": num_heads,
        "HV": num_v_heads,
        "K": head_k,
        "V": head_v,
        "BT": CHUNK_SIZE,
        "USE_INITIAL_STATE": initial_state is not None,
        "HAS_EXPORT": has_export,
        "EXPORT_QUANT": quantized_export,
        "EXPORT_FP8": quantized_export and export_states.dtype == torch.float8_e4m3fn,
    }

    if config is None:
        _fwd_h_export_autotuned[lambda meta: (triton.cdiv(head_v, meta["BV"]), num_seqs * num_v_heads)](**args)
    else:
        _fwd_h_export_kernel[(triton.cdiv(head_v, config.kwargs["BV"]), num_seqs * num_v_heads)](
            **args, **config.kwargs, num_warps=config.num_warps, num_stages=config.num_stages
        )

    # 阶段 4: 输出，与公共入口相同地读 k.dtype 的 h。
    o = chunk_fwd_o(
        q=q,
        k=k,
        v=v_new,
        h=h,
        g=g,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        state_v_first=False,
        chunk_size=CHUNK_SIZE,
    )
    return o, final_state


def chunk_gated_delta_rule_with_exports(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    cu_seqlens: torch.LongTensor,
    export_chunks: Sequence[int] = (),
    scale: float | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    config: triton.Config | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """``chunk_gated_delta_rule_export_into`` 的便捷形式：导出到新分配的紧凑缓冲。

    ``export_chunks`` 是 host 端全局块号；返回 ``(o, final_state, exported)``，``exported`` 为
    ``(M, HV, K, V)`` FP32，第 i 行对应 ``export_chunks[i]``，不导出时为 ``None``。
    """
    if not export_chunks:
        o, final_state = chunk_gated_delta_rule_export_into(
            q, k, v, g, beta, initial_state, cu_seqlens, None, None, scale, use_qk_l2norm_in_kernel, config
        )
        return o, final_state, None
    lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
    num_chunks = sum((n + CHUNK_SIZE - 1) // CHUNK_SIZE for n in lengths)
    exported = k.new_empty(len(export_chunks), v.shape[2], k.shape[-1], v.shape[-1], dtype=torch.float32)
    export_slot = build_export_slot(
        num_chunks, [(chunk, row) for row, chunk in enumerate(export_chunks)], len(export_chunks), k.device
    )
    o, final_state = chunk_gated_delta_rule_export_into(
        q, k, v, g, beta, initial_state, cu_seqlens, export_slot, exported, scale, use_qk_l2norm_in_kernel, config
    )
    return o, final_state, exported
