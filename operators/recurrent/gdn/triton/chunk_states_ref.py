"""GDN 分块预填充的参考实现：整份物化每个 64-token 块起点的 FP32 状态。

用途只有对拍：它调用 FLA 原 recurrence kernel，与 ``chunk_export.py`` 复制的 kernel 相互独立，
为紧凑旁路导出提供逐位 oracle。V4R §5.6 验收 0.5 实测它让 GDN 核心慢 43–46%，不进生产路径。

血缘：逐步复刻 ``flash-linear-attention==0.5.2`` 的 ``chunk_gated_delta_rule`` →
``ChunkGatedDeltaRuleFunction.forward`` → ``chunk_gated_delta_rule_fwd``（``fla/ops/gated_delta_rule/chunk.py``），
只替换 ``chunk_gated_delta_rule_fwd_h`` 的 launcher：``h`` 按 FP32 分配，再整份转成 ``k.dtype`` 交给
``chunk_fwd_o``。recurrence kernel 在每个块开始处把寄存器中的 FP32 状态按 ``h`` 的元素类型写出
（``fla/ops/common/chunk_delta_h.py``），``v_new`` 与末态都取寄存器值，与 ``h`` 的存储 dtype 无关；
因此 BF16 输出能否与公共入口逐位相同只取决于「kernel 内 FP32→BF16」与 ``Tensor.to`` 的舍入是否一致，
由 ``tests/kernels/test_gdn_chunk_export.py`` 对拍证明，不在这里假设。

只覆盖推理前向：无 autograd、无 context parallel、无 ``use_gate_in_kernel`` / beta sigmoid 融合、
``state_v_first=False``、``chunk_size=64``。FLA 把公共入口派发给可选 backend（FlashQLA、Ascend、
TileLang、intra-card CP）时，本入口与公共入口不再是同一实现，因此检测到任一可用 backend 即报错，
不静默走另一条路径。版本锁定：FLA 升级后必须重新核对上述调用顺序并重跑对拍。
"""

from __future__ import annotations

import importlib.metadata

import torch
import triton
from fla.modules.l2norm import l2norm_fwd
from fla.ops.backends import BackendRegistry
from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_kernel_h_blockdim64
from fla.ops.common.chunk_o import chunk_fwd_o
from fla.ops.gated_delta_rule.chunk_fwd import chunk_gated_delta_rule_fwd_intra
from fla.ops.utils import chunk_local_cumsum
from fla.ops.utils.constant import RCP_LN2
from fla.ops.utils.index import prepare_chunk_indices, prepare_chunk_offsets

__all__ = ["CHUNK_SIZE", "chunk_gated_delta_rule_with_chunk_states"]

CHUNK_SIZE = 64
_FLA_VERSION = "0.5.2"
_checked_dispatch = False


def _require_triton_reference_path() -> None:
    """确认公共入口在本环境走的就是本文件复刻的 Triton 路径。"""
    global _checked_dispatch
    if _checked_dispatch:
        return
    version = importlib.metadata.version("flash-linear-attention")
    if version != _FLA_VERSION:
        raise RuntimeError(f"chunk_states_ref 复刻自 FLA {_FLA_VERSION}，当前为 {version}；须重新核对调用顺序")
    for operation in ("gated_delta_rule", "common"):
        BackendRegistry.ensure_initialized(operation)
        registry = BackendRegistry._registries.get(operation)
        if registry is None:
            continue
        active = [be.backend_type for be in registry._get_sorted_backends() if be.is_available() and be.is_enabled()]
        if active:
            raise RuntimeError(f"FLA {operation} 启用了可选 backend {active}，公共入口不再是本入口复刻的 Triton 路径")
    _checked_dispatch = True


def chunk_gated_delta_rule_with_chunk_states(
    q: torch.Tensor,  # (1, T, H, K)
    k: torch.Tensor,  # (1, T, H, K)
    v: torch.Tensor,  # (1, T, HV, V)
    g: torch.Tensor,  # (1, T, HV)          FP32 对数门
    beta: torch.Tensor,  # (1, T, HV)
    initial_state: torch.Tensor | None,  # (N, HV, K, V)       FP32
    cu_seqlens: torch.LongTensor,  # (N + 1,)
    scale: float | None = None,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """与 ``chunk_gated_delta_rule(..., output_final_state=True, cu_seqlens=...)`` 相同的前向，另返回块起点状态。

    Args:
        q, k, v, g, beta: packed varlen 输入，batch 维必须为 1，与公共入口同语义。
        initial_state: 每条序列的初态；``None`` 视为零初态。
        cu_seqlens: 各序列在 packed 维上的起止偏移。
        scale: 缺省为 ``K ** -0.5``。
        use_qk_l2norm_in_kernel: 与公共入口同名参数一致。

    Returns:
        ``(o, final_state, h)``：``o`` 形状同 ``v``、dtype 同 ``k``；``final_state`` 为
        ``(N, HV, K, V)`` FP32；``h`` 为 ``(1, NT, HV, K, V)`` FP32，``NT`` 是全部序列的块数之和。
        序列 ``n`` 的第 ``c`` 个本地块在 ``h[0, chunk_offsets[n] + c]``，保存的是**进入该块之前**的
        状态：``c=0`` 等于初态，``c`` 对应位置 ``cu_seqlens[n] + c * 64`` 之前的全部前缀。
        序列末态不在 ``h`` 中，只能取 ``final_state``。

    Raises:
        RuntimeError: FLA 版本不符，或公共入口会被派发到非 Triton backend。
        ValueError: 输入形状违反上面的约束。
    """
    _require_triton_reference_path()
    if q.shape[0] != 1:
        raise ValueError(f"packed varlen 要求 batch 维为 1，实际 {q.shape[0]}")
    num_seqs = len(cu_seqlens) - 1
    if initial_state is not None and initial_state.shape[0] != num_seqs:
        raise ValueError(f"initial_state 条数 {initial_state.shape[0]} 与序列数 {num_seqs} 不一致")
    if scale is None:
        scale = k.shape[-1] ** -0.5
    # 公共入口的 input_guard 会把输入转成 contiguous；kernel 按连续步长寻址。
    q, k, v, g, beta = (t.contiguous() for t in (q, k, v, g, beta))
    if initial_state is not None:
        initial_state = initial_state.contiguous()

    # 阶段 1: 与 ChunkGatedDeltaRuleFunction.forward 相同的预处理（L2 norm、块索引）。
    if use_qk_l2norm_in_kernel:
        q, _ = l2norm_fwd(q)
        k, _ = l2norm_fwd(k)
    chunk_indices = prepare_chunk_indices(cu_seqlens, CHUNK_SIZE)

    # 阶段 2: 块内累积门与 WY 表示，原样调用 FLA。
    g = chunk_local_cumsum(g, chunk_size=CHUNK_SIZE, scale=RCP_LN2, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices)
    w, u, _ = chunk_gated_delta_rule_fwd_intra(
        k=k, v=v, g=g, beta=beta, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, chunk_size=CHUNK_SIZE
    )

    # 阶段 3: 块间 recurrence。与 chunk_gated_delta_rule_fwd_h 的唯一差别是 h 的 dtype：
    # kernel 按 h 的元素类型 store，FP32 分配即得到未舍入的块起点状态。
    _, total_tokens, _, head_k = k.shape
    head_v, num_v_heads = u.shape[-1], u.shape[2]
    num_chunks = len(chunk_indices)
    h = k.new_empty(1, num_chunks, num_v_heads, head_k, head_v, dtype=torch.float32)  # (1, NT, HV, K, V)
    final_state = k.new_zeros(num_seqs, num_v_heads, head_k, head_v, dtype=torch.float32)  # (N, HV, K, V)
    v_new = torch.empty_like(u)  # (1, T, HV, V)

    def grid(meta):
        return (triton.cdiv(head_v, meta["BV"]), num_seqs * num_v_heads)

    chunk_gated_delta_rule_fwd_kernel_h_blockdim64[grid](
        k=k,
        v=u,
        w=w,
        v_new=v_new,
        g=g,
        gk=None,
        h=h,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        chunk_offsets=prepare_chunk_offsets(cu_seqlens, CHUNK_SIZE),
        T=total_tokens,
        H=k.shape[2],
        HV=num_v_heads,
        K=head_k,
        V=head_v,
        BT=CHUNK_SIZE,
        STATE_V_FIRST=False,
    )

    # 阶段 4: 输出读 k.dtype 的 h，与公共入口的 BF16 h 对齐；FP32 副本原样返回给调用方。
    o = chunk_fwd_o(
        q=q,
        k=k,
        v=v_new,
        h=h.to(k.dtype),
        g=g,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        state_v_first=False,
        chunk_size=CHUNK_SIZE,
    )
    return o, final_state, h
