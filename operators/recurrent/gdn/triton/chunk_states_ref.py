"""GDN 状态导出的对照实现，不用于生产推理。

    FLA 原递归 kernel -> 全部块起点 h (FP32) -> 转 k.dtype -> chunk_fwd_o
                            |
                         返回作对照

沿用 FLA 0.5.2 的 chunk_gated_delta_rule 前向，只把 h 改为 FP32 分配。
直接调用 fla/ops/common/chunk_delta_h.py 的原 kernel，不调用 chunk_export 的副本。
v_new 与末态仍取寄存器值；h 的转换舍入是否一致由对拍检查。
仅支持推理前向、chunk_size=64、state_v_first=False；不支持 autograd、context parallel、
use_gate_in_kernel 或 beta sigmoid 融合。版本或可选后端不符时报错；升级 FLA 后须重新对拍。
"""

from __future__ import annotations

import torch
import triton
from fla.modules.l2norm import l2norm_fwd
from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_kernel_h_blockdim64
from fla.ops.common.chunk_o import chunk_fwd_o
from fla.ops.gated_delta_rule.chunk_fwd import chunk_gated_delta_rule_fwd_intra
from fla.ops.utils import chunk_local_cumsum
from fla.ops.utils.constant import RCP_LN2
from fla.ops.utils.index import prepare_chunk_indices, prepare_chunk_offsets

# 版本与派发路径守卫只是前置检查，不参与数值，与被对拍的 chunk_export 共用一份。
from operators.recurrent.gdn.triton.chunk_export import CHUNK_SIZE, require_fla_reference_path

__all__ = ["CHUNK_SIZE", "chunk_gated_delta_rule_with_chunk_states"]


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
    require_fla_reference_path()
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
