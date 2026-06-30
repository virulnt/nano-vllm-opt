"""attention 的独立 PyTorch oracle。

这些实现是 Triton / CUDA backend 的**判据**，不是它们的简化版：地址计算、mask 语义和
softmax 都用 PyTorch 张量运算从公式直接写出，不复用任何 backend 的 helper、tile 划分或
block-table 寻址代码。Triton kernel 与它自己的 oracle 共享一个寻址 bug 是这类项目最容易
漏掉的失效模式，所以 paged 路径在这里一律先**显式 gather** 成连续 K/V 再算 attention。

数值契约：

* 全程 FP32 opmath，只在返回前转回 ``q.dtype``。
* causal 采用 FlashAttention 的右下对齐语义：query 位置按 ``cached = seqlen_k -
  seqlen_q`` 偏移，即 mask 掉 ``pos_k > pos_q + cached``。带 prefix 的 chunked prefill
  依赖这一点。
* ``context_len == 0`` 的序列输出全零，与 Triton kernel 的 ``safe_l`` 兜底一致；
  softmax 在这里没有可归一化的行，返回 NaN 才是错误行为。
"""

from __future__ import annotations

import torch

__all__ = [
    "dense_attention_ref",
    "decode_attention_ref",
    "varlen_attention_ref",
    "gather_paged_kv",
    "paged_attention_ref",
    "paged_decode_attention_ref",
    "dequantize_symmetric_kv",
]


def _default_scale(head_dim: int, scale: float | None) -> float:
    return head_dim**-0.5 if scale is None else float(scale)


def _expand_kv(x: torch.Tensor, groups: int, dim: int) -> torch.Tensor:
    """GQA 展开：把 kv_head 维复制成 q_head 维。"""
    return x.repeat_interleave(groups, dim=dim)


def dense_attention_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = False,
    scale: float | None = None,
) -> torch.Tensor:
    """dense（等长 batch）attention。

    Args:
        q: ``[batch, seqlen_q, num_q_heads, head_dim]``。
        k: ``[batch, seqlen_k, num_kv_heads, head_dim]``。
        v: 与 ``k`` 同形。
        causal: 右下对齐的因果掩码。
        scale: 默认 ``head_dim ** -0.5``。

    Returns:
        ``[batch, seqlen_q, num_q_heads, head_dim]``，dtype 跟随 ``q``。
    """
    _, seqlen_q, num_q_heads, head_dim = q.shape
    _, seqlen_k, num_kv_heads, _ = k.shape
    if num_q_heads % num_kv_heads != 0:
        raise ValueError("num_q_heads 必须是 num_kv_heads 的整数倍")
    groups = num_q_heads // num_kv_heads
    scale_value = _default_scale(head_dim, scale)

    q_f = q.float().permute(0, 2, 1, 3)  # [B, H, Sq, D]
    k_f = _expand_kv(k.float(), groups, dim=2).permute(0, 2, 1, 3)
    v_f = _expand_kv(v.float(), groups, dim=2).permute(0, 2, 1, 3)

    scores = torch.matmul(q_f, k_f.transpose(-1, -2)) * scale_value  # [B, H, Sq, Sk]
    if causal:
        cached = seqlen_k - seqlen_q
        pos_q = torch.arange(seqlen_q, device=q.device)[:, None] + cached
        pos_k = torch.arange(seqlen_k, device=q.device)[None, :]
        scores = scores.masked_fill(pos_k > pos_q, float("-inf"))

    attn = scores.softmax(dim=-1)
    out = torch.matmul(attn, v_f)  # [B, H, Sq, D]
    return out.permute(0, 2, 1, 3).to(q.dtype)


def decode_attention_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    """单 query decode。``q`` 为 ``[batch, 1, num_q_heads, head_dim]``。

    decode 只有一行 query 且它排在 context 末尾，因此 causal 掩码不掩掉任何列，
    这里显式用 ``causal=False``，而不是依赖调用方传对参数。
    """
    if q.shape[1] != 1:
        raise ValueError(f"decode 的 seqlen_q 必须为 1，收到 {q.shape[1]}")
    return dense_attention_ref(q, k, v, causal=False, scale=scale)


def varlen_attention_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    causal: bool = True,
    scale: float | None = None,
) -> torch.Tensor:
    """varlen（连续 K/V）attention，逐序列循环。

    Args:
        q: ``[total_q, num_q_heads, head_dim]``。
        k: ``[total_k, num_kv_heads, head_dim]``，每条序列是 cached+new 的全量。
        v: 与 ``k`` 同形。
        cu_seqlens_q: ``[num_seqs+1]`` 前缀和。
        cu_seqlens_k: ``[num_seqs+1]`` 前缀和；允许与 Q 长度不同。
        causal: 右下对齐因果掩码。
        scale: 默认 ``head_dim ** -0.5``。

    Returns:
        ``[total_q, num_q_heads, head_dim]``。
    """
    _, num_q_heads, head_dim = q.shape
    _, num_kv_heads, _ = k.shape
    if num_q_heads % num_kv_heads != 0:
        raise ValueError("num_q_heads 必须是 num_kv_heads 的整数倍")
    groups = num_q_heads // num_kv_heads
    scale_value = _default_scale(head_dim, scale)

    out = torch.zeros_like(q)
    cq = [int(x) for x in cu_seqlens_q.tolist()]
    ck = [int(x) for x in cu_seqlens_k.tolist()]
    if len(cq) != len(ck):
        raise ValueError("cu_seqlens_q 与 cu_seqlens_k 的序列数必须一致")

    for i in range(len(cq) - 1):
        sq = cq[i + 1] - cq[i]
        sk = ck[i + 1] - ck[i]
        if sq == 0:
            continue
        if sk == 0:
            # 没有任何 KV 可读：softmax 无定义，按 kernel 契约输出全零。
            out[cq[i] : cq[i + 1]] = 0
            continue

        q_i = q[cq[i] : cq[i + 1]].float()  # [sq, nq, d]
        k_i = _expand_kv(k[ck[i] : ck[i + 1]].float(), groups, dim=1)  # [sk, nq, d]
        v_i = _expand_kv(v[ck[i] : ck[i + 1]].float(), groups, dim=1)

        scores = torch.einsum("qhd,khd->hqk", q_i, k_i) * scale_value
        if causal:
            cached = sk - sq
            pos_q = torch.arange(sq, device=q.device)[:, None] + cached
            pos_k = torch.arange(sk, device=q.device)[None, :]
            scores = scores.masked_fill(pos_k > pos_q, float("-inf"))

        attn = scores.softmax(dim=-1)
        out[cq[i] : cq[i + 1]] = torch.einsum("hqk,khd->qhd", attn, v_i).to(q.dtype)
    return out


def gather_paged_kv(
    cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    scales: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """按 block table 显式 gather 分页 KV，展平成连续 varlen 布局。

    这是 paged 正确性判据的核心：用 Python 索引逐序列取物理块，与 kernel 的 tile 地址
    计算完全独立。block table 乱序时两者才可能分歧，而乱序正是要测的场景。

    Args:
        cache: ``[num_blocks, block_size, num_kv_heads, head_dim]``；int8 时必须给
            ``scales`` 与 ``out_dtype``。
        block_tables: ``[num_seqs, max_blocks]``，可含 ``-1`` padding（超出所需块数的
            部分不会被读取）。
        context_lens: ``[num_seqs]``，每条序列的有效 KV 长度。
        scales: int8 payload 对应的 ``[num_blocks, block_size, num_kv_heads]`` float32
            缩放页（scale-only 对称契约，无零点）。
        out_dtype: 量化路径的输出 dtype。缩放页是 FP32，模型 dtype 无法从它推出来。

    Returns:
        ``(packed, cu_seqlens)``：``packed`` 为 ``[total_k, num_kv_heads, head_dim]``，
        dtype 为 ``out_dtype``（量化路径）或 ``cache.dtype``；``cu_seqlens`` 为
        ``[num_seqs+1]`` int32。

    Raises:
        IndexError: block table 覆盖不到 ``context_lens``，或物理块号越界。
        ValueError: 给了 ``scales`` 却没给 ``out_dtype``。
    """
    if scales is not None and out_dtype is None:
        raise ValueError("量化 gather 必须显式给出 out_dtype（缩放页是 FP32）")
    num_blocks, block_size, num_kv_heads, head_dim = cache.shape
    lengths = [int(x) for x in context_lens.tolist()]
    if block_tables.shape[0] != len(lengths):
        raise ValueError("block_tables 的 batch 必须等于 context_lens 长度")

    chunks: list[torch.Tensor] = []
    cu = [0]
    for seq, length in enumerate(lengths):
        if length < 0:
            raise ValueError("context length 不得为负")
        needed = (length + block_size - 1) // block_size
        if needed > block_tables.shape[1]:
            raise IndexError("block table 不足以覆盖 context length")
        ids = block_tables[seq, :needed].to(device=cache.device, dtype=torch.long)
        if ids.numel() and (int(ids.min()) < 0 or int(ids.max()) >= num_blocks):
            raise IndexError("block table 包含越界 physical block")

        payload = cache[ids].reshape(-1, num_kv_heads, head_dim)[:length]
        if scales is not None:
            page = scales[ids].reshape(-1, num_kv_heads)[:length]
            payload = dequantize_symmetric_kv(payload, page, out_dtype)
        chunks.append(payload)
        cu.append(cu[-1] + length)

    dtype = out_dtype if scales is not None else cache.dtype
    if chunks:
        packed = torch.cat(chunks)
    else:
        packed = torch.empty((0, num_kv_heads, head_dim), dtype=dtype, device=cache.device)
    return packed, torch.tensor(cu, dtype=torch.int32, device=cache.device)


def dequantize_symmetric_kv(
    payload: torch.Tensor, scales: torch.Tensor, out_dtype: torch.dtype
) -> torch.Tensor:
    """``payload * scale``，per-token-per-KV-head scale-only 对称 8-bit。

    Args:
        payload: int8，最后一维是 head_dim。
        scales: ``payload.shape[:-1]`` float32 缩放页。
        out_dtype: 输出 dtype（模型 FP16/BF16）。

    Returns:
        ``out_dtype`` 的反量化结果。
    """
    if payload.dtype != torch.int8:
        raise TypeError(f"payload 必须为 signed int8（拒绝 uint8），实际 {payload.dtype}")
    expected = tuple(payload.shape[:-1])
    if tuple(scales.shape) != expected:
        raise ValueError(f"scales shape 必须为 {expected}，实际 {tuple(scales.shape)}")
    if scales.dtype != torch.float32:
        raise TypeError(f"scales 必须为 float32，实际 {scales.dtype}")
    return (payload.float() * scales.float().unsqueeze(-1)).to(out_dtype)


def paged_attention_ref(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    causal: bool = True,
    scale: float | None = None,
    k_scales: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    """paged prefill oracle：先 gather 成连续 K/V，再走 varlen 公式。

    ``k_scales``/``v_scales`` 给出时按对称 INT8 KV 反量化，用于 INT8 paged prefill 的对拍。
    """
    context_lens = (cu_seqlens_k[1:] - cu_seqlens_k[:-1]).to(torch.int64)
    keys, gathered_cu = gather_paged_kv(
        k_cache, block_tables, context_lens, k_scales, q.dtype
    )
    values, _ = gather_paged_kv(v_cache, block_tables, context_lens, v_scales, q.dtype)
    return varlen_attention_ref(q, keys, values, cu_seqlens_q, gathered_cu, causal=causal, scale=scale)


def paged_decode_attention_ref(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float | None = None,
    k_scales: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    """paged decode oracle。

    Args:
        q: ``[batch, num_q_heads, head_dim]``——引擎 decode 的原生形状（没有 ``S=1`` 维）。

    Returns:
        ``[batch, num_q_heads, head_dim]``。
    """
    if q.ndim != 3:
        raise ValueError(f"paged decode 的 q 必须是 [batch, heads, dim]，收到 {tuple(q.shape)}")
    if q.shape[0] != context_lens.numel():
        raise ValueError("q 的 batch 必须等于 context_lens 长度")

    keys, cu = gather_paged_kv(k_cache, block_tables, context_lens, k_scales, q.dtype)
    values, _ = gather_paged_kv(v_cache, block_tables, context_lens, v_scales, q.dtype)

    out = torch.zeros_like(q)
    for seq in range(q.shape[0]):
        start, end = int(cu[seq]), int(cu[seq + 1])
        if start == end:
            # context_len == 0：无 KV 可读，输出零（与 kernel 的 safe_l 兜底一致）。
            continue
        out[seq] = decode_attention_ref(
            q[seq : seq + 1].unsqueeze(1),
            keys[start:end].unsqueeze(0),
            values[start:end].unsqueeze(0),
            scale=scale,
        ).reshape(q.shape[1], q.shape[2])
    return out
