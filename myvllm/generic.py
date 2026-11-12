"""通用 eager 路径。保留引擎的页表、活动槽与检查点布局，不依赖 CuTe。"""

from itertools import pairwise

import torch
import torch.nn.functional as F


def w8a8_linear(x, weight, weight_scale):
    xf = x.float()
    peak = torch.where(xf.isnan(), 0., xf.abs()).amax(dim=-1, keepdim=True)
    # 与 CuTe encode 相同：scale 与倒数分别舍入到 FP32；中点不能把乘倒数改成除法。
    scale = torch.where(peak > 0, peak / torch.full_like(peak, 448.), 1.)
    inv = scale.reciprocal()
    ratio = torch.where(inv.isinf(), xf / scale, xf * inv)
    aq = torch.where(xf.isinf(), xf, ratio).clamp(-448, 448).to(torch.float8_e4m3fn)
    return ((aq.float() @ weight.float().T) * scale * weight_scale).to(x.dtype)


def write_kv(storage, slots, k, v, *, unpadded=False):
    # eager runner 没有 graph padding；布尔索引会为确定输出长度而同步 CUDA。
    keep = slice(None) if unpadded else slots != -1
    idx = slots[keep].long()
    for src, cache, scales in ((k, storage.k_cache, storage.k_scale_cache), (v, storage.v_cache, storage.v_scale_cache)):
        rows = src[keep]
        dst = cache.flatten(0, 1)
        if scales is not None:
            x = rows.float()
            peak = x.abs().amax(-1)
            finite = peak.isfinite()
            scale = torch.where(finite, (peak / 448).clamp_min(1e-6), 1.)
            rows = torch.where(finite[..., None], x / scale[..., None], 0.).clamp(-448, 448).to(cache.dtype)
            scales.flatten(0, 1).index_copy_(0, idx, scale)
            # 把 FP8 当字节搬运，避免依赖 scatter 的 FP8 dtype 支持。
            dst, rows = dst.view(torch.uint8), rows.view(torch.uint8)
        dst.index_copy_(0, idx, rows)


def _gather_pages(cache, scales, pages, n, dtype):
    if scales is None:
        return cache.index_select(0, pages).flatten(0, 1)[:n]
    payload = cache.view(torch.uint8).index_select(0, pages).view(cache.dtype).flatten(0, 1)[:n]
    return (payload.float() * scales.index_select(0, pages).flatten(0, 1)[:n, :, None]).to(dtype)


def torch_attention(q, k, v, storage, meta, scale):
    batch = meta.generic_batch
    paged = meta.block_tables is not None
    out = []
    for seq, (lo, hi) in enumerate(pairwise(batch.cu_q)):
        if paged:
            n = batch.key_lengths[seq]
            size = storage.k_cache.size(1)
            pages = meta.block_tables[seq, : (n + size - 1) // size].long()

            keys = _gather_pages(storage.k_cache, storage.k_scale_cache, pages, n, q.dtype)
            vals = _gather_pages(storage.v_cache, storage.v_scale_cache, pages, n, q.dtype)
        else:
            keys, vals = k[lo:hi], v[lo:hi]
        # SDPA 的 is_causal 使用左上角对齐；缓存命中的短 query 必须右对齐。
        nq, nk = hi - lo, len(keys)
        repeat = q.size(1) // keys.size(1)
        keys = keys.repeat_interleave(repeat, 1).transpose(0, 1)[None]
        vals = vals.repeat_interleave(repeat, 1).transpose(0, 1)[None]
        # 带历史的多行 query 需要显式 mask。限制每次 score/mask 的 query 行数，
        # 即使该形状不能用融合 SDPA，也不生成整个 suffix × context 的矩阵。
        step = min(nq, 128) if nk != nq else nq
        for start in range(0, nq, step):
            stop = min(start + step, nq)
            end = nk - nq + stop
            causal = end == stop - start
            mask = None
            if not causal and stop - start > 1:
                positions = torch.arange(nk - nq + start, end, device=q.device)
                mask = torch.arange(end, device=q.device) <= positions[:, None]
            o = F.scaled_dot_product_attention(q[lo + start:lo + stop].transpose(0, 1)[None],
                                               keys[:, :, :end], vals[:, :, :end], attn_mask=mask,
                                               is_causal=causal, scale=scale)
            out.append(o.squeeze(0).transpose(0, 1))
    return torch.cat(out)


def delta_segment(q, k, v, g, beta, state):
    """Q/K 已归一化，state 为 [HV,V,K] FP32；调用方负责在持久化时舍入。"""
    copies = v.size(1) // k.size(1)
    q = q.float().repeat_interleave(copies, 1) * q.size(-1) ** -0.5
    k = k.float().repeat_interleave(copies, 1)
    output = torch.empty_like(v)
    for t in range(len(q)):
        state = state * g[t].exp()[:, None, None]
        delta = (v[t].float() - (state * k[t, :, None, :]).sum(-1)) * beta[t, :, None]
        state = state + delta[:, :, None] * k[t, :, None, :]
        output[t] = (state * q[t, :, None, :]).sum(-1)
    return output, state


def _fi_segment(q, k, v, g, beta, state):
    from operators.gdn.flashinfer import chunk_gated_delta_rule_flashinfer

    n = len(q)
    out, final = chunk_gated_delta_rule_flashinfer(
        *(t.contiguous().unsqueeze(0) for t in (q, k, v, g, beta)), state.unsqueeze(0),
        torch.tensor([0, n], dtype=torch.int32, device=q.device), query_lengths=(n,),
        use_qk_l2norm_in_kernel=False, use_cp=False,
    )
    return out[0], final[0]


def _normalize_qk(t, head_dim, prefill):
    x = t.unflatten(-1, (-1, head_dim)).float()
    x = x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)
    return x.to(t.dtype) if prefill else x


def generic_gdn(layer, qkvz, ba, context):
    x, z = layer._split_qkvz(qkvz)
    taps = layer.conv1d.weight.squeeze(1).float()
    lengths = context.query_lengths
    slots = context.generic_batch.state_slots
    if slots is None:  # fresh warmup 尚未分配活动池。
        slots = (None,) * len(lengths)
    exports = context.gdn_exports
    if exports is not None:
        layer._export_conv_states(x, exports)
    export_slots = exports.export_slot if exports is not None else ()
    b, a = ba.float().chunk(2, -1)
    g = -layer.A_log.float().exp() * F.softplus(a + layer.dt_bias.float())
    beta = b.sigmoid().to(ba.dtype).float()
    results = []
    start = chunk = 0
    for length, slot in zip(lengths, slots, strict=True):
        rows = x[start:start + length]
        history = (rows.new_zeros(taps.shape) if slot is None else layer.conv_state_cache[slot])
        joined = torch.cat((history.T, rows))
        windows = joined[1:].unfold(0, taps.size(1), 1)
        mixed = F.silu((windows.float() * taps).sum(-1).to(rows.dtype).float()).to(rows.dtype)
        if slot is not None:
            history.copy_(joined[-taps.size(1):].T)
        q, k, v = mixed.split((layer.key_dim, layer.key_dim, layer.value_dim), -1)
        q = _normalize_qk(q, layer.key_head_dim, context.is_prefill)
        k = _normalize_qk(k, layer.key_head_dim, context.is_prefill)
        v = v.reshape(length, layer.num_value_heads, layer.value_head_dim)
        state = (v.new_zeros((*v.shape[1:], k.size(-1)), dtype=torch.float32) if slot is None
                 else layer.recurrent_state_cache[slot].float())
        # 导出的语义是进入该块前的状态；只在导出点切段，不把活动态提前舍入。
        boundaries = [(pos, export_slots[chunk + pos // 64]) for pos in range(0, length, 64)
                      if export_slots and export_slots[chunk + pos // 64] >= 0]
        segment = _fi_segment if layer.generic_fi_gdn and context.is_prefill else delta_segment
        lo = 0
        for hi, target in [*boundaries, (length, -1)]:
            if hi > lo:
                out, state = segment(q[lo:hi], k[lo:hi], v[lo:hi], g[start+lo:start+hi], beta[start+lo:start+hi], state)
                results.append(out)
            if target >= 0:
                layer.checkpoint_recurrent_states[target].copy_(state)
            lo = hi
        if slot is not None:
            layer.recurrent_state_cache[slot].copy_(state)
        start += length
        chunk += (length + 63) // 64
    return layer._project_output(torch.cat(results), z)
