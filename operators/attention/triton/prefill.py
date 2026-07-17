"""连续、分页和量化分页 KV 的 varlen Triton prefill，共用以 ``PAGED``/``QUANT_KV`` 特化的 online-softmax kernel。
Causal mask 右下对齐：query 局部位置 ``i`` 只可见 ``j <= seqlen_k - seqlen_q + i``。"""
import torch
import triton
import triton.language as tl

# 此配置仅当 block_size >= 64 时使用：BN 必须整除物理页，保证 paged tile
# 不跨页；较小页走下方独立的 _SMALL 配置。
BLOCK_M = 128
BLOCK_N = 64
NUM_WARPS = 8
NUM_STAGES = 2

# INT8 prefill 的 tile 内含反量化临时值，寄存器约束不同于 FP16，故独立配置。
# BM、warps 与 stages 必须作为一组调整；换 warps 会改变 tl.dot 的归约顺序。BN 与
# FP16 共用，且只在 block_size >= 64 时使用。
INT8_BLOCK_M = 64
INT8_NUM_WARPS = 4
INT8_NUM_STAGES = 2

# block_size < 64 时 BN 直接取页大小；BN=64 的配置不能直接复用。
BLOCK_M_SMALL = 128
NUM_WARPS_SMALL = 4
NUM_STAGES_SMALL = 4
INT8_BLOCK_M_SMALL = 128
INT8_NUM_WARPS_SMALL = 4
INT8_NUM_STAGES_SMALL = 2


def _prefill_tile_config(block_size: int, int8: bool) -> tuple[int, int, int, int]:
    """按 KV cache block_size 选择 paged prefill 的 (BM, BN, num_warps, num_stages)。

    BN 必须整除 block_size，保证一个 tile 落在同一物理块内（_varlen_prefill_kernel
    的 PAGED 分支假设）。block_size >= 64 时复用原始 BN=64 网格搜索结果；更小的
    block_size（当前唯一取值 16）用 BN=block_size 的独立搜索结果，tile 形状变了，
    warps/stages 不能沿用 BN=64 的结论。
    """
    if block_size >= 64:
        bn = 64
        if int8:
            return INT8_BLOCK_M, bn, INT8_NUM_WARPS, INT8_NUM_STAGES
        return BLOCK_M, bn, NUM_WARPS, NUM_STAGES
    bn = block_size
    if int8:
        return INT8_BLOCK_M_SMALL, bn, INT8_NUM_WARPS_SMALL, INT8_NUM_STAGES_SMALL
    return BLOCK_M_SMALL, bn, NUM_WARPS_SMALL, NUM_STAGES_SMALL


@triton.jit
def _varlen_prefill_kernel(
    Q_ptr, K_ptr, V_ptr, Out_ptr,
    CuSeqlensQ_ptr, CuSeqlensK_ptr,
    BlockTable_ptr,
    # QUANT_KV=True 时 K/V payload 的 per-token-per-head float32 缩放页；否则占位
    KScale_ptr, VScale_ptr,
    # Q stride：(total_q, num_q_heads, head_dim)
    stride_qt, stride_qh, stride_qd,
    # K stride：PAGED=False → (total_k, num_kv_heads, head_dim)，stride_kb 传 0 且不使用
    stride_kb, stride_kn, stride_kh, stride_kd,
    stride_vb, stride_vn, stride_vh, stride_vd,
    # Out stride：与 Q 相同
    stride_ot, stride_oh, stride_od,
    # block table 行 stride: (num_seqs, max_blocks)，PAGED=False 传 0
    stride_btb,
    # 缩放页 strides: (num_blocks, block_size, num_kv_heads)，QUANT_KV=False 传 0
    stride_ksb, stride_ksn, stride_ksh,
    stride_vsb, stride_vsn, stride_vsh,
    num_kv_heads,
    num_q_heads,
    scale,
    BLOCK_SIZE: tl.constexpr,   # KV cache 物理块大小（PAGED=False 时不参与寻址）
    BM: tl.constexpr,
    BN: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGED: tl.constexpr,
    # True: 分页 8-bit payload + 缩放页，tile 内反量化（QUANT_KV ⟹ PAGED）。
    # payload dtype 由指针本身携带，INT8 与 FP8 走同一分支，不需要按档再分特化。
    QUANT_KV: tl.constexpr,
):
    """
    Grid: (cdiv(max_seqlen_q, BM), num_seqs, num_q_heads)
    每个 program 处理一个 (Q 块, 序列, Q 头)。
    PAGED 只改变 K/V 寻址：逻辑 key 位置经 block table 翻译到物理块；
    BN 整除 BLOCK_SIZE 且 start_n 按 BN 步进 => 每 tile 落在同一物理块，
    一次标量查表即可，加载仍是合并访存（与 _paged_decode_attn_kernel 同思路）。
    QUANT_KV=True 时借鉴 QServe 的 consumer-fused read：直接读分页 int8 KV，
    在 tile 内按 x * scale 反量化到 model dtype 后立刻参与 QK/PV，绝不物化完整
    FP16 KV；缩放页每 tile 一次查表，softmax/累加仍走 FP32。
    这里**不做 scale folding**：BM=128、BN=16、D=128 下折叠后的乘法数与 tile 内
    反量化打平，折叠只在 BM=1 的 decode 上是净收益。
    """
    block_m_idx = tl.program_id(0)
    seq_idx     = tl.program_id(1)
    q_head_idx  = tl.program_id(2)
    kv_head_idx = q_head_idx * num_kv_heads // num_q_heads

    q_start  = tl.load(CuSeqlensQ_ptr + seq_idx)
    seqlen_q = tl.load(CuSeqlensQ_ptr + seq_idx + 1) - q_start
    if block_m_idx * BM >= seqlen_q:    # 本序列没有这么多 Q 块（grid 按 max_seqlen_q 铺）
        return
    k_start  = tl.load(CuSeqlensK_ptr + seq_idx)
    seqlen_k = tl.load(CuSeqlensK_ptr + seq_idx + 1) - k_start
    cached_len = seqlen_k - seqlen_q    # prefix cache 命中长度，无缓存时为 0

    offs_m = block_m_idx * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, HEAD_DIM)
    mask_m = offs_m < seqlen_q

    q_ptrs = (Q_ptr + (q_start + offs_m[:, None]) * stride_qt
              + q_head_idx * stride_qh + offs_d[None, :] * stride_qd)
    q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)

    m_i = tl.full([BM], -1e38, dtype=tl.float32)
    l_i = tl.zeros([BM], dtype=tl.float32)
    acc = tl.zeros([BM, HEAD_DIM], dtype=tl.float32)

    bt_base = BlockTable_ptr + seq_idx * stride_btb

    # causal 上界：本 Q 块最后一行可见的 key 数，跳过对角线右侧的整 tile
    hi = tl.minimum(seqlen_k, cached_len + block_m_idx * BM + BM)
    for start_n in range(0, hi, BN):
        offs_n = start_n + tl.arange(0, BN)
        mask_n = offs_n < seqlen_k
        if PAGED:
            # 逻辑块号 → 物理块号（int64 防 phys_block * stride_kb 溢出 int32）
            phys_block = tl.load(bt_base + start_n // BLOCK_SIZE).to(tl.int64)
            in_block = start_n % BLOCK_SIZE + tl.arange(0, BN)
            k_row = phys_block * stride_kb + in_block * stride_kn
            v_row = phys_block * stride_vb + in_block * stride_vn
            if QUANT_KV:
                # 缩放页与 payload 共用 (phys_block, in_block, kv_head)，每 tile 一次查表。
                # other=0.0：尾块的 scale 只会乘到被 mask_n 屏蔽的列上，不进 softmax。
                ks_base = (KScale_ptr + phys_block * stride_ksb
                           + in_block * stride_ksn + kv_head_idx * stride_ksh)
                vs_base = (VScale_ptr + phys_block * stride_vsb
                           + in_block * stride_vsn + kv_head_idx * stride_vsh)
                k_scale = tl.load(ks_base, mask=mask_n, other=0.0)
                v_scale = tl.load(vs_base, mask=mask_n, other=0.0)
        else:
            # K/V 可能是 fused qkv 的切片视图（token stride 不同，如 RoPE 后的
            # 连续 K 配上仍为切片的 V），必须各用各的 stride 寻址
            k_row = (k_start + offs_n) * stride_kn
            v_row = (k_start + offs_n) * stride_vn

        k_ptrs = K_ptr + k_row[:, None] + kv_head_idx * stride_kh + offs_d[None, :] * stride_kd
        if QUANT_KV:
            # int8 tile 载入寄存器即反量化到 model dtype，不落完整 FP16 KV
            k_q8 = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0).to(tl.float32)
            k_blk = (k_q8 * k_scale[:, None]).to(Q_ptr.dtype.element_ty)
        else:
            k_blk = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)      # (BN, HEAD_DIM)

        qk = tl.dot(q, tl.trans(k_blk)) * scale                           # fp32 (BM, BN)
        visible = (cached_len + offs_m[:, None]) >= offs_n[None, :]
        qk = tl.where(visible & mask_n[None, :], qk, -1e38)

        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.exp(m_i - m_new)
        p     = tl.exp(qk - m_new[:, None])
        acc   = acc * alpha[:, None]

        v_ptrs = V_ptr + v_row[:, None] + kv_head_idx * stride_vh + offs_d[None, :] * stride_vd
        if QUANT_KV:
            v_q8 = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0).to(tl.float32)
            v_blk = (v_q8 * v_scale[:, None]).to(Q_ptr.dtype.element_ty)
        else:
            v_blk = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)
        acc += tl.dot(p.to(v_blk.dtype), v_blk)

        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new

    out = acc / l_i[:, None]
    o_ptrs = (Out_ptr + (q_start + offs_m[:, None]) * stride_ot
              + q_head_idx * stride_oh + offs_d[None, :] * stride_od)
    tl.store(o_ptrs, out.to(Out_ptr.dtype.element_ty), mask=mask_m[:, None])


def _check_prefill_args(q, num_kv_heads, cu_seqlens_q, cu_seqlens_k):
    _, num_q_heads, head_dim = q.shape
    assert head_dim & (head_dim - 1) == 0, f"head_dim 必须是 2 的幂，收到 {head_dim}"
    assert num_q_heads % num_kv_heads == 0, "num_q_heads 必须是 num_kv_heads 的整数倍"
    assert q.dtype in (torch.float16, torch.bfloat16), f"仅支持 fp16/bf16，收到 {q.dtype}"
    # kernel 按元素序读 CuSeqlensQ/K_ptr + seq_idx（不传 stride）：非连续视图会取到相邻
    # 元素，序列边界整体错位，输出没有任何运行期迹象地读到别的序列的 KV。
    for name, tensor in (("cu_seqlens_q", cu_seqlens_q), ("cu_seqlens_k", cu_seqlens_k)):
        assert tensor.dtype == torch.int32, f"{name} 必须为 int32，收到 {tensor.dtype}"
        assert tensor.ndim == 1 and tensor.stride(0) == 1, f"{name} 必须为连续一维 tensor"
    assert cu_seqlens_q.numel() == cu_seqlens_k.numel(), "cu_seqlens_q/k 长度必须一致"


def varlen_prefill_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    scale: float | None = None,
) -> torch.Tensor:
    """
    连续 K/V 的 varlen prefill（普通 prefill、warmup 路径）。

    Args:
        q:   (total_q, num_q_heads, head_dim)，fp16/bf16
        k/v: (total_k, num_kv_heads, head_dim)；无缓存时 total_k == total_q
        cu_seqlens_q / cu_seqlens_k: (num_seqs+1,) int32
        max_seqlen_q: batch 内最长 Q 长度（决定 grid，engine context 已有）
        scale: 默认 head_dim ** -0.5

    Returns:
        out: (total_q, num_q_heads, head_dim)，与 q 同 dtype
    """
    total_q, num_q_heads, head_dim = q.shape
    _, num_kv_heads, _ = k.shape
    _check_prefill_args(q, num_kv_heads, cu_seqlens_q, cu_seqlens_k)
    if scale is None:
        scale = head_dim ** -0.5

    num_seqs = cu_seqlens_q.numel() - 1
    out = torch.empty_like(q)
    # head_dim=256 时 BN=64/stages=2 需要 147456 B shared memory，超过 Ada
    # 每 block 的 101376 B 上限；缩小 N tile，而不是在运行期切换 attention backend。
    block_m = 64 if head_dim >= 256 else BLOCK_M
    block_n = 32 if head_dim >= 256 else BLOCK_N
    num_warps = 4 if head_dim >= 256 else NUM_WARPS
    grid = (triton.cdiv(max_seqlen_q, block_m), num_seqs, num_q_heads)

    _varlen_prefill_kernel[grid](
        q, k, v, out,
        cu_seqlens_q, cu_seqlens_k,
        cu_seqlens_q,    # 占位指针，PAGED=False 分支被编译期裁剪，不会读取
        cu_seqlens_q, cu_seqlens_q,   # 缩放页占位，QUANT_KV=False 分支被裁剪
        q.stride(0), q.stride(1), q.stride(2),
        0, k.stride(0), k.stride(1), k.stride(2),
        0, v.stride(0), v.stride(1), v.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        0,
        0, 0, 0, 0, 0, 0,             # 缩放页 strides 占位
        num_kv_heads, num_q_heads, scale,
        BLOCK_SIZE=256,
        BM=block_m, BN=block_n,
        HEAD_DIM=head_dim,
        PAGED=False,
        QUANT_KV=False,
        num_warps=num_warps, num_stages=NUM_STAGES,
    )
    return out


def paged_prefill_triton(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    scale: float | None = None,
) -> torch.Tensor:
    """
    prefix-cache 命中时的 prefill：K/V 全量（cached+new）已在分页 cache 中
    （store_kvcache 先把新 token 写入），经 block_table 寻址读取。

    Args:
        q:            (total_q, num_q_heads, head_dim)，仅新 token
        k_cache:      (num_blocks, block_size, num_kv_heads, head_dim)
        v_cache:      同上
        block_tables: (num_seqs, max_blocks) int32，-1 padding
        cu_seqlens_q: (num_seqs+1,) int32，新 token 前缀和
        cu_seqlens_k: (num_seqs+1,) int32，cached+new 全量前缀和
        max_seqlen_q: batch 内最长新 token 数
        scale:        默认 head_dim ** -0.5

    Returns:
        out: (total_q, num_q_heads, head_dim)，与 q 同 dtype
    """
    total_q, num_q_heads, head_dim = q.shape
    num_blocks, block_size, num_kv_heads, _ = k_cache.shape
    _check_prefill_args(q, num_kv_heads, cu_seqlens_q, cu_seqlens_k)
    assert block_tables.stride(1) == 1, "block_tables 需按行连续"
    bm, bn, num_warps, num_stages = _prefill_tile_config(block_size, int8=False)
    assert block_size % bn == 0, \
        f"block_size({block_size}) 必须是 BN({bn}) 的整数倍"
    if scale is None:
        scale = head_dim ** -0.5

    num_seqs = cu_seqlens_q.numel() - 1
    out  = torch.empty_like(q)
    grid = (triton.cdiv(max_seqlen_q, bm), num_seqs, num_q_heads)

    _varlen_prefill_kernel[grid](
        q, k_cache, v_cache, out,
        cu_seqlens_q, cu_seqlens_k,
        block_tables,
        block_tables, block_tables,   # 缩放页占位，QUANT_KV=False 分支被裁剪
        q.stride(0), q.stride(1), q.stride(2),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
        out.stride(0), out.stride(1), out.stride(2),
        block_tables.stride(0),
        0, 0, 0, 0, 0, 0,             # 缩放页 strides 占位
        num_kv_heads, num_q_heads, scale,
        BLOCK_SIZE=block_size,
        BM=bm, BN=bn,
        HEAD_DIM=head_dim,
        PAGED=True,
        QUANT_KV=False,
        num_warps=num_warps, num_stages=num_stages,
    )
    return out


def paged_prefill_quantized_triton(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    block_tables: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    scale: float | None = None,
) -> torch.Tensor:
    """分页 int8 KV 的融合 prefill（consumer-fused read）。

    借鉴 QServe：tile 内反量化 INT8 K/V 直接参与 QK/PV，不物化完整 FP16 KV。
    仅服务 prefix/chunked 命中（K/V 全量已量化写入分页 cache）；fresh prefill 由
    上层用 raw FP16 走 varlen_prefill_triton，无需本路径。

    Args:
        q:            (total_q, num_q_heads, head_dim)，fp16/bf16，仅新 token
        k_cache/v_cache: (num_blocks, block_size, num_kv_heads, head_dim) int8
        k_scales/v_scales: payload.shape[:-1] 的 float32 缩放页（scale-only 对称，无零点）
        block_tables: (num_seqs, max_blocks) int32，-1 padding
        cu_seqlens_q: (num_seqs+1,) int32，新 token 前缀和
        cu_seqlens_k: (num_seqs+1,) int32，cached+new 全量前缀和
        max_seqlen_q: batch 内最长新 token 数
        scale:        默认 head_dim ** -0.5

    Returns:
        out: (total_q, num_q_heads, head_dim)，与 q 同 dtype
    """
    total_q, num_q_heads, head_dim = q.shape
    num_blocks, block_size, num_kv_heads, _ = k_cache.shape
    _check_prefill_args(q, num_kv_heads, cu_seqlens_q, cu_seqlens_k)
    if k_cache.dtype != v_cache.dtype or k_cache.dtype not in (
        torch.int8,
        torch.float8_e4m3fn,
    ):
        raise TypeError("K/V payload 必须同为 signed torch.int8 或 torch.float8_e4m3fn")
    if k_cache.shape != v_cache.shape or k_cache.ndim != 4:
        raise ValueError("K/V payload 必须同 shape 且为四维")
    expected_scale_shape = tuple(k_cache.shape[:-1])
    if (tuple(k_scales.shape) != expected_scale_shape
            or tuple(v_scales.shape) != expected_scale_shape):
        raise ValueError("K/V 缩放页 shape 必须等于 payload.shape[:-1]")
    if k_scales.dtype != torch.float32 or v_scales.dtype != torch.float32:
        raise TypeError("K/V 缩放页必须为 float32")
    if (not k_cache.is_contiguous() or not v_cache.is_contiguous()
            or not k_scales.is_contiguous() or not v_scales.is_contiguous()):
        raise ValueError("K/V payload 与缩放页必须连续")
    assert block_tables.stride(1) == 1, "block_tables 需按行连续"
    bm, bn, num_warps, num_stages = _prefill_tile_config(block_size, int8=True)
    assert block_size % bn == 0, \
        f"block_size({block_size}) 必须是 BN({bn}) 的整数倍"
    if scale is None:
        scale = head_dim ** -0.5

    num_seqs = cu_seqlens_q.numel() - 1
    out  = torch.empty_like(q)
    grid = (triton.cdiv(max_seqlen_q, bm), num_seqs, num_q_heads)

    _varlen_prefill_kernel[grid](
        q, k_cache, v_cache, out,
        cu_seqlens_q, cu_seqlens_k,
        block_tables,
        k_scales, v_scales,
        q.stride(0), q.stride(1), q.stride(2),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
        out.stride(0), out.stride(1), out.stride(2),
        block_tables.stride(0),
        k_scales.stride(0), k_scales.stride(1), k_scales.stride(2),
        v_scales.stride(0), v_scales.stride(1), v_scales.stride(2),
        num_kv_heads, num_q_heads, scale,
        BLOCK_SIZE=block_size,
        BM=bm, BN=bn,
        HEAD_DIM=head_dim,
        PAGED=True,
        QUANT_KV=True,
        num_warps=num_warps, num_stages=num_stages,
    )
    return out
