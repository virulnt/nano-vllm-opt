"""Varlen prefill attention（Triton，单 kernel 双特化）。

- varlen_prefill_triton:       连续 varlen K/V（普通 prefill、warmup）
- paged_prefill_triton:        K/V 从分页 KV cache 经 block_table 读取（prefix cache 命中）
- reference_prefill_attention: PyTorch 参考实现，测试用

两个入口共用 _varlen_prefill_kernel，PAGED: tl.constexpr 编译期特化，
online softmax / GQA / causal mask 主体只写一份。
causal 语义与 flash_attn_varlen_func 一致：query 局部位置 i 的绝对位置是
cached_len + i（cached_len = seqlen_k - seqlen_q），只可见 key 位置 j <= cached_len + i。
"""
import torch
import triton
import triton.language as tl


# tile 尺寸：网格搜索（BM∈{32,64,128}×BN∈{32,64,128}×num_warps∈{2,4,8}×
# num_stages∈{2,3,4}，Qwen3-0.6B 形状 nq=16/nkv=8/hd=128）选出的最优组合，
# 较之前的 64×64/w4/s2 在各 batch/seqlen 下一致提速 35-40%；
# 仅当 kvcache_block_size >= 64 时使用（BN 整除 block_size，保证分页路径一个 tile
# 不跨物理页）。block_size < 64（新默认 16）走下方 _SMALL 配置，见 _prefill_tile_config。
BLOCK_M = 128
BLOCK_N = 64
NUM_WARPS = 8
NUM_STAGES = 2

# INT8 融合 prefill 的独立启动配置。tile 内反量化临时值抬高寄存器压力，沿用 FP16 的
# BM=128 在 head_dim=128 会 spill，故 BM 取 64。**warps 必须与 BM 一同调**：
# NUM_WARPS=8 是为 BM=128 搜出来的，BM 减半而 warps 不变会让每个 warp 只分到
# 8×BN 的 tile，这正是「预填充侧融合核比 FP16 慢 1.4~1.9×」的成因，与融合语义无关。
# 含 num_warps 的完整网格（BM∈{32,64,128} × warps∈{2,4,8} × stages∈{2,3,4}，
# 8 个 (ctx, query_len) 形状）按「相对甲档 FP16 的最差比值」选优：
#     BM=64 w=8 s=2（旧）: 最差 1.82×，逐格 1.42 1.30 1.62 1.41 0.90 1.82 1.46 1.70
#     BM=64 w=4 s=2（新）: 最差 1.25×，逐格 0.98 0.91 1.13 0.98 0.86 1.25 1.00 1.16
# 新配置 n_regs=255 / n_spills=8：溢出不为零但实测全面更快（同网格里溢出为零的最优
# 解 BM=32/w=4 最差 1.47×），故寄存器溢出是记录项而非门禁，
# 见 tests/kernels/test_paged_prefill_int8.py::test_paged_prefill_int8_register_pressure。
# 换 warps 会改变 tl.dot 的归约顺序，输出与旧配置有约 1 个 fp16 ULP 的差异。
# BN 与 FP16 共用，同样仅当 block_size >= 64 时使用。
INT8_BLOCK_M = 64
INT8_NUM_WARPS = 4
INT8_NUM_STAGES = 2

# block_size < 64（新默认 16）的 tile 配置：BN 直接取 block_size，上面为 BN=64 搜索的
# warps/stages 组合形状不同不能复用。网格搜索（BM∈{32,64,128}×num_warps∈{2,4,8}×
# num_stages∈{2,3,4}，BN=16 固定，Qwen3-4B 形状 nq=32/nkv=8/hd=128，
# 4 个 (num_seqs, ctx_len, query_len) 形状，见 benchmarks/prefill_tile_search.py，
# 实测数据见 results/prefill-tile-search-block16.md）：
#   FP16 最优 BM=128 w=4 s=4：4 形状总延迟 1.823ms，次优 BM=128 w=4 s=2/s=3 在噪声
#   范围内（1.85/1.86ms）；BM=128 w=2 反而比 w=4 慢 3 倍以上（tile 内循环步数
#   随 BN 变小而增加，warps 太少无法掩盖）。
#   INT8 最优 BM=128 w=4 s=2：4 形状总延迟 2.343ms，第二名 BM=64 w=2 s=4 为 2.864ms，
#   差距明显不是噪声；BN=64 时代的 INT8_BLOCK_M=64 在 BN=16 下不再是最优选择。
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
    # INT8=True 时 K/V payload 的 per-token-per-head [scale, zero] 页；否则占位
    KQ_ptr, VQ_ptr,
    # Q strides: (total_q, num_q_heads, head_dim)
    stride_qt, stride_qh, stride_qd,
    # K strides: PAGED=False → (total_k, num_kv_heads, head_dim)，stride_kb 传 0 不用
    #            PAGED=True  → cache (num_blocks, block_size, num_kv_heads, head_dim)
    stride_kb, stride_kn, stride_kh, stride_kd,
    stride_vb, stride_vn, stride_vh, stride_vd,
    # Out strides: 同 Q
    stride_ot, stride_oh, stride_od,
    # block table 行 stride: (num_seqs, max_blocks)，PAGED=False 传 0
    stride_btb,
    # qparams strides: (num_blocks, block_size, num_kv_heads, 2)，INT8=False 传 0
    stride_kqb, stride_kqn, stride_kqh, stride_kqp,
    stride_vqb, stride_vqn, stride_vqh, stride_vqp,
    # 运行时标量
    num_kv_heads,
    num_q_heads,
    scale,
    # 编译期常量
    BLOCK_SIZE: tl.constexpr,   # KV cache 物理块大小（PAGED=False 时不参与寻址）
    BM: tl.constexpr,
    BN: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGED: tl.constexpr,
    INT8: tl.constexpr,         # True: 分页 uint8 payload，tile 内反量化（INT8 ⟹ PAGED）
):
    """
    Grid: (cdiv(max_seqlen_q, BM), num_seqs, num_q_heads)
    每个 program 处理一个 (Q 块, 序列, Q 头)。
    PAGED 只改变 K/V 寻址：逻辑 key 位置经 block table 翻译到物理块；
    BN 整除 BLOCK_SIZE 且 start_n 按 BN 步进 => 每 tile 落在同一物理块，
    一次标量查表即可，加载仍是合并访存（与 _paged_decode_attn_kernel 同思路）。
    INT8=True 时借鉴 QServe 的 consumer-fused read：直接读分页 uint8 KV，
    在 tile 内按 (x - zero) * scale 反量化到 model dtype 后立刻参与 QK/PV，
    绝不物化完整 FP16 KV；scale/zero 每 tile 各一次查表，softmax/累加仍走 FP32。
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
            if INT8:
                # scale/zero 与 payload 共用 (phys_block, in_block, kv_head)，每 tile 一次查表
                kq_base = (KQ_ptr + phys_block * stride_kqb
                           + in_block * stride_kqn + kv_head_idx * stride_kqh)
                vq_base = (VQ_ptr + phys_block * stride_vqb
                           + in_block * stride_vqn + kv_head_idx * stride_vqh)
                k_scale = tl.load(kq_base, mask=mask_n, other=0.0).to(tl.float32)
                k_zero  = tl.load(kq_base + stride_kqp, mask=mask_n, other=0.0).to(tl.float32)
                v_scale = tl.load(vq_base, mask=mask_n, other=0.0).to(tl.float32)
                v_zero  = tl.load(vq_base + stride_vqp, mask=mask_n, other=0.0).to(tl.float32)
        else:
            # K/V 可能是 fused qkv 的切片视图（token stride 不同，如 RoPE 后的
            # 连续 K 配上仍为切片的 V），必须各用各的 stride 寻址
            k_row = (k_start + offs_n) * stride_kn
            v_row = (k_start + offs_n) * stride_vn

        k_ptrs = K_ptr + k_row[:, None] + kv_head_idx * stride_kh + offs_d[None, :] * stride_kd
        if INT8:
            # uint8 tile 载入寄存器即反量化到 model dtype，不落完整 FP16 KV
            k_u8 = tl.load(k_ptrs, mask=mask_n[:, None], other=0).to(tl.float32)
            k_blk = ((k_u8 - k_zero[:, None]) * k_scale[:, None]).to(Q_ptr.dtype.element_ty)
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
        if INT8:
            v_u8 = tl.load(v_ptrs, mask=mask_n[:, None], other=0).to(tl.float32)
            v_blk = ((v_u8 - v_zero[:, None]) * v_scale[:, None]).to(Q_ptr.dtype.element_ty)
        else:
            v_blk = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)
        acc += tl.dot(p.to(v_blk.dtype), v_blk)

        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new

    out = acc / l_i[:, None]
    o_ptrs = (Out_ptr + (q_start + offs_m[:, None]) * stride_ot
              + q_head_idx * stride_oh + offs_d[None, :] * stride_od)
    tl.store(o_ptrs, out.to(Out_ptr.dtype.element_ty), mask=mask_m[:, None])


def _check_prefill_args(q, num_kv_heads):
    _, num_q_heads, head_dim = q.shape
    assert head_dim & (head_dim - 1) == 0, f"head_dim 必须是 2 的幂，收到 {head_dim}"
    assert num_q_heads % num_kv_heads == 0, "num_q_heads 必须是 num_kv_heads 的整数倍"
    assert q.dtype in (torch.float16, torch.bfloat16), f"仅支持 fp16/bf16，收到 {q.dtype}"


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
    _check_prefill_args(q, num_kv_heads)
    if scale is None:
        scale = head_dim ** -0.5

    num_seqs = cu_seqlens_q.numel() - 1
    out  = torch.empty_like(q)
    grid = (triton.cdiv(max_seqlen_q, BLOCK_M), num_seqs, num_q_heads)

    _varlen_prefill_kernel[grid](
        q, k, v, out,
        cu_seqlens_q, cu_seqlens_k,
        cu_seqlens_q,    # 占位指针，PAGED=False 分支被编译期裁剪，不会读取
        cu_seqlens_q, cu_seqlens_q,   # KQ/VQ 占位，INT8=False 分支被裁剪
        q.stride(0), q.stride(1), q.stride(2),
        0, k.stride(0), k.stride(1), k.stride(2),
        0, v.stride(0), v.stride(1), v.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        0,
        0, 0, 0, 0, 0, 0, 0, 0,       # qparams strides 占位
        num_kv_heads, num_q_heads, scale,
        BLOCK_SIZE=256,
        BM=BLOCK_M, BN=BLOCK_N,
        HEAD_DIM=head_dim,
        PAGED=False,
        INT8=False,
        num_warps=NUM_WARPS, num_stages=NUM_STAGES,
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
    _check_prefill_args(q, num_kv_heads)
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
        block_tables, block_tables,   # KQ/VQ 占位，INT8=False 分支被裁剪
        q.stride(0), q.stride(1), q.stride(2),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
        out.stride(0), out.stride(1), out.stride(2),
        block_tables.stride(0),
        0, 0, 0, 0, 0, 0, 0, 0,       # qparams strides 占位
        num_kv_heads, num_q_heads, scale,
        BLOCK_SIZE=block_size,
        BM=bm, BN=bn,
        HEAD_DIM=head_dim,
        PAGED=True,
        INT8=False,
        num_warps=num_warps, num_stages=num_stages,
    )
    return out


def paged_prefill_int8_triton(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_qparams: torch.Tensor,
    v_qparams: torch.Tensor,
    block_tables: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    scale: float | None = None,
) -> torch.Tensor:
    """分页 uint8 KV 的融合 prefill（consumer-fused read）。

    借鉴 QServe：tile 内反量化 INT8 K/V 直接参与 QK/PV，不物化完整 FP16 KV。
    仅服务 prefix/chunked 命中（K/V 全量已量化写入分页 cache）；fresh prefill 由
    上层用 raw FP16 走 varlen_prefill_triton，无需本路径。

    Args:
        q:            (total_q, num_q_heads, head_dim)，fp16/bf16，仅新 token
        k_cache/v_cache: (num_blocks, block_size, num_kv_heads, head_dim) uint8
        k_qparams/v_qparams: payload.shape[:-1] + (2,)，末维 [scale, zero]，dtype 跟随 q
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
    _check_prefill_args(q, num_kv_heads)
    if k_cache.dtype != torch.uint8 or v_cache.dtype != torch.uint8:
        raise TypeError("K/V payload 必须为 torch.uint8，拒绝 signed torch.int8")
    if k_cache.shape != v_cache.shape or k_cache.ndim != 4:
        raise ValueError("K/V payload 必须同 shape 且为四维")
    expected_qparams_shape = tuple(k_cache.shape[:-1]) + (2,)
    if (tuple(k_qparams.shape) != expected_qparams_shape
            or tuple(v_qparams.shape) != expected_qparams_shape):
        raise ValueError("K/V qparams shape 必须等于 payload.shape[:-1] + (2,)")
    if k_qparams.dtype != q.dtype or v_qparams.dtype != q.dtype:
        raise TypeError("K/V qparams dtype 必须跟随 q")
    if (not k_cache.is_contiguous() or not v_cache.is_contiguous()
            or not k_qparams.is_contiguous() or not v_qparams.is_contiguous()):
        raise ValueError("K/V payload 与 qparams 必须连续")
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
        k_qparams, v_qparams,
        q.stride(0), q.stride(1), q.stride(2),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
        out.stride(0), out.stride(1), out.stride(2),
        block_tables.stride(0),
        k_qparams.stride(0), k_qparams.stride(1), k_qparams.stride(2), k_qparams.stride(3),
        v_qparams.stride(0), v_qparams.stride(1), v_qparams.stride(2), v_qparams.stride(3),
        num_kv_heads, num_q_heads, scale,
        BLOCK_SIZE=block_size,
        BM=bm, BN=bn,
        HEAD_DIM=head_dim,
        PAGED=True,
        INT8=True,
        num_warps=num_warps, num_stages=num_stages,
    )
    return out


def reference_prefill_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    """
    PyTorch 参考实现（fp32 计算），逐序列循环，仅测试用。

    Args:
        q:            (total_q, num_q_heads, head_dim)
        k/v:          (total_k, num_kv_heads, head_dim)，每序列为 cached+new 全量
        cu_seqlens_q: (num_seqs+1,) int32
        cu_seqlens_k: (num_seqs+1,) int32
        scale:        默认 head_dim ** -0.5

    Returns:
        out: (total_q, num_q_heads, head_dim)，与 q 同 dtype
    """
    _, num_q_heads, head_dim = q.shape
    _, num_kv_heads, _ = k.shape
    groups = num_q_heads // num_kv_heads
    if scale is None:
        scale = head_dim ** -0.5

    out = torch.empty_like(q)
    cq = cu_seqlens_q.tolist()
    ck = cu_seqlens_k.tolist()
    for i in range(len(cq) - 1):
        q_i = q[cq[i]:cq[i + 1]].float()                                   # (sq, nq, hd)
        k_i = k[ck[i]:ck[i + 1]].float().repeat_interleave(groups, dim=1)  # (sk, nq, hd)
        v_i = v[ck[i]:ck[i + 1]].float().repeat_interleave(groups, dim=1)
        sq, sk = q_i.shape[0], k_i.shape[0]
        cached = sk - sq

        scores = torch.einsum("qhd,khd->hqk", q_i, k_i) * scale            # (nq, sq, sk)
        pos_q = torch.arange(sq, device=q.device)[:, None] + cached
        pos_k = torch.arange(sk, device=q.device)[None, :]
        scores.masked_fill_(pos_k > pos_q, float("-inf"))
        attn = scores.softmax(dim=-1)
        out[cq[i]:cq[i + 1]] = torch.einsum("hqk,khd->qhd", attn, v_i).to(q.dtype)
    return out
