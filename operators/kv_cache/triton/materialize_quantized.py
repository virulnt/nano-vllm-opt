"""把分页 8-bit KV 物化为分页 FP16/BF16 KV 的 gather+反量化核。

用途只有一个：给融合 INT8/FP8 注意力核提供**公平的对照实现**（评测口径里的「乙档」）。
此前微基准的对照列是纯 PyTorch oracle，它把 torch 慢速注意力的开销一并算进去，
会系统性夸大融合核的收益。乙档只做「先反量化成 FP16、再调既有 FP16 分页核」这一件
事——这正是不写融合核时任何人都会写出的实现，也就是融合核真正要打败的对象。

不进推理主路径：本模块不接入 `build_kv_backend`，避免在主路径上留下逃生开关。

物化粒度：**按块表整表物化**，不做按块流式。流式物化会把峰值临时显存摊薄，
弱化乙档的显存劣势，偏离「独立反量化」的真实语义（见完善 spec 第五节）。
块表里的 -1 padding 与超出上下文的尾块也会被物化——这是朴素实现的真实代价，
其内容不参与注意力（FP16 核按 context_lens / cu_seqlens_k 掩码），只影响流量与显存。
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _dequant_paged_kv_kernel(
    k_src_ptr, v_src_ptr, ks_ptr, vs_ptr,
    k_dst_ptr, v_dst_ptr,
    block_table_ptr,
    HEAD_DIM: tl.constexpr,
    HD: tl.constexpr,            # num_kv_heads * head_dim（真实元素数）
    HD_PADDED: tl.constexpr,     # 向上取整到 2 的幂，供 arange
    NUM_KV_HEADS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    row = tl.program_id(0)
    t_block = tl.program_id(1)
    # -1 padding 归到物理块 0：其内容不参与注意力，只为让访存保持无分支。
    src_block = tl.load(block_table_ptr + row)
    src_block = tl.maximum(src_block, 0).to(tl.int64)

    t_off = t_block * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_off < BLOCK_SIZE
    e_off = tl.arange(0, HD_PADDED)
    e_mask = e_off < HD
    mask = t_mask[:, None] & e_mask[None, :]
    head = e_off // HEAD_DIM

    payload_off = (
        src_block * (BLOCK_SIZE * HD)
        + t_off[:, None].to(tl.int64) * HD
        + e_off[None, :]
    )
    scale_off = (
        src_block * (BLOCK_SIZE * NUM_KV_HEADS)
        + t_off[:, None].to(tl.int64) * NUM_KV_HEADS
        + head[None, :]
    )
    dst_off = (
        row.to(tl.int64) * (BLOCK_SIZE * HD)
        + t_off[:, None].to(tl.int64) * HD
        + e_off[None, :]
    )

    # K/V 两路手写展开（Triton 不对张量指针元组做静态循环展开）。
    # other=0.0 同时能表示 INT8/FP8 的无效位，乘任意缩放后仍为零。
    k_payload = tl.load(k_src_ptr + payload_off, mask=mask, other=0.0).to(tl.float32)
    k_scale = tl.load(ks_ptr + scale_off, mask=mask, other=0.0)
    k_out = k_payload * k_scale
    tl.store(k_dst_ptr + dst_off, k_out.to(k_dst_ptr.dtype.element_ty), mask=mask)

    v_payload = tl.load(v_src_ptr + payload_off, mask=mask, other=0.0).to(tl.float32)
    v_scale = tl.load(vs_ptr + scale_off, mask=mask, other=0.0)
    v_out = v_payload * v_scale
    tl.store(v_dst_ptr + dst_off, v_out.to(v_dst_ptr.dtype.element_ty), mask=mask)


def materialize_paged_quantized_kv(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    block_tables: torch.Tensor,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """把 block_tables 引用到的全部块物化为紧凑的 FP16 分页 KV。

    Args:
        k_cache/v_cache: ``(num_blocks, block_size, num_kv_heads, head_dim)`` signed int8
            或 FP8 E4M3FN。
        k_scales/v_scales: (num_blocks, block_size, num_kv_heads) float32 缩放页
        block_tables: (num_seqs, max_blocks) int32，-1 为 padding
        out_dtype: 输出精度。缩放页是 FP32，模型 dtype 无法从它推出来，必须显式给出

    Returns:
        (fp_k, fp_v, remapped_block_tables)：前两者形状为
        (num_seqs*max_blocks, block_size, num_kv_heads, head_dim)；
        重映射块表为 arange 的同形 int32，可直接喂给既有 FP16 分页核。
    """
    if k_cache.dtype != v_cache.dtype or k_cache.dtype not in (
        torch.int8,
        torch.float8_e4m3fn,
    ):
        raise TypeError("K/V payload 必须同为 signed torch.int8 或 torch.float8_e4m3fn")
    if k_cache.shape != v_cache.shape or k_cache.ndim != 4:
        raise ValueError("K/V payload 必须同 shape 且为 [blocks, block, heads, dim]")
    expected = tuple(k_cache.shape[:-1])
    if tuple(k_scales.shape) != expected or tuple(v_scales.shape) != expected:
        raise ValueError("K/V 缩放页 shape 必须等于 payload.shape[:-1]")
    if k_scales.dtype != torch.float32 or v_scales.dtype != torch.float32:
        raise TypeError("K/V 缩放页必须为 float32")
    if block_tables.dtype != torch.int32 or block_tables.ndim != 2:
        raise ValueError("block_tables 必须为二维 int32")
    tensors = (v_cache, k_scales, v_scales, block_tables)
    if not k_cache.is_cuda or any(t.device != k_cache.device for t in tensors):
        raise ValueError("全部输入必须位于同一 CUDA device")
    for tensor in (k_cache, v_cache, k_scales, v_scales):
        if not tensor.is_contiguous():
            raise ValueError("payload 与缩放页必须连续")

    _, block_size, num_kv_heads, head_dim = k_cache.shape
    if head_dim & (head_dim - 1):
        raise ValueError("head_dim 必须是 2 的幂")
    num_seqs, max_blocks = block_tables.shape
    num_rows = num_seqs * max_blocks
    fp_k = torch.empty(
        num_rows, block_size, num_kv_heads, head_dim,
        dtype=out_dtype, device=k_cache.device,
    )
    fp_v = torch.empty_like(fp_k)
    remapped = torch.arange(
        num_rows, dtype=torch.int32, device=k_cache.device
    ).reshape(num_seqs, max_blocks)
    if num_rows == 0:
        return fp_k, fp_v, remapped

    hd = num_kv_heads * head_dim
    block_t = min(8, block_size)
    _dequant_paged_kv_kernel[(num_rows, triton.cdiv(block_size, block_t))](
        k_cache, v_cache, k_scales, v_scales,
        fp_k, fp_v,
        block_tables.contiguous().reshape(-1),
        HEAD_DIM=head_dim,
        HD=hd,
        HD_PADDED=triton.next_power_of_2(hd),
        NUM_KV_HEADS=num_kv_heads,
        BLOCK_SIZE=block_size,
        BLOCK_T=block_t,
    )
    return fp_k, fp_v, remapped


def dequantized_bytes(
    num_rows: int, block_size: int, num_kv_heads: int, head_dim: int, itemsize: int
) -> int:
    """乙档一次物化的显存流量（读 8-bit payload + FP32 缩放页，写 FP16 KV）。

    ``itemsize`` 只作用于写出的 FP16/BF16 KV；缩放页固定 4 B/(token, head, K或V)，
    与模型 dtype 无关。
    """
    slots = 2 * num_rows * block_size * num_kv_heads      # 2 = K/V 两路
    read = slots * (head_dim + 4)
    write = slots * head_dim * itemsize
    return read + write
