"""原生 CUDA 融合量化（INT8/FP8）paged decode 的数值测试（单核、split-K、归并）。

判据是 `operators.kv_cache.pytorch.paged_attention_int8_reference`（PyTorch/FP32
oracle）与既有 Triton 实现，三方对拍；oracle 与待测 CUDA kernel 完全独立实现，
不共享数据布局假设（`.claude/rules/kernels.md`）。

冻结工作点：payload=int8/E4M3FN、Q dtype=fp16/bf16、head_dim=128、num_q_heads=32、
num_kv_heads=8（GQA 4:1）、block_size=16。其余组合覆盖在“拒绝路径”用例里。
"""

import pytest
import torch

from operators.kv_cache.pytorch import (
    paged_attention_int8_reference,
    quantize_symmetric_int8,
    quantize_symmetric_fp8,
)
from operators.mini_flash_attention.pytorch import decode_attention_ref
from operators.mini_flash_attention.triton.paged_decode_quantized import (
    paged_decode_quantized as paged_decode_quantized_triton,
)

pytestmark = pytest.mark.gpu

NUM_Q_HEADS, NUM_KV_HEADS, HEAD_DIM, BLOCK_SIZE = 32, 8, 128, 16


def _cuda_kernel():
    from operators.mini_flash_attention.cuda.kernel import paged_decode_quantized_cuda

    return paged_decode_quantized_cuda


def _cuda_kernel_auto():
    from operators.mini_flash_attention.cuda.kernel import paged_decode_quantized_cuda_auto

    return paged_decode_quantized_cuda_auto


def _cuda_fp8_kernel():
    from operators.mini_flash_attention.cuda.kernel import paged_decode_quantized_fp8_cuda

    return paged_decode_quantized_fp8_cuda


def _cuda_fp8_kernel_auto():
    from operators.mini_flash_attention.cuda.kernel import paged_decode_quantized_fp8_cuda_auto

    return paged_decode_quantized_fp8_cuda_auto


def _make_case(
    lengths,
    dtype,
    block_size=BLOCK_SIZE,
    num_q_heads=NUM_Q_HEADS,
    num_kv_heads=NUM_KV_HEADS,
    head_dim=HEAD_DIM,
    seed=None,
    quantizer=quantize_symmetric_int8,
):
    """乱序物理块表：随机 permutation 保证块表非恒等映射（"乱序块表"验收要求）。"""
    max_blocks = max((length + block_size - 1) // block_size for length in lengths)
    total_blocks = len(lengths) * max_blocks + 5
    torch.manual_seed(seed if seed is not None else sum(lengths) + head_dim)
    fp_k = torch.randn(total_blocks, block_size, num_kv_heads, head_dim, dtype=dtype, device="cuda")
    fp_v = torch.randn_like(fp_k)
    k_cache, k_scales = quantizer(fp_k)
    v_cache, v_scales = quantizer(fp_v)
    permutation = torch.randperm(total_blocks, device="cuda", dtype=torch.int32)
    block_tables = permutation[: len(lengths) * max_blocks].reshape(len(lengths), max_blocks).contiguous()
    q = torch.randn(len(lengths), num_q_heads, head_dim, dtype=dtype, device="cuda")
    context_lens = torch.tensor(lengths, dtype=torch.int32, device="cuda")
    return q, k_cache, v_cache, k_scales, v_scales, block_tables, context_lens


CONTEXT_LENS = [1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 512, 2048, 4096, 8192]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cuda_fp8_decode_matches_fp32_oracle_on_scrambled_blocks(dtype):
    """FP8 consumer 直接读 payload/scale 页；oracle 由独立 PyTorch attention 计算。"""
    q, _, _, _, _, block_tables, context_lens = _make_case([17, 33], dtype, seed=313)
    blocks, block_size, heads, dim = 7, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM
    torch.manual_seed(314)
    fp_k = torch.randn(blocks, block_size, heads, dim, dtype=dtype, device="cuda")
    fp_v = torch.randn_like(fp_k)
    kc, ks = quantize_symmetric_fp8(fp_k)
    vc, vs = quantize_symmetric_fp8(fp_v)
    # 两行分别覆盖不同乱序物理块；上下文 17/33 需要 2/3 个逻辑 block。
    block_tables = torch.tensor([[5, 1, -1], [2, 6, 0]], dtype=torch.int32, device="cuda")
    expected_rows = []
    for row, length in enumerate(context_lens.cpu().tolist()):
        physical = block_tables[row, : (length + BLOCK_SIZE - 1) // BLOCK_SIZE].long()
        key = (
            kc[physical].reshape(-1, heads, dim)[:length].float() * ks[physical].reshape(-1, heads)[:length, :, None]
        ).to(dtype)
        value = (
            vc[physical].reshape(-1, heads, dim)[:length].float() * vs[physical].reshape(-1, heads)[:length, :, None]
        ).to(dtype)
        expected_rows.append(
            decode_attention_ref(q[row : row + 1].unsqueeze(1), key.unsqueeze(0), value.unsqueeze(0)).squeeze(1)
        )
    expected = torch.cat(expected_rows)
    actual = _cuda_fp8_kernel()(q, kc, vc, ks, vs, block_tables, context_lens)
    tolerance = 1.2e-2 if dtype == torch.float16 else 5e-2
    error = (actual.float() - expected.float()).abs().max().item()
    assert error < tolerance, f"cuda FP8 vs FP32 oracle: {error}"
    assert torch.isfinite(actual).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cuda_fp8_decode_splitk_matches_single_kernel_and_oracle(dtype):
    """FP8 split-K 保持 scale-page/block-table 语义，归并复用有限 -1e38 哨兵契约。"""
    q, _, _, _, _, _, _ = _make_case([17, 33], dtype, seed=421)
    blocks, block_size, heads, dim = 7, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM
    torch.manual_seed(422)
    fp_k = torch.randn(blocks, block_size, heads, dim, dtype=dtype, device="cuda")
    fp_v = torch.randn_like(fp_k)
    kc, ks = quantize_symmetric_fp8(fp_k)
    vc, vs = quantize_symmetric_fp8(fp_v)
    block_tables = torch.tensor([[5, 1, -1], [2, 6, 0]], dtype=torch.int32, device="cuda")
    context_lens = torch.tensor([17, 33], dtype=torch.int32, device="cuda")
    expected_rows = []
    for row, length in enumerate((17, 33)):
        physical = block_tables[row, : (length + BLOCK_SIZE - 1) // BLOCK_SIZE].long()
        key = (
            kc[physical].reshape(-1, heads, dim)[:length].float() * ks[physical].reshape(-1, heads)[:length, :, None]
        ).to(dtype)
        value = (
            vc[physical].reshape(-1, heads, dim)[:length].float() * vs[physical].reshape(-1, heads)[:length, :, None]
        ).to(dtype)
        expected_rows.append(
            decode_attention_ref(q[row : row + 1].unsqueeze(1), key.unsqueeze(0), value.unsqueeze(0)).squeeze(1)
        )
    expected = torch.cat(expected_rows)
    single = _cuda_fp8_kernel()(q, kc, vc, ks, vs, block_tables, context_lens)
    splitk = _cuda_fp8_kernel_auto()(q, kc, vc, ks, vs, block_tables, context_lens, max_context_len=33, num_splits=2)
    tolerance = 1.2e-2 if dtype == torch.float16 else 5e-2
    assert (splitk.float() - expected.float()).abs().max().item() < tolerance
    assert (splitk.float() - single.float()).abs().max().item() < tolerance
    assert torch.isfinite(splitk).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cuda_fp8_decode_long_context_matches_triton_single_and_splitk(dtype):
    """长上下文覆盖 native FP8 的单核循环、split 边界与有限 LSE 归并。"""
    case = _make_case([1, 512, 4097], dtype, seed=451, quantizer=quantize_symmetric_fp8)
    q, kc, vc, ks, vs, block_tables, context_lens = case
    kwargs = {"max_context_len": 4097, "num_splits": 2}
    expected_single = paged_decode_quantized_triton(
        q,
        kc,
        vc,
        ks,
        vs,
        block_tables,
        context_lens,
        max_context_len=4097,
        num_splits=1,
    )
    expected_split = paged_decode_quantized_triton(q, kc, vc, ks, vs, block_tables, context_lens, **kwargs)
    actual_single = _cuda_fp8_kernel()(q, kc, vc, ks, vs, block_tables, context_lens)
    actual_split = _cuda_fp8_kernel_auto()(q, kc, vc, ks, vs, block_tables, context_lens, **kwargs)

    tolerance = 1.2e-2 if dtype == torch.float16 else 5e-2
    assert (actual_single.float() - expected_single.float()).abs().max().item() < tolerance
    assert (actual_split.float() - expected_split.float()).abs().max().item() < tolerance
    assert torch.isfinite(actual_single).all()
    assert torch.isfinite(actual_split).all()


def test_cuda_fp8_decode_accepts_contiguous_unaligned_storage_view():
    """定长 memcpy widening 不得把 contiguity 错当成 4-byte 指针对齐。"""
    case = _make_case([65], torch.float16, seed=461, quantizer=quantize_symmetric_fp8)
    q, kc, vc, ks, vs, block_tables, context_lens = case
    raw_k = torch.empty(kc.numel() + 1, dtype=kc.dtype, device=kc.device)
    raw_v = torch.empty(vc.numel() + 1, dtype=vc.dtype, device=vc.device)
    unaligned_k = raw_k[1:].view_as(kc)
    unaligned_v = raw_v[1:].view_as(vc)
    unaligned_k.copy_(kc)
    unaligned_v.copy_(vc)
    assert unaligned_k.is_contiguous() and unaligned_k.data_ptr() % 4 == 1
    assert unaligned_v.is_contiguous() and unaligned_v.data_ptr() % 4 == 1

    expected = _cuda_fp8_kernel()(q, kc, vc, ks, vs, block_tables, context_lens)
    actual = _cuda_fp8_kernel()(q, unaligned_k, unaligned_v, ks, vs, block_tables, context_lens)

    assert torch.equal(actual, expected)


def test_cuda_fp8_auto_split_policy_is_bounded():
    from operators.mini_flash_attention.cuda.kernel import (
        _fp8_cuda_decode_num_splits,
    )

    assert _fp8_cuda_decode_num_splits(16) == 1
    assert _fp8_cuda_decode_num_splits(32) == 1
    assert _fp8_cuda_decode_num_splits(33) == 2
    assert _fp8_cuda_decode_num_splits(256) == 8
    assert _fp8_cuda_decode_num_splits(8192) == 8


def test_cuda_fp8_decode_splitk_is_cuda_graph_capturable():
    """FP8 split-K 分配与两阶段 launch 必须能被 graph capture/replay。"""
    dtype = torch.bfloat16
    q, _, _, _, _, _, _ = _make_case([17, 33], dtype, seed=431)
    torch.manual_seed(432)
    fp_k = torch.randn(7, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM, dtype=dtype, device="cuda")
    fp_v = torch.randn_like(fp_k)
    kc, ks = quantize_symmetric_fp8(fp_k)
    vc, vs = quantize_symmetric_fp8(fp_v)
    block_tables = torch.tensor([[5, 1, -1], [2, 6, 0]], dtype=torch.int32, device="cuda")
    context_lens = torch.tensor([17, 33], dtype=torch.int32, device="cuda")
    fn = _cuda_fp8_kernel_auto()
    kwargs = {"max_context_len": 33, "num_splits": 2}
    fn(q, kc, vc, ks, vs, block_tables, context_lens, **kwargs)  # build outside capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = fn(q, kc, vc, ks, vs, block_tables, context_lens, **kwargs)
    torch.manual_seed(433)
    q.copy_(torch.randn_like(q))
    graph.replay()
    expected = _cuda_fp8_kernel()(q, kc, vc, ks, vs, block_tables, context_lens)
    assert (output.float() - expected.float()).abs().max().item() < 5e-2


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("context_len", CONTEXT_LENS)
def test_cuda_decode_matches_fp32_oracle_and_triton(dtype, context_len):
    """§7 T9 验收矩阵：ctx∈{1,15,16,17,31,32,33,63,64,65,512,2K,4K,8K}，乱序块表。"""
    case = _make_case([context_len], dtype)
    q, kc, vc, ks, vs, block_tables, context_lens = case

    expected = paged_attention_int8_reference(q, kc, vc, ks, vs, block_tables, context_lens)
    triton_out = paged_decode_quantized_triton(q, kc, vc, ks, vs, block_tables, context_lens)
    cuda_out = _cuda_kernel()(q, kc, vc, ks, vs, block_tables, context_lens)

    tolerance = 8e-3 if dtype == torch.float16 else 4e-2
    cuda_vs_oracle = (cuda_out.float() - expected.float()).abs().max().item()
    cuda_vs_triton = (cuda_out.float() - triton_out.float()).abs().max().item()
    assert cuda_vs_oracle < tolerance, f"cuda vs FP32 oracle: {cuda_vs_oracle}"
    assert cuda_vs_triton < tolerance, f"cuda vs triton: {cuda_vs_triton}"
    assert torch.isfinite(cuda_out).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cuda_decode_multi_batch_mixed_lengths(dtype):
    """batch>1 且长度跨块边界混合，覆盖每个 CTA 独立处理不同 context_len 的路径。"""
    lengths = [1, 15, 16, 17, 63, 64, 65, 512, 2048]
    case = _make_case(lengths, dtype, seed=7)
    q, kc, vc, ks, vs, block_tables, context_lens = case

    expected = paged_attention_int8_reference(q, kc, vc, ks, vs, block_tables, context_lens)
    cuda_out = _cuda_kernel()(q, kc, vc, ks, vs, block_tables, context_lens)

    tolerance = 8e-3 if dtype == torch.float16 else 4e-2
    error = (cuda_out.float() - expected.float()).abs().max().item()
    assert error < tolerance
    assert torch.isfinite(cuda_out).all()


def test_cuda_decode_context_len_zero_outputs_zero():
    """全部 4 个 warp 皆空：与 Triton 版本"context_len=0 输出全零"的既有行为一致。"""
    case = _make_case([0], torch.float16)
    q, kc, vc, ks, vs, block_tables, context_lens = case

    actual = _cuda_kernel()(q, kc, vc, ks, vs, block_tables, context_lens)

    assert torch.equal(actual, torch.zeros_like(actual))


def test_cuda_decode_is_cuda_graph_capturable():
    """v1 目标之一：可被 CUDA graph 捕获（迁移 spec §3.6.3）。"""
    case = _make_case([257, 513, 1], torch.bfloat16, seed=11)
    q, kc, vc, ks, vs, block_tables, context_lens = case
    fn = _cuda_kernel()

    fn(q, kc, vc, ks, vs, block_tables, context_lens)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = fn(q, kc, vc, ks, vs, block_tables, context_lens)

    for seed in range(3):
        torch.manual_seed(seed)
        q.copy_(torch.randn_like(q))
        graph.replay()
        expected = paged_attention_int8_reference(q, kc, vc, ks, vs, block_tables, context_lens)
        error = (output.float() - expected.float()).abs().max().item()
        assert error < 4e-2


# ---------------------------------------------------------------------------
# T10（split-K）/ T11（LSE 归并）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("num_splits", [2, 4, 8])
@pytest.mark.parametrize("context_len", [512, 2048, 4096, 8192])
def test_cuda_decode_splitk_matches_oracle_and_single_kernel(dtype, num_splits, context_len):
    """§7 T10 验收：splits∈{2,4,8} 与单核路径、FP32 oracle 三方对拍。"""
    case = _make_case([context_len], dtype, seed=context_len + num_splits)
    q, kc, vc, ks, vs, block_tables, context_lens = case

    expected = paged_attention_int8_reference(q, kc, vc, ks, vs, block_tables, context_lens)
    single = _cuda_kernel()(q, kc, vc, ks, vs, block_tables, context_lens)
    splitk = _cuda_kernel_auto()(
        q,
        kc,
        vc,
        ks,
        vs,
        block_tables,
        context_lens,
        max_context_len=context_len,
        num_splits=num_splits,
    )

    tolerance = 8e-3 if dtype == torch.float16 else 4e-2
    assert (splitk.float() - expected.float()).abs().max().item() < tolerance
    assert (splitk.float() - single.float()).abs().max().item() < tolerance
    assert torch.isfinite(splitk).all()


def test_cuda_decode_auto_route_long_context_crossover():
    """长上下文交叉点成立：auto 路由在短 context 选单核，在长 context 选
    split-K（复用 backend-neutral 的 auto_quantized_decode_num_splits 启发式）。
    """
    from operators.mini_flash_attention.quantized_decode import (
        SPLIT_K_MIN_CONTEXT,
        auto_quantized_decode_num_splits,
    )

    short_ctx = SPLIT_K_MIN_CONTEXT - 1
    long_ctx = SPLIT_K_MIN_CONTEXT * 4
    assert auto_quantized_decode_num_splits(short_ctx, NUM_Q_HEADS, 1) == 1
    assert auto_quantized_decode_num_splits(long_ctx, NUM_Q_HEADS, 1) > 1

    for ctx in (short_ctx, long_ctx):
        case = _make_case([ctx], torch.float16, seed=ctx)
        q, kc, vc, ks, vs, block_tables, context_lens = case
        expected = paged_attention_int8_reference(q, kc, vc, ks, vs, block_tables, context_lens)
        actual = _cuda_kernel_auto()(q, kc, vc, ks, vs, block_tables, context_lens, max_context_len=ctx)
        error = (actual.float() - expected.float()).abs().max().item()
        assert error < 8e-3


def test_cuda_decode_splitk_multi_batch_mixed_lengths():
    """batch>1 且每行独立选 split 数覆盖范围（同一 kv_per_split，来自 max_context_len）。"""
    lengths = [1, 512, 4096, 8192]
    case = _make_case(lengths, torch.float16, seed=23)
    q, kc, vc, ks, vs, block_tables, context_lens = case

    expected = paged_attention_int8_reference(q, kc, vc, ks, vs, block_tables, context_lens)
    actual = _cuda_kernel_auto()(
        q,
        kc,
        vc,
        ks,
        vs,
        block_tables,
        context_lens,
        max_context_len=max(lengths),
        num_splits=4,
    )

    error = (actual.float() - expected.float()).abs().max().item()
    assert error < 8e-3
    assert torch.isfinite(actual).all()


def test_cuda_decode_splitk_is_cuda_graph_capturable():
    """split-K + 归并两阶段合起来也必须可被 CUDA graph 捕获。"""
    case = _make_case([4096, 8192], torch.bfloat16, seed=31)
    q, kc, vc, ks, vs, block_tables, context_lens = case
    fn = _cuda_kernel_auto()
    kwargs = {"max_context_len": 8192, "num_splits": 4}

    fn(q, kc, vc, ks, vs, block_tables, context_lens, **kwargs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = fn(q, kc, vc, ks, vs, block_tables, context_lens, **kwargs)

    for seed in range(3):
        torch.manual_seed(seed)
        q.copy_(torch.randn_like(q))
        graph.replay()
        expected = paged_attention_int8_reference(q, kc, vc, ks, vs, block_tables, context_lens)
        error = (output.float() - expected.float()).abs().max().item()
        assert error < 4e-2


def test_cuda_decode_auto_rejects_num_splits_without_max_context_len():
    """num_splits>1 但未提供 max_context_len：无法对齐 kv_per_split，显式拒绝。"""
    case = _make_case([512], torch.float16)
    q, kc, vc, ks, vs, block_tables, context_lens = case
    with pytest.raises(ValueError, match="max_context_len"):
        _cuda_kernel_auto()(q, kc, vc, ks, vs, block_tables, context_lens, num_splits=4)


def test_cuda_decode_merge_rejects_shape_mismatch():
    from operators.mini_flash_attention.cuda.kernel import load_extension

    ext = load_extension()
    partial_out = torch.zeros(2, 4, NUM_Q_HEADS, HEAD_DIM, dtype=torch.float16, device="cuda")
    bad_lse = torch.zeros(2, 3, NUM_Q_HEADS, dtype=torch.float32, device="cuda")
    with pytest.raises(RuntimeError, match="partial_lse"):
        ext.paged_decode_quantized_merge(partial_out, bad_lse)


def test_cuda_decode_rejects_unsupported_head_dim():
    case = _make_case([32], torch.float16, head_dim=64, num_kv_heads=8)
    q, kc, vc, ks, vs, block_tables, context_lens = case
    with pytest.raises(RuntimeError, match="head_dim"):
        _cuda_kernel()(q, kc, vc, ks, vs, block_tables, context_lens)


def test_cuda_decode_rejects_unsupported_block_size():
    case = _make_case([32], torch.float16, block_size=64)
    q, kc, vc, ks, vs, block_tables, context_lens = case
    with pytest.raises(RuntimeError, match="block_size"):
        _cuda_kernel()(q, kc, vc, ks, vs, block_tables, context_lens)


def test_cuda_decode_rejects_unsupported_num_q_heads():
    case = _make_case([32], torch.float16, num_q_heads=16)
    q, kc, vc, ks, vs, block_tables, context_lens = case
    with pytest.raises(RuntimeError, match="num_q_heads"):
        _cuda_kernel()(q, kc, vc, ks, vs, block_tables, context_lens)


def test_cuda_decode_generic_entry_accepts_fp8_payload():
    """通用 native 入口与显式 FP8 入口必须派发到同一 warp 协作实现。"""
    case = _make_case([32], torch.float16, seed=99, quantizer=quantize_symmetric_fp8)
    q, kc, vc, ks, vs, block_tables, context_lens = case

    generic = _cuda_kernel()(q, kc, vc, ks, vs, block_tables, context_lens)
    explicit = _cuda_fp8_kernel()(q, kc, vc, ks, vs, block_tables, context_lens)

    assert torch.equal(generic, explicit)


def test_cuda_decode_rejects_non_row_contiguous_block_table():
    case = _make_case([32], torch.float16)
    q, kc, vc, ks, vs, block_tables, context_lens = case
    padded = torch.empty(
        block_tables.shape[0],
        block_tables.shape[1] * 2,
        dtype=block_tables.dtype,
        device=block_tables.device,
    )
    padded[:, ::2] = block_tables
    strided_table = padded[:, ::2]
    assert strided_table.stride(1) == 2

    with pytest.raises(RuntimeError, match="row-contiguous"):
        _cuda_kernel()(q, kc, vc, ks, vs, strided_table, context_lens)


def test_cuda_decode_rejects_noncontiguous_payload():
    """非连续 payload 必须被拒绝：int32 向量化读取要求 4 字节对齐，contiguity 检查
    是纯 metadata 校验，在任何 kernel launch 之前发生，不会触发越界访存。

    构造非连续视图：多分配 8 个 head_dim 再切片到 128——切片后 stride(2)（即
    head 维步长）比实际 head_dim 大，storage 仍在界内，valid but non-contiguous。
    """
    case = _make_case([32], torch.float16)
    q, kc, vc, ks, vs, block_tables, context_lens = case
    padded = torch.zeros(kc.shape[0], kc.shape[1], kc.shape[2], HEAD_DIM + 8, dtype=torch.int8, device="cuda")
    padded[..., :HEAD_DIM] = kc
    non_contig = padded[..., :HEAD_DIM]
    assert not non_contig.is_contiguous()
    with pytest.raises(RuntimeError, match="contiguous"):
        _cuda_kernel()(q, non_contig, vc, ks, vs, block_tables, context_lens)
