"""fused INT8 paged prefill 与 PyTorch oracle 的数值测试。"""

import pytest
import torch

from operators.mini_flash_attention.triton.prefill import (
    _varlen_prefill_kernel,
    paged_prefill_quantized_triton,
)
from operators.kv_cache.pytorch import (
    paged_prefill_attention_int8_reference,
    quantize_symmetric_int8,
)

# 本文件每个用例都要真实 CUDA（Triton kernel / CUDA graph / 设备张量），
# 由根 conftest 的 gpu marker 钩子统一在无卡环境跳过。
pytestmark = pytest.mark.gpu


def _cumulative(lengths):
    """构造 [0, l0, l0+l1, ...] 前缀和。"""
    running = 0
    prefix = [0]
    for length in lengths:
        running += length
        prefix.append(running)
    return prefix


def _make_case(context_lens, query_lens, num_q_heads, num_kv_heads, head_dim, dtype,
                block_size=256):
    """构造分页 INT8 KV、block table 与 varlen q。

    context_lens 为每序列 cached+new 的全量长度，query_lens 仅新 token；
    cached_len = context_len - query_len，覆盖 fresh(=0) 与 prefix 命中(>0)。
    """
    assert len(context_lens) == len(query_lens)
    assert all(0 < q <= c for q, c in zip(query_lens, context_lens))
    max_blocks = max((c + block_size - 1) // block_size for c in context_lens)
    total_blocks = len(context_lens) * max_blocks + 5
    torch.manual_seed(sum(context_lens) + sum(query_lens) + head_dim)
    fp_k = torch.randn(
        total_blocks, block_size, num_kv_heads, head_dim, dtype=dtype, device="cuda"
    )
    fp_v = torch.randn_like(fp_k)
    k_cache, k_scales = quantize_symmetric_int8(fp_k)
    v_cache, v_scales = quantize_symmetric_int8(fp_v)
    permutation = torch.randperm(total_blocks, device="cuda", dtype=torch.int32)
    block_tables = (
        permutation[: len(context_lens) * max_blocks]
        .reshape(len(context_lens), max_blocks)
        .contiguous()
    )
    q = torch.randn(
        sum(query_lens), num_q_heads, head_dim, dtype=dtype, device="cuda"
    )
    cu_seqlens_q = torch.tensor(
        _cumulative(query_lens), dtype=torch.int32, device="cuda"
    )
    cu_seqlens_k = torch.tensor(
        _cumulative(context_lens), dtype=torch.int32, device="cuda"
    )
    max_seqlen_q = max(query_lens)
    return (
        q,
        k_cache,
        v_cache,
        k_scales,
        v_scales,
        block_tables,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    ("context_lens", "query_lens", "num_q_heads", "num_kv_heads", "head_dim"),
    [
        ([300], [300], 8, 8, 128),  # fresh 全量在页、跨块、MHA
        ([300], [60], 8, 2, 128),  # prefix 命中 cached=240、GQA
        ([255, 256, 257], [255, 256, 257], 8, 2, 64),  # 块边界、多序列 fresh
        ([513, 64], [200, 64], 16, 4, 128),  # 多序列混合 cached
        ([700], [1], 8, 2, 64),  # 单新 token 的 chunked 尾段
    ],
)
def test_paged_prefill_int8_matches_reference(
    dtype, context_lens, query_lens, num_q_heads, num_kv_heads, head_dim
):
    case = _make_case(
        context_lens, query_lens, num_q_heads, num_kv_heads, head_dim, dtype
    )
    q, kc, vc, ks, vs, block_tables, cu_q, cu_k, max_q = case
    expected = paged_prefill_attention_int8_reference(
        q, kc, vc, ks, vs, block_tables, cu_q, cu_k
    )

    actual = paged_prefill_quantized_triton(q, kc, vc, ks, vs, block_tables, cu_q, cu_k, max_q)

    error = (actual.float() - expected.float()).abs()
    tolerance = 8e-3 if dtype == torch.float16 else 4e-2
    assert error.max().item() < tolerance
    assert torch.isfinite(actual).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("cached_len", [1, 63, 64, 65, 127, 255, 256, 257])
def test_paged_prefill_int8_non_aligned_prefix_boundaries(dtype, cached_len):
    """prefix 长度落在 tile(BLOCK_N=64)/page(256) 边界内外时 causal 遮罩仍正确。

    绝对位置 causal：query_abs = cached_len + local，key 逻辑位置 = offs_n；
    非对齐 cached_len 最易在尾 tile 发生错误遮罩，专项覆盖。
    """
    query_len = 8
    context_len = cached_len + query_len
    case = _make_case([context_len], [query_len], 8, 2, 64, dtype)
    q, kc, vc, ks, vs, block_tables, cu_q, cu_k, max_q = case
    expected = paged_prefill_attention_int8_reference(
        q, kc, vc, ks, vs, block_tables, cu_q, cu_k
    )

    actual = paged_prefill_quantized_triton(q, kc, vc, ks, vs, block_tables, cu_q, cu_k, max_q)

    error = (actual.float() - expected.float()).abs()
    tolerance = 8e-3 if dtype == torch.float16 else 4e-2
    assert error.max().item() < tolerance
    assert torch.isfinite(actual).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("context_len", [1, 15, 16, 17, 33])
def test_paged_prefill_int8_block_size_16(dtype, context_len):
    """block_size=16（新默认值，见 config.py）下的 BN=16 tile 路径正确性。

    覆盖非整除边界：context_len 相对 block_size=16 分别是
    远小于一块 / 差 1 不满一块 / 恰好一块 / 差 1 跨块 / 恰好两块整。
    """
    query_len = context_len
    case = _make_case(
        [context_len], [query_len], 8, 2, 64, dtype, block_size=16
    )
    q, kc, vc, ks, vs, block_tables, cu_q, cu_k, max_q = case
    expected = paged_prefill_attention_int8_reference(
        q, kc, vc, ks, vs, block_tables, cu_q, cu_k
    )

    actual = paged_prefill_quantized_triton(q, kc, vc, ks, vs, block_tables, cu_q, cu_k, max_q)

    error = (actual.float() - expected.float()).abs()
    tolerance = 8e-3 if dtype == torch.float16 else 4e-2
    assert error.max().item() < tolerance
    assert torch.isfinite(actual).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_paged_prefill_fp8_reuses_quantized_read_path(dtype):
    """FP8 只换 payload pointer dtype，仍走既有 QUANT_KV tile 内反量化。"""
    from operators.kv_cache.pytorch import quantize_symmetric_fp8
    from operators.mini_flash_attention.pytorch import varlen_attention_ref

    block_size, context_len, num_kv_heads, head_dim = 16, 33, 2, 64
    num_blocks = 6
    torch.manual_seed(92)
    fp_k = torch.randn(
        num_blocks, block_size, num_kv_heads, head_dim, dtype=dtype, device="cuda"
    )
    fp_v = torch.randn_like(fp_k)
    k_cache, k_scales = quantize_symmetric_fp8(fp_k)
    v_cache, v_scales = quantize_symmetric_fp8(fp_v)
    block_tables = torch.tensor([[4, 1, 3]], dtype=torch.int32, device="cuda")
    q = torch.randn(context_len, 8, head_dim, dtype=dtype, device="cuda")
    cu = torch.tensor([0, context_len], dtype=torch.int32, device="cuda")
    blocks = block_tables[0].long()
    key = (k_cache[blocks].reshape(-1, num_kv_heads, head_dim)[:context_len].float()
           * k_scales[blocks].reshape(-1, num_kv_heads)[:context_len, :, None]).to(dtype)
    value = (v_cache[blocks].reshape(-1, num_kv_heads, head_dim)[:context_len].float()
             * v_scales[blocks].reshape(-1, num_kv_heads)[:context_len, :, None]).to(dtype)
    expected = varlen_attention_ref(q, key, value, cu, cu)

    actual = paged_prefill_quantized_triton(
        q, k_cache, v_cache, k_scales, v_scales, block_tables, cu, cu, context_len
    )

    tolerance = 1e-2 if dtype == torch.float16 else 5e-2
    assert (actual.float() - expected.float()).abs().max().item() < tolerance
    assert torch.isfinite(actual).all()


def test_paged_prefill_int8_is_cuda_graph_capturable():
    case = _make_case([300, 257], [80, 257], 8, 2, 64, torch.bfloat16)
    q, kc, vc, ks, vs, block_tables, cu_q, cu_k, max_q = case
    paged_prefill_quantized_triton(q, kc, vc, ks, vs, block_tables, cu_q, cu_k, max_q)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = paged_prefill_quantized_triton(
            q, kc, vc, ks, vs, block_tables, cu_q, cu_k, max_q
        )

    for seed in range(3):
        torch.manual_seed(seed)
        q.copy_(torch.randn_like(q))
        graph.replay()
        expected = paged_prefill_attention_int8_reference(
            q, kc, vc, ks, vs, block_tables, cu_q, cu_k
        )
        error = (output.float() - expected.float()).abs().max().item()
        assert error < 4e-2


# 溢出上限。当前配置（BM=64/warps=4）实测 head_dim=64 为 0、head_dim=128 为 8。
# 这个门禁拦的是**配置塌陷**而不是溢出本身：同一网格里 BM=64/warps=2 溢出 192、
# BM=128/warps=2 溢出 982，两者分别慢 2.3× 与 6.7×，而溢出 8 的当前配置反而是最快解。
# 故上限取 32——对实测值留 4 倍余量，同时远低于任何塌陷配置的量级。
MAX_INT8_PREFILL_SPILLS = 32


def test_paged_prefill_int8_register_pressure():
    """INT8 融合 prefill 的寄存器压力不得塌陷（评审 §3 性能门禁）。

    **这里刻意不用 `n_spills == 0`**。溢出为零曾被当作性能代理指标，实测下来它与
    速度反相关：溢出为零的 BM=64/warps=8 在 query_len≥128 时比 FP16 慢 1.4~1.9×，
    而溢出 8 的 BM=64/warps=4 全网格最差只有 1.25×。真正要拦的是溢出上百的塌陷配置，
    故门禁改为上限而非零，配置选优以实测延迟为准（见 triton_prefill 的配置注释）。

    清空编译缓存后只编译 INT8 变体再自省，避免与同进程其它测试编译的 FP16 变体
    混淆（两者同名不可按 name 区分）。
    """
    _varlen_prefill_kernel.device_caches.clear()
    for head_dim in (64, 128):
        case = _make_case([512], [128], 16, 8, head_dim, torch.float16)
        q, kc, vc, ks, vs, block_tables, cu_q, cu_k, max_q = case
        paged_prefill_quantized_triton(q, kc, vc, ks, vs, block_tables, cu_q, cu_k, max_q)

    max_spills = 0
    max_regs = 0
    for entry in _varlen_prefill_kernel.device_caches.values():
        cache = entry[0] if isinstance(entry, tuple) else entry
        for compiled in cache.values():
            max_spills = max(max_spills, compiled.n_spills)
            max_regs = max(max_regs, compiled.n_regs)
    assert max_spills <= MAX_INT8_PREFILL_SPILLS, (
        f"INT8 prefill 寄存器溢出塌陷 n_spills={max_spills} n_regs={max_regs}，"
        f"上限 {MAX_INT8_PREFILL_SPILLS}"
    )


def test_paged_prefill_int8_block_size_16_register_pressure():
    """block_size=16（BN=16, BM=128, w=4, s=2）tile 配置的寄存器压力不得塌陷。

    实测（RTX 4070 SUPER）：head_dim=64 时 n_spills=0/n_regs=215，
    head_dim=128 时 n_spills=8/n_regs=255——与 BN=64 时代的 BM=64/w=4 配置
    （head_dim=128 时 n_spills=8）同量级，沿用同一上限 32（同样是"拦配置塌陷
    不是拦溢出本身"，见 test_paged_prefill_int8_register_pressure 的门禁理由）。
    """
    _varlen_prefill_kernel.device_caches.clear()
    for head_dim in (64, 128):
        case = _make_case([512], [128], 16, 8, head_dim, torch.float16, block_size=16)
        q, kc, vc, ks, vs, block_tables, cu_q, cu_k, max_q = case
        paged_prefill_quantized_triton(q, kc, vc, ks, vs, block_tables, cu_q, cu_k, max_q)

    max_spills = 0
    max_regs = 0
    for entry in _varlen_prefill_kernel.device_caches.values():
        cache = entry[0] if isinstance(entry, tuple) else entry
        for compiled in cache.values():
            max_spills = max(max_spills, compiled.n_spills)
            max_regs = max(max_regs, compiled.n_regs)
    assert max_spills <= MAX_INT8_PREFILL_SPILLS, (
        f"block_size=16 INT8 prefill 寄存器溢出塌陷 n_spills={max_spills} "
        f"n_regs={max_regs}，上限 {MAX_INT8_PREFILL_SPILLS}"
    )


def test_paged_prefill_int8_rejects_mismatched_scale_layout():
    case = _make_case([256], [256], 8, 2, 64, torch.float16)
    q, kc, vc, ks, vs, block_tables, cu_q, cu_k, max_q = case

    with pytest.raises(ValueError, match="缩放页"):
        paged_prefill_quantized_triton(
            q, kc, vc, ks[..., :1], vs, block_tables, cu_q, cu_k, max_q
        )
    with pytest.raises(TypeError, match="缩放页"):
        paged_prefill_quantized_triton(
            q, kc, vc, ks.half(), vs, block_tables, cu_q, cu_k, max_q
        )


def test_paged_prefill_int8_rejects_unsigned_payload():
    """旧非对称契约的 uint8 payload 必须被拒绝，而不是按 int8 重新解释位模式。"""
    case = _make_case([256], [256], 8, 2, 64, torch.float16)
    q, kc, vc, ks, vs, block_tables, cu_q, cu_k, max_q = case

    with pytest.raises(TypeError, match="payload"):
        paged_prefill_quantized_triton(
            q, kc.view(torch.uint8), vc, ks, vs, block_tables, cu_q, cu_k, max_q
        )
