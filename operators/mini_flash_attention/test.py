#!/usr/bin/env python3
"""可直接运行的 attention 三-backend correctness 入口。
各 backend 直接对拍独立 FP32 oracle，使用相对误差容纳 FP16/BF16 累加顺序差异。"""

from __future__ import annotations

import sys
from pathlib import Path

# 直接跑本文件时，Python 会把脚本所在目录（operators/mini_flash_attention/）放在 sys.path[0]，
# 于是 `import triton` 会命中同级的 operators/mini_flash_attention/triton/ 包而不是真正的 Triton。
# 这里把 sys.path[0] 换成仓库根目录，既修掉遮蔽，也让 `operators.*` 可导入。
# 用 pytest 或 `python -m` 运行时 sys.path[0] 本来就不是脚本目录，赋值同样安全。
sys.path[0] = str(Path(__file__).resolve().parents[2])

import torch  # noqa: E402

from operators._harness import (  # noqa: E402
    Report,
    dtype_tag,
    make_arg_parser,
    relative_error,
    require_cuda,
    selected,
    try_load,
)
from operators.mini_flash_attention.pytorch import (  # noqa: E402
    dense_attention_ref,
    paged_attention_ref,
    paged_decode_attention_ref,
    varlen_attention_ref,
)
from operators.mini_flash_attention.triton import (  # noqa: E402
    paged_decode_quantized,
    paged_decode_triton,
    paged_prefill_quantized_triton,
    paged_prefill_triton,
    triton_decode_attention,
    varlen_prefill_triton,
)

DEV = "cuda"

# FP16 尾数 10 bit、BF16 只有 7 bit，同一个 online-softmax 累加链在 BF16 下的相对误差
# 天然大一个数量级；用同一个门限要么放过 FP16 的真实回归，要么误报 BF16。
TOL = {torch.float16: 3e-3, torch.bfloat16: 3e-2}
# INT8 KV 走的是"反量化后再算"，误差由 uint8 的 1/255 分辨率主导，与 FP 路径不可比。
TOL_INT8 = {torch.float16: 6e-2, torch.bfloat16: 8e-2}

# 覆盖 tile 边界（Triton BM/BN 是 64/128，CuTe kBlockM/kBlockN 是 64）与其 ±1。
BOUNDARY_LENS = [1, 15, 16, 17, 31, 32, 33, 63, 64, 65]


def _cu(lengths: list[int]) -> torch.Tensor:
    out = [0]
    for length in lengths:
        out.append(out[-1] + length)
    return torch.tensor(out, dtype=torch.int32, device=DEV)


def _shuffled_block_table(lengths: list[int], page: int, num_blocks: int) -> torch.Tensor:
    """乱序物理块表。

    顺序块表会让"整块 tile 连续读"这类寻址 bug 恰好给出正确结果——分页 attention 的
    correctness 必须在物理块乱序时验证，否则等于没测。
    """
    max_blocks = max((length + page - 1) // page for length in lengths)
    need = max_blocks * len(lengths)
    assert need <= num_blocks, "physical blocks 不够分配乱序块表"
    perm = torch.randperm(num_blocks, device=DEV)[:need].to(torch.int32)
    return perm.reshape(len(lengths), max_blocks).contiguous()


def _scatter_to_pages(
    packed: torch.Tensor, lengths: list[int], block_table: torch.Tensor, page: int, num_blocks: int
) -> torch.Tensor:
    """把连续 K/V 按块表写进分页 cache，与 gather oracle 互为逆操作。

    逐 token 的 Python 循环在 page=256、上下文上千 token 时会让整个测试慢到分钟级，
    所以这里按序列一次性算出扁平物理槽位再 scatter。
    """
    heads, dim = packed.shape[1], packed.shape[2]
    cache = torch.zeros(num_blocks, page, heads, dim, device=DEV, dtype=packed.dtype)
    flat = cache.view(-1, heads, dim)
    offset = 0
    for seq, length in enumerate(lengths):
        token = torch.arange(length, device=DEV)
        blocks = block_table[seq, token // page].to(torch.long)
        slots = blocks * page + (token % page)
        flat[slots] = packed[offset : offset + length]
        offset += length
    return cache


# --------------------------------------------------------------------------
# PyTorch oracle 自检
# --------------------------------------------------------------------------


def check_oracle_self_consistency(report: Report) -> None:
    """oracle 自身的交叉验证：dense 公式 vs SDPA，paged gather vs 连续 K/V。

    judge 本身出错时，后面所有 backend 对拍都会一起错向同一个方向，所以先钉住它。
    """
    with report.guard("pytorch oracle 自检"):
        torch.manual_seed(0)
        for causal in (False, True):
            q = torch.randn(2, 48, 8, 64, device=DEV, dtype=torch.float32)
            k = torch.randn(2, 48, 8, 64, device=DEV, dtype=torch.float32)
            v = torch.randn(2, 48, 8, 64, device=DEV, dtype=torch.float32)
            got = dense_attention_ref(q, k, v, causal=causal)
            sdpa = torch.nn.functional.scaled_dot_product_attention(
                q.permute(0, 2, 1, 3), k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3), is_causal=causal
            ).permute(0, 2, 1, 3)
            report.add(f"oracle dense vs SDPA causal={causal}", relative_error(got, sdpa), 1e-5)

        # paged gather 路径必须与把同一批 K/V 直接摆成连续布局的结果逐位一致。
        lengths = [37, 16]
        page, num_blocks = 16, 64
        k_packed = torch.randn(sum(lengths), 4, 64, device=DEV, dtype=torch.float16)
        v_packed = torch.randn(sum(lengths), 4, 64, device=DEV, dtype=torch.float16)
        bt = _shuffled_block_table(lengths, page, num_blocks)
        kc = _scatter_to_pages(k_packed, lengths, bt, page, num_blocks)
        vc = _scatter_to_pages(v_packed, lengths, bt, page, num_blocks)
        q = torch.randn(sum(lengths), 16, 64, device=DEV, dtype=torch.float16)
        cu = _cu(lengths)
        got = paged_attention_ref(q, kc, vc, bt, cu, cu, causal=True)
        exp = varlen_attention_ref(q, k_packed, v_packed, cu, cu, causal=True)
        report.add("oracle paged-gather vs 连续 K/V", relative_error(got, exp), 0.0)


# --------------------------------------------------------------------------
# --------------------------------------------------------------------------


def check_triton_dense_decode(report: Report) -> None:
    with report.guard("triton dense decode"):
        torch.manual_seed(1)
        for dtype in (torch.float16, torch.bfloat16):
            for heads, kv_heads, dim in ((8, 8, 64), (16, 4, 128)):
                for seq in (1, 33, 64, 2048):
                    q = torch.randn(2, 1, heads, dim, device=DEV, dtype=dtype)
                    k = torch.randn(2, seq, kv_heads, dim, device=DEV, dtype=dtype)
                    v = torch.randn(2, seq, kv_heads, dim, device=DEV, dtype=dtype)
                    got = triton_decode_attention(q, k, v)
                    exp = dense_attention_ref(q, k, v, causal=False)
                    report.add(
                        f"triton_decode_attention {dtype_tag(dtype)} h={heads}/{kv_heads} d={dim} s={seq}",
                        relative_error(got, exp),
                        TOL[dtype],
                    )
        # 自定义 scale 必须真的生效：用默认 scale 算出的参考值应当明显不同。
        q = torch.randn(1, 1, 8, 64, device=DEV, dtype=torch.float16)
        k = torch.randn(1, 40, 8, 64, device=DEV, dtype=torch.float16)
        v = torch.randn(1, 40, 8, 64, device=DEV, dtype=torch.float16)
        got = triton_decode_attention(q, k, v, scale=0.05)
        report.add(
            "triton_decode_attention 自定义 scale",
            relative_error(got, dense_attention_ref(q, k, v, scale=0.05)),
            TOL[torch.float16],
        )
        drift = relative_error(got, dense_attention_ref(q, k, v))
        report.add(
            "triton_decode_attention 自定义 scale 确实改变了输出",
            0.0 if drift > 1e-2 else 1.0,
            0.5,
            detail=f"与默认 scale 的相对差 {drift:.2e}",
        )


def check_triton_paged_decode(report: Report) -> None:
    with report.guard("triton paged decode（单核 / split-K）"):
        torch.manual_seed(2)
        num_blocks = 512
        for dtype in (torch.float16, torch.bfloat16):
            for page in (16, 32, 64, 256):
                lengths = [page * 2 + 3, 1, page]
                bt = _shuffled_block_table(lengths, page, num_blocks)
                k_packed = torch.randn(sum(lengths), 4, 128, device=DEV, dtype=dtype)
                v_packed = torch.randn(sum(lengths), 4, 128, device=DEV, dtype=dtype)
                kc = _scatter_to_pages(k_packed, lengths, bt, page, num_blocks)
                vc = _scatter_to_pages(v_packed, lengths, bt, page, num_blocks)
                q = torch.randn(len(lengths), 16, 128, device=DEV, dtype=dtype)
                ctx = torch.tensor(lengths, dtype=torch.int32, device=DEV)
                exp = paged_decode_attention_ref(q, kc, vc, bt, ctx)

                report.add(
                    f"paged_decode_triton {dtype_tag(dtype)} page={page}",
                    relative_error(paged_decode_triton(q, kc, vc, bt, ctx), exp),
                    TOL[dtype],
                )

        # context_len == 0：softmax 无定义，契约是输出全零而不是 NaN。
        page = 16
        lengths = [page, page]
        bt = _shuffled_block_table(lengths, page, num_blocks)
        kc = torch.randn(num_blocks, page, 4, 128, device=DEV, dtype=torch.float16)
        vc = torch.randn(num_blocks, page, 4, 128, device=DEV, dtype=torch.float16)
        q = torch.randn(2, 16, 128, device=DEV, dtype=torch.float16)
        ctx = torch.tensor([page, 0], dtype=torch.int32, device=DEV)
        out = paged_decode_triton(q, kc, vc, bt, ctx)
        report.add(
            "paged_decode_triton context_len=0 输出全零",
            float(out[1].abs().max()),
            0.0,
            detail="finite=" + str(bool(torch.isfinite(out).all())),
        )


def check_triton_prefill(report: Report) -> None:
    with report.guard("triton varlen / paged prefill"):
        torch.manual_seed(3)
        # 不等长 batch + 边界长度，Q/K 等长（fresh prefill）。
        for dtype in (torch.float16, torch.bfloat16):
            for dim in (64, 128):
                lengths = BOUNDARY_LENS + [512]
                cu = _cu(lengths)
                total = sum(lengths)
                q = torch.randn(total, 16, dim, device=DEV, dtype=dtype)
                k = torch.randn(total, 4, dim, device=DEV, dtype=dtype)
                v = torch.randn(total, 4, dim, device=DEV, dtype=dtype)
                got = varlen_prefill_triton(q, k, v, cu, cu, max(lengths))
                exp = varlen_attention_ref(q, k, v, cu, cu, causal=True)
                report.add(
                    f"varlen_prefill_triton {dtype_tag(dtype)} d={dim} 边界长度",
                    relative_error(got, exp),
                    TOL[dtype],
                )

        # fused-QKV 切片：k/v 的 token stride 不等于 heads*dim，曾经踩过用 K 的 stride
        # 去寻址 V 的 bug，等 stride 的构造数据测不出来。
        lengths = [33, 64, 7]
        cu = _cu(lengths)
        total = sum(lengths)
        qkv = torch.randn(total, 16 * 128 + 2 * 4 * 128, device=DEV, dtype=torch.float16)
        q = qkv[:, : 16 * 128].view(total, 16, 128)
        k = qkv[:, 16 * 128 : 16 * 128 + 4 * 128].view(total, 4, 128)
        v = qkv[:, 16 * 128 + 4 * 128 :].view(total, 4, 128)
        report.add(
            "varlen_prefill_triton fused-QKV 切片 stride",
            relative_error(
                varlen_prefill_triton(q, k, v, cu, cu, max(lengths)),
                varlen_attention_ref(q, k, v, cu, cu, causal=True),
            ),
            TOL[torch.float16],
        )

        # paged prefill：带 cached prefix，Q 短于 K，乱序块表。
        num_blocks = 512
        for dtype in (torch.float16, torch.bfloat16):
            for page in (16, 32, 64, 256):
                cached = [page * 2, 0, page]
                new = [17, 33, 1]
                k_lengths = [c + n for c, n in zip(cached, new)]
                bt = _shuffled_block_table(k_lengths, page, num_blocks)
                k_packed = torch.randn(sum(k_lengths), 4, 128, device=DEV, dtype=dtype)
                v_packed = torch.randn(sum(k_lengths), 4, 128, device=DEV, dtype=dtype)
                kc = _scatter_to_pages(k_packed, k_lengths, bt, page, num_blocks)
                vc = _scatter_to_pages(v_packed, k_lengths, bt, page, num_blocks)
                q = torch.randn(sum(new), 16, 128, device=DEV, dtype=dtype)
                cu_q, cu_k = _cu(new), _cu(k_lengths)
                got = paged_prefill_triton(q, kc, vc, bt, cu_q, cu_k, max(new))
                exp = paged_attention_ref(q, kc, vc, bt, cu_q, cu_k, causal=True)
                report.add(
                    f"paged_prefill_triton {dtype_tag(dtype)} page={page} cached-prefix",
                    relative_error(got, exp),
                    TOL[dtype],
                )


def check_triton_int8(report: Report) -> None:
    """int8 paged KV 的融合读取（scale-only 对称契约）。

    这条路径 CUDA backend 明确不支持，所以只在 Triton 与 oracle 之间对拍。
    """
    from operators.kv_cache.pytorch import quantize_symmetric_int8

    with report.guard("triton INT8 paged KV"):
        torch.manual_seed(4)
        num_blocks = 256
        page = 16
        dtype = torch.float16

        def build(payload_source: torch.Tensor, lengths: list[int]):
            bt = _shuffled_block_table(lengths, page, num_blocks)
            q8, qp = quantize_symmetric_int8(payload_source)
            kc = torch.zeros(num_blocks, page, 4, 128, device=DEV, dtype=torch.int8)
            vc = torch.zeros_like(kc)
            kq = torch.zeros(num_blocks, page, 4, device=DEV, dtype=torch.float32)
            vq = torch.zeros_like(kq)
            offset = 0
            for seq, length in enumerate(lengths):
                for token in range(length):
                    block, slot = int(bt[seq, token // page]), token % page
                    kc[block, slot] = q8[offset + token]
                    vc[block, slot] = q8[offset + token]
                    kq[block, slot] = qp[offset + token]
                    vq[block, slot] = qp[offset + token]
                offset += length
            return bt, kc, vc, kq, vq

        # 覆盖 spec 要求的量化边界：全零、常量、正负极值、outlier、极小动态范围。
        cases = {
            "random": lambda n: torch.randn(n, 4, 128, device=DEV, dtype=dtype),
            "all-zero": lambda n: torch.zeros(n, 4, 128, device=DEV, dtype=dtype),
            "constant": lambda n: torch.full((n, 4, 128), 0.7, device=DEV, dtype=dtype),
            "extreme": lambda n: torch.where(
                torch.rand(n, 4, 128, device=DEV) > 0.5,
                torch.full((n, 4, 128), 60000.0, device=DEV, dtype=dtype),
                torch.full((n, 4, 128), -60000.0, device=DEV, dtype=dtype),
            ),
            "tiny-scale": lambda n: torch.randn(n, 4, 128, device=DEV, dtype=dtype) * 1e-4,
        }
        for name, maker in cases.items():
            lengths = [page * 2 + 5, 1]
            source = maker(sum(lengths))
            bt, kc, vc, kq, vq = build(source, lengths)
            ctx = torch.tensor(lengths, dtype=torch.int32, device=DEV)
            q = torch.randn(len(lengths), 16, 128, device=DEV, dtype=dtype)

            exp = paged_decode_attention_ref(q, kc, vc, bt, ctx, k_scales=kq, v_scales=vq)
            report.add(
                f"paged_decode_quantized {name}",
                relative_error(paged_decode_quantized(q, kc, vc, kq, vq, bt, ctx), exp),
                TOL_INT8[dtype],
            )

            new = [7, 1]
            cu_q, cu_k = _cu(new), _cu(lengths)
            qp_in = torch.randn(sum(new), 16, 128, device=DEV, dtype=dtype)
            exp_p = paged_attention_ref(
                qp_in, kc, vc, bt, cu_q, cu_k, causal=True, k_scales=kq, v_scales=vq
            )
            report.add(
                f"paged_prefill_quantized_triton {name}",
                relative_error(
                    paged_prefill_quantized_triton(qp_in, kc, vc, kq, vq, bt, cu_q, cu_k, max(new)), exp_p
                ),
                TOL_INT8[dtype],
            )

        # unsigned uint8 payload 必须被拒绝，而不是按 int8 重新解释位模式悄悄算错。
        lengths = [page]
        bt, kc, vc, kq, vq = build(torch.randn(page, 4, 128, device=DEV, dtype=dtype), lengths)
        ctx = torch.tensor(lengths, dtype=torch.int32, device=DEV)
        q = torch.randn(1, 16, 128, device=DEV, dtype=dtype)
        rejected = False
        try:
            paged_decode_quantized(q, kc.view(torch.uint8), vc, kq, vq, bt, ctx)
        except (TypeError, ValueError, AssertionError):
            rejected = True
        report.add("paged_decode_quantized 拒绝 unsigned uint8 payload", 0.0 if rejected else 1.0, 0.5)


def check_triton_cuda_graph(report: Report) -> None:
    with report.guard("triton CUDA graph capture/replay"):
        torch.manual_seed(5)
        num_blocks, page = 128, 16
        kc = torch.randn(num_blocks, page, 4, 128, device=DEV, dtype=torch.float16)
        vc = torch.randn(num_blocks, page, 4, 128, device=DEV, dtype=torch.float16)
        lengths = [page * 2, page]
        bt = _shuffled_block_table(lengths, page, num_blocks)
        ctx = torch.tensor(lengths, dtype=torch.int32, device=DEV)
        q = torch.randn(2, 16, 128, device=DEV, dtype=torch.float16)

        eager = paged_decode_triton(q, kc, vc, bt, ctx)
        graph, static_out = _capture(lambda: paged_decode_triton(q, kc, vc, bt, ctx))
        graph.replay()
        torch.cuda.synchronize()
        report.add("paged_decode_triton graph replay", relative_error(static_out, eager), 0.0)


def _capture(fn):
    """warmup on side stream → capture，返回 (graph, 捕获时产出的输出张量)。"""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn()
    return graph, out


# --------------------------------------------------------------------------
# --------------------------------------------------------------------------


def check_cuda_backend(report: Report) -> None:
    from operators.mini_flash_attention.cuda import (
        flash_attn_func_cuda,
        flash_attn_varlen_func_cuda,
        flash_attn_with_kvcache_cuda,
    )

    with report.guard("cuda dense / varlen prefill"):
        torch.manual_seed(6)
        for dtype in (torch.float16, torch.bfloat16):
            for dim in (64, 128):
                for heads, kv_heads in ((8, 8), (16, 4)):
                    for causal in (False, True):
                        q = torch.randn(2, 96, heads, dim, device=DEV, dtype=dtype)
                        k = torch.randn(2, 96, kv_heads, dim, device=DEV, dtype=dtype)
                        v = torch.randn(2, 96, kv_heads, dim, device=DEV, dtype=dtype)
                        report.add(
                            f"flash_attn_func_cuda {dtype_tag(dtype)} d={dim} h={heads}/{kv_heads} causal={causal}",
                            relative_error(
                                flash_attn_func_cuda(q, k, v, causal),
                                dense_attention_ref(q, k, v, causal=causal),
                            ),
                            TOL[dtype],
                        )

        # 自定义 scale。
        q = torch.randn(1, 64, 8, 64, device=DEV, dtype=torch.float16)
        k = torch.randn(1, 64, 8, 64, device=DEV, dtype=torch.float16)
        v = torch.randn(1, 64, 8, 64, device=DEV, dtype=torch.float16)
        report.add(
            "flash_attn_func_cuda 自定义 scale",
            relative_error(
                flash_attn_func_cuda(q, k, v, False, 0.05), dense_attention_ref(q, k, v, scale=0.05)
            ),
            TOL[torch.float16],
        )

        # varlen，含 Q/K 不等长（cached prefix）。
        for dtype in (torch.float16, torch.bfloat16):
            lengths = BOUNDARY_LENS + [257]
            cu = _cu(lengths)
            total = sum(lengths)
            q = torch.randn(total, 16, 128, device=DEV, dtype=dtype)
            k = torch.randn(total, 4, 128, device=DEV, dtype=dtype)
            v = torch.randn(total, 4, 128, device=DEV, dtype=dtype)
            report.add(
                f"flash_attn_varlen_func_cuda {dtype_tag(dtype)} 边界长度",
                relative_error(
                    flash_attn_varlen_func_cuda(q, k, v, cu, cu, max(lengths), max(lengths), True),
                    varlen_attention_ref(q, k, v, cu, cu, causal=True),
                ),
                TOL[dtype],
            )

            new = [17, 33, 1]
            cached = [64, 0, 15]
            k_lengths = [c + n for c, n in zip(cached, new)]
            cu_q, cu_k = _cu(new), _cu(k_lengths)
            q = torch.randn(sum(new), 16, 128, device=DEV, dtype=dtype)
            k = torch.randn(sum(k_lengths), 4, 128, device=DEV, dtype=dtype)
            v = torch.randn(sum(k_lengths), 4, 128, device=DEV, dtype=dtype)
            report.add(
                f"flash_attn_varlen_func_cuda {dtype_tag(dtype)} Q/K 不等长",
                relative_error(
                    flash_attn_varlen_func_cuda(
                        q, k, v, cu_q, cu_k, max(new), max(k_lengths), True
                    ),
                    varlen_attention_ref(q, k, v, cu_q, cu_k, causal=True),
                ),
                TOL[dtype],
            )

    with report.guard("cuda paged prefill / decode"):
        torch.manual_seed(7)
        num_blocks = 512
        for dtype in (torch.float16, torch.bfloat16):
            for page in (16, 32, 64, 256):
                cached = [page * 2, 0, page]
                new = [17, 33, 1]
                k_lengths = [c + n for c, n in zip(cached, new)]
                bt = _shuffled_block_table(k_lengths, page, num_blocks)
                k_packed = torch.randn(sum(k_lengths), 4, 128, device=DEV, dtype=dtype)
                v_packed = torch.randn(sum(k_lengths), 4, 128, device=DEV, dtype=dtype)
                kc = _scatter_to_pages(k_packed, k_lengths, bt, page, num_blocks)
                vc = _scatter_to_pages(v_packed, k_lengths, bt, page, num_blocks)
                q = torch.randn(sum(new), 16, 128, device=DEV, dtype=dtype)
                cu_q, cu_k = _cu(new), _cu(k_lengths)
                report.add(
                    f"flash_attn_varlen_func_cuda paged {dtype_tag(dtype)} page={page} 乱序块表",
                    relative_error(
                        flash_attn_varlen_func_cuda(
                            q, kc, vc, cu_q, cu_k, max(new), max(k_lengths), True, None, bt
                        ),
                        paged_attention_ref(q, kc, vc, bt, cu_q, cu_k, causal=True),
                    ),
                    TOL[dtype],
                )

                lengths = [page * 2 + 3, 1, page]
                bt_d = _shuffled_block_table(lengths, page, num_blocks)
                k_packed = torch.randn(sum(lengths), 4, 128, device=DEV, dtype=dtype)
                v_packed = torch.randn(sum(lengths), 4, 128, device=DEV, dtype=dtype)
                kc = _scatter_to_pages(k_packed, lengths, bt_d, page, num_blocks)
                vc = _scatter_to_pages(v_packed, lengths, bt_d, page, num_blocks)
                qd = torch.randn(len(lengths), 16, 128, device=DEV, dtype=dtype)
                ctx = torch.tensor(lengths, dtype=torch.int32, device=DEV)
                exp = paged_decode_attention_ref(qd, kc, vc, bt_d, ctx)
                for splits in (1, 4, 0):
                    label = {0: "auto"}.get(splits, str(splits))
                    got = flash_attn_with_kvcache_cuda(
                        qd.unsqueeze(1), kc, vc, ctx, bt_d, False, None, splits
                    ).squeeze(1)
                    report.add(
                        f"flash_attn_with_kvcache_cuda {dtype_tag(dtype)} page={page} splits={label}",
                        relative_error(got, exp),
                        TOL[dtype],
                    )

        # context_len == 0 与 Triton 同契约：输出全零。
        page, num_blocks = 16, 128
        kc = torch.randn(num_blocks, page, 4, 128, device=DEV, dtype=torch.float16)
        vc = torch.randn(num_blocks, page, 4, 128, device=DEV, dtype=torch.float16)
        bt = _shuffled_block_table([page, page], page, num_blocks)
        q = torch.randn(2, 16, 128, device=DEV, dtype=torch.float16)
        ctx = torch.tensor([page, 0], dtype=torch.int32, device=DEV)
        for splits in (1, 4):
            out = flash_attn_with_kvcache_cuda(
                q.unsqueeze(1), kc, vc, ctx, bt, False, None, splits
            ).squeeze(1)
            report.add(
                f"flash_attn_with_kvcache_cuda context_len=0 输出全零 splits={splits}",
                float(out[1].abs().max()),
                0.0,
            )

        # seqlens_k=None 的契约是"用满整个 cache"：kernel 回退到 host 侧的标量 seqlen_k。
        # 曾经两条分支都无条件解引用这个可选指针，省略它会在设备端读空指针。
        qd = torch.randn(2, 1, 16, 128, device=DEV, dtype=torch.float16)
        dense_k = torch.randn(2, 64, 4, 128, device=DEV, dtype=torch.float16)
        dense_v = torch.randn_like(dense_k)
        dense_full = torch.tensor([64, 64], dtype=torch.int32, device=DEV)
        bt_full = _shuffled_block_table([page * 3, page * 3], page, num_blocks)
        paged_full = torch.tensor([page * 3, page * 3], dtype=torch.int32, device=DEV)
        for splits in (1, 4):
            for label, k, v, table, explicit in (
                ("dense", dense_k, dense_v, None, dense_full),
                ("paged", kc, vc, bt_full, paged_full),
            ):
                report.add(
                    f"flash_attn_with_kvcache_cuda seqlens_k=None {label} splits={splits}",
                    relative_error(
                        flash_attn_with_kvcache_cuda(qd, k, v, None, table, False, None, splits),
                        flash_attn_with_kvcache_cuda(qd, k, v, explicit, table, False, None, splits),
                    ),
                    0.0,
                )

    with report.guard("cuda 错误路径（必须报错而不是 fallback）"):
        page, num_blocks = 16, 64
        kc_u8 = torch.zeros(num_blocks, page, 4, 128, device=DEV, dtype=torch.uint8)
        q = torch.randn(2, 1, 16, 128, device=DEV, dtype=torch.float16)
        bt = _shuffled_block_table([page, page], page, num_blocks)
        ctx = torch.tensor([page, page], dtype=torch.int32, device=DEV)

        raised = False
        try:
            flash_attn_with_kvcache_cuda(q, kc_u8, kc_u8, ctx, bt, False, None, 1)
        except RuntimeError:
            raised = True
        report.add("uint8 KV 被显式拒绝（不 fallback 到 Triton）", 0.0 if raised else 1.0, 0.5)

        # head_dim 96 不在支持档位内，必须报错而不是近似成 64/128。
        raised = False
        try:
            bad = torch.randn(1, 32, 8, 96, device=DEV, dtype=torch.float16)
            flash_attn_func_cuda(bad, bad, bad, False)
        except RuntimeError:
            raised = True
        report.add("不支持的 head_dim 被显式拒绝", 0.0 if raised else 1.0, 0.5)

        # page_block_size 必须是 >=16 的 2 的幂：8 会让 tile 跨页。
        raised = False
        try:
            small = torch.randn(num_blocks, 8, 4, 128, device=DEV, dtype=torch.float16)
            flash_attn_with_kvcache_cuda(q, small, small, ctx, bt, False, None, 1)
        except RuntimeError:
            raised = True
        report.add("page_block_size < 16 被显式拒绝", 0.0 if raised else 1.0, 0.5)

    with report.guard("cuda CUDA graph capture/replay"):
        torch.manual_seed(8)
        num_blocks, page = 128, 16
        kc = torch.randn(num_blocks, page, 4, 128, device=DEV, dtype=torch.float16)
        vc = torch.randn(num_blocks, page, 4, 128, device=DEV, dtype=torch.float16)
        lengths = [page * 2, page]
        bt = _shuffled_block_table(lengths, page, num_blocks)
        ctx = torch.tensor(lengths, dtype=torch.int32, device=DEV)
        q = torch.randn(2, 1, 16, 128, device=DEV, dtype=torch.float16)

        call = lambda: flash_attn_with_kvcache_cuda(q, kc, vc, ctx, bt, False, None, 1)  # noqa: E731
        eager = call()
        graph, static_out = _capture(call)
        graph.replay()
        torch.cuda.synchronize()
        report.add("flash_attn_with_kvcache_cuda graph replay", relative_error(static_out, eager), 0.0)


# --------------------------------------------------------------------------
# 跨 backend 一致性
# --------------------------------------------------------------------------


def check_cross_backend(report: Report) -> None:
    """同一输入下 Triton 与 CUDA 的直接对比。

    两者各自与 oracle 对拍已经能发现错误，但门限是按"对 FP32 的相对误差"定的；这里额外
    确认它们彼此也在同一量级内，避免两个 backend 各自贴着门限往相反方向漂。
    """
    from operators.mini_flash_attention.cuda import flash_attn_varlen_func_cuda, flash_attn_with_kvcache_cuda

    with report.guard("triton ↔ cuda 直接对比"):
        torch.manual_seed(9)
        num_blocks, page = 512, 16
        lengths = [page * 3 + 5, 17]
        bt = _shuffled_block_table(lengths, page, num_blocks)
        k_packed = torch.randn(sum(lengths), 4, 128, device=DEV, dtype=torch.float16)
        v_packed = torch.randn(sum(lengths), 4, 128, device=DEV, dtype=torch.float16)
        kc = _scatter_to_pages(k_packed, lengths, bt, page, num_blocks)
        vc = _scatter_to_pages(v_packed, lengths, bt, page, num_blocks)

        q = torch.randn(len(lengths), 16, 128, device=DEV, dtype=torch.float16)
        ctx = torch.tensor(lengths, dtype=torch.int32, device=DEV)
        triton_out = paged_decode_triton(q, kc, vc, bt, ctx)
        cuda_out = flash_attn_with_kvcache_cuda(
            q.unsqueeze(1), kc, vc, ctx, bt, False, None, 1
        ).squeeze(1)
        report.add("paged decode: triton vs cuda", relative_error(cuda_out, triton_out), 2 * TOL[torch.float16])

        new = [11, 17]
        cu_q, cu_k = _cu(new), _cu(lengths)
        qp = torch.randn(sum(new), 16, 128, device=DEV, dtype=torch.float16)
        triton_out = paged_prefill_triton(qp, kc, vc, bt, cu_q, cu_k, max(new))
        cuda_out = flash_attn_varlen_func_cuda(
            qp, kc, vc, cu_q, cu_k, max(new), max(lengths), True, None, bt
        )
        report.add("paged prefill: triton vs cuda", relative_error(cuda_out, triton_out), 2 * TOL[torch.float16])


def main() -> int:
    parser = make_arg_parser("operators.mini_flash_attention 三 backend correctness")
    args = parser.parse_args()
    backends = selected(args)

    report = Report("operators.mini_flash_attention correctness")
    if not require_cuda(report):
        return report.summary(allow_skip=args.allow_skip)

    if "pytorch" in backends:
        check_oracle_self_consistency(report)

    if "triton" in backends:
        check_triton_dense_decode(report)
        check_triton_paged_decode(report)
        check_triton_prefill(report)
        check_triton_int8(report)
        check_triton_cuda_graph(report)

    if "cuda" in backends:
        from operators.mini_flash_attention.cuda import load_extension

        if try_load(report, load_extension, "operators.mini_flash_attention.cuda extension"):
            check_cuda_backend(report)
            if "triton" in backends:
                check_cross_backend(report)

    return report.summary(allow_skip=args.allow_skip)


if __name__ == "__main__":
    raise SystemExit(main())
