"""scale folding 的单核 paged INT8 decode A/B 基准。

``--check`` 只做数值门禁：对照核先逐元素反量化 K/V tile（unfolded），生产核把
per-token scale 折叠在 QK 点积之后与 PV 权重之中（folded）。两者数学等价，只容许
FP32 运算顺序造成的微小差异。正常模式只测量延迟，避免把 correctness 与性能统计混在
同一轮运行（`.claude/rules/benchmarks.md`）。

两核均固定 ``num_splits=1``，因此本基准只支持 spec §2.6 的 single-kernel decode
结论；split-K 的 folding 收益未覆盖，不能由此推断。

运行：
    uv run python -m benchmarks.kv_decode_folding_bench --check
    uv run python -m benchmarks.kv_decode_folding_bench \
        --output data/kv-decode-folding-ab.json
"""

from __future__ import annotations

import argparse

import torch
import triton
import triton.language as tl

from benchmarks.protocol import fingerprint_dataset, write_result_document
from operators._harness import print_manifest, time_op
from operators.kv_cache.pytorch import quantize_symmetric_int8
from operators.mini_flash_attention.triton.paged_decode_quantized import paged_decode_quantized

DEV = "cuda"
DTYPE = torch.float16
NUM_Q_HEADS, NUM_KV_HEADS, HEAD_DIM = 16, 8, 128
BLOCK_SIZE = 16
NUM_BLOCKS = 8192
DECODE_NUM_WARPS = 4
DEFAULT_BATCHES = (1, 4, 8)
DEFAULT_CONTEXTS = (1024, 2048, 4096, 8192)
# 与生产核对 PyTorch oracle 的 FP16 容差（8e-3）相比，unfolded/folded 应明显更近。
FOLDING_CHECK_REL_TOL = 1e-3


@triton.jit
def _paged_decode_int8_unfolded_kernel(
    q_ptr,                       # (batch, num_q_heads, head_dim) fp16
    k_cache_ptr,                 # (num_blocks, block_size, num_kv_heads, head_dim) int8
    v_cache_ptr,                 # 同 k_cache
    k_scales_ptr,                # payload.shape[:-1] fp32
    v_scales_ptr,                # 同 k_scales
    out_ptr,                     # 同 q
    block_table_ptr,             # (batch, max_blocks) int32
    context_lens_ptr,            # (batch,) int32
    stride_qb,
    stride_qh,
    stride_qd,
    stride_kb,
    stride_kn,
    stride_kh,
    stride_kd,
    stride_vb,
    stride_vn,
    stride_vh,
    stride_vd,
    stride_ksb,
    stride_ksn,
    stride_ksh,
    stride_vsb,
    stride_vsn,
    stride_vsh,
    stride_ob,
    stride_oh,
    stride_od,
    stride_btb,
    num_kv_heads,
    num_q_heads,
    softmax_scale,
    BLOCK_SIZE: tl.constexpr,  # 16，且 BLOCK_N 整除它以确保 tile 不跨物理页
    BLOCK_N: tl.constexpr,     # min(64, BLOCK_SIZE)
    HEAD_DIM: tl.constexpr,    # 2 的幂
):
    batch_idx = tl.program_id(0)
    q_head_idx = tl.program_id(1)
    kv_head_idx = q_head_idx * num_kv_heads // num_q_heads
    context_len = tl.load(context_lens_ptr + batch_idx)

    offsets_d = tl.arange(0, HEAD_DIM)
    q = tl.load(
        q_ptr + batch_idx * stride_qb + q_head_idx * stride_qh + offsets_d * stride_qd
    ).to(tl.float32)
    running_max = tl.full([1], -1e38, dtype=tl.float32)
    running_sum = tl.zeros([1], dtype=tl.float32)
    accumulator = tl.zeros([HEAD_DIM], dtype=tl.float32)
    table_base = block_table_ptr + batch_idx * stride_btb

    for block_start in range(0, context_len, BLOCK_N):
        physical_block = tl.load(table_base + block_start // BLOCK_SIZE).to(tl.int64)
        offsets_n = block_start + tl.arange(0, BLOCK_N)
        in_block_offsets = block_start % BLOCK_SIZE + tl.arange(0, BLOCK_N)
        mask_n = offsets_n < context_len

        key_ptrs = (
            k_cache_ptr
            + physical_block * stride_kb
            + in_block_offsets[:, None] * stride_kn
            + kv_head_idx * stride_kh
            + offsets_d[None, :] * stride_kd
        )
        key_scale_ptrs = (
            k_scales_ptr
            + physical_block * stride_ksb
            + in_block_offsets * stride_ksn
            + kv_head_idx * stride_ksh
        )
        # other=0.0：尾部无效行随后置为 -inf，不参与 softmax。
        key_scales = tl.load(key_scale_ptrs, mask=mask_n, other=0.0)
        key_block = tl.load(key_ptrs, mask=mask_n[:, None], other=0).to(tl.float32)

        # 对照路径：BN*D 次乘留在 QK 内；生产核改为 dot 后乘每行的 key_scale。
        key_deq = key_block * key_scales[:, None]  # (BLOCK_N, HEAD_DIM) fp32
        scores = tl.sum(q[None, :] * key_deq, axis=1) * softmax_scale
        scores = tl.where(mask_n, scores, -1e38)
        block_max = tl.max(scores[None, :], axis=1)
        new_max = tl.maximum(running_max, block_max)
        probabilities = tl.exp(scores - new_max)
        correction = tl.exp(running_max - new_max)
        new_sum = running_sum * correction + tl.sum(probabilities[None, :], axis=1)
        accumulator *= correction

        value_ptrs = (
            v_cache_ptr
            + physical_block * stride_vb
            + in_block_offsets[:, None] * stride_vn
            + kv_head_idx * stride_vh
            + offsets_d[None, :] * stride_vd
        )
        value_scale_ptrs = (
            v_scales_ptr
            + physical_block * stride_vsb
            + in_block_offsets * stride_vsn
            + kv_head_idx * stride_vsh
        )
        # other=0.0：无效行的概率权重等价于零，不污染 PV 累加。
        value_scales = tl.load(value_scale_ptrs, mask=mask_n, other=0.0)
        value_block = tl.load(value_ptrs, mask=mask_n[:, None], other=0).to(tl.float32)
        # 对照路径：BN*D 次乘留在 PV 内；生产核改为先缩放每行概率。
        value_deq = value_block * value_scales[:, None]  # (BLOCK_N, HEAD_DIM) fp32
        accumulator += tl.sum(probabilities[:, None] * value_deq, axis=0)
        running_max = new_max
        running_sum = new_sum

    safe_sum = tl.where(running_sum > 0.0, running_sum, 1.0)
    output = accumulator / safe_sum
    output_ptrs = (
        out_ptr + batch_idx * stride_ob + q_head_idx * stride_oh + offsets_d * stride_od
    )
    tl.store(output_ptrs, output.to(out_ptr.dtype.element_ty))


def paged_decode_int8_unfolded(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    """运行只改变 scale 位置的 unfolded 对照核。

    生产 wrapper 已覆盖完整输入校验；本函数只用于 benchmark，故在 launch 前检查
    影响控制核寻址与编译特化的最小约束，避免把生产校验成本误计入任一侧。
    """
    if k_cache.dtype != torch.int8 or v_cache.dtype != torch.int8:
        raise TypeError("folding 对照核只接受 signed torch.int8 payload")
    if k_scales.dtype != torch.float32 or v_scales.dtype != torch.float32:
        raise TypeError("folding 对照核要求 float32 缩放页")
    if k_cache.shape != v_cache.shape or k_cache.ndim != 4:
        raise ValueError("K/V payload 必须同 shape 且为四维")
    if tuple(k_scales.shape) != tuple(k_cache.shape[:-1]):
        raise ValueError("K 缩放页 shape 必须为 payload.shape[:-1]")
    if tuple(v_scales.shape) != tuple(v_cache.shape[:-1]):
        raise ValueError("V 缩放页 shape 必须为 payload.shape[:-1]")

    batch, num_q_heads, head_dim = q.shape
    _, block_size, num_kv_heads, _ = k_cache.shape
    if head_dim & (head_dim - 1):
        raise ValueError("head_dim 必须是 2 的幂")
    if block_size < 1 or block_size % min(64, block_size):
        raise ValueError("block_size 必须能被 decode tile 整除")
    if num_q_heads % num_kv_heads:
        raise ValueError("num_q_heads 必须是 num_kv_heads 的整数倍")
    if scale is None:
        scale = head_dim**-0.5

    output = torch.empty_like(q)
    _paged_decode_int8_unfolded_kernel[(batch, num_q_heads)](
        q,
        k_cache,
        v_cache,
        k_scales,
        v_scales,
        output,
        block_tables,
        context_lens,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        k_cache.stride(3),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        v_cache.stride(3),
        k_scales.stride(0),
        k_scales.stride(1),
        k_scales.stride(2),
        v_scales.stride(0),
        v_scales.stride(1),
        v_scales.stride(2),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        block_tables.stride(0),
        num_kv_heads,
        num_q_heads,
        scale,
        BLOCK_SIZE=block_size,
        BLOCK_N=min(64, block_size),
        HEAD_DIM=head_dim,
        num_warps=DECODE_NUM_WARPS,
    )
    return output


def _block_table(batch: int, context: int) -> torch.Tensor:
    max_blocks = (context + BLOCK_SIZE - 1) // BLOCK_SIZE
    table = torch.randperm(NUM_BLOCKS, device=DEV, dtype=torch.int32)[: batch * max_blocks]
    return table.reshape(batch, max_blocks).contiguous()


def _make_case(batch: int, context: int) -> tuple[torch.Tensor, ...]:
    """构造 folded/unfolded 共用的量化 KV 输入。"""
    block_tables = _block_table(batch, context)
    context_lens = torch.full((batch,), context, dtype=torch.int32, device=DEV)
    q = torch.randn(batch, NUM_Q_HEADS, HEAD_DIM, device=DEV, dtype=DTYPE)
    fp_k = torch.randn(
        NUM_BLOCKS, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM, device=DEV, dtype=DTYPE
    )
    fp_v = torch.randn_like(fp_k)
    k_cache, k_scales = quantize_symmetric_int8(fp_k)
    v_cache, v_scales = quantize_symmetric_int8(fp_v)
    return q, k_cache, v_cache, k_scales, v_scales, block_tables, context_lens


def _relative_error(got: torch.Tensor, expected: torch.Tensor) -> float:
    denominator = expected.float().abs().max().clamp_min(1e-6)
    return float((got.float() - expected.float()).abs().max() / denominator)


def run_check(batches: tuple[int, ...], contexts: tuple[int, ...]) -> int:
    """在整个 benchmark 网格上执行 folded/unfolded 数值门禁。"""
    print("--- folded / unfolded 数值一致性 ---")
    for batch in batches:
        for context in contexts:
            case = _make_case(batch, context)
            folded = paged_decode_quantized(*case, num_splits=1)
            unfolded = paged_decode_int8_unfolded(*case)
            error = _relative_error(unfolded, folded)
            status = "PASS" if error < FOLDING_CHECK_REL_TOL else "FAIL"
            print(
                f"  [{status}] batch={batch:<2d} context={context:<5d} "
                f"relative_error={error:.3e}"
            )
            if status == "FAIL":
                return 1
    return 0


def run_benchmark(
    batches: tuple[int, ...], contexts: tuple[int, ...], warmup: int, repeat: int
) -> list[dict]:
    """测量同一输入上 folded 与 unfolded 的稳态延迟。"""
    records = []
    print("--- folded / unfolded 单核延迟 ---")
    for batch in batches:
        for context in contexts:
            case = _make_case(batch, context)
            folded_fn = lambda: paged_decode_quantized(*case, num_splits=1)
            unfolded_fn = lambda: paged_decode_int8_unfolded(*case)
            # 先完成两个 JIT key 的编译；time_op 的 warmup 只稳定时钟和 cache。
            folded_fn()
            unfolded_fn()
            torch.cuda.synchronize()
            folded = time_op(folded_fn, warmup, repeat)
            unfolded = time_op(unfolded_fn, warmup, repeat)
            speedup = unfolded["median_ms"] / folded["median_ms"]
            print(
                f"  batch={batch:<2d} context={context:<5d} "
                f"folded={folded['median_ms']:.4f} ms "
                f"unfolded={unfolded['median_ms']:.4f} ms speedup={speedup:.2f}x"
            )
            records.append(
                {
                    "batch": batch,
                    "context": context,
                    "folded_median_ms": folded["median_ms"],
                    "folded_p90_ms": folded["p90_ms"],
                    "unfolded_median_ms": unfolded["median_ms"],
                    "unfolded_p90_ms": unfolded["p90_ms"],
                    "samples": int(folded["samples"]),
                    "folding_speedup": speedup,
                }
            )
    return records


def _parse_ints(value: str | None, defaults: tuple[int, ...]) -> tuple[int, ...]:
    if value is None:
        return defaults
    parsed = tuple(int(item) for item in value.split(","))
    if not parsed or any(item < 1 for item in parsed):
        raise ValueError("batch 与 context 均必须是正整数")
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="只执行数值门禁，不计时")
    parser.add_argument("--batches", help="逗号分隔 batch；默认 1,4,8")
    parser.add_argument("--contexts", help="逗号分隔 context；默认 1024,2048,4096,8192")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument("--output", help="按 benchmarks/protocol.py 写结果与 manifest")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        print("需要 CUDA 设备才能运行 folding A/B")
        return 2
    if args.check and args.output:
        parser.error("--check 只做 correctness，不能与 --output 的性能结果混用")
    if args.warmup < 0 or args.repeat < 1:
        parser.error("--warmup 必须 >= 0，--repeat 必须 >= 1")

    batches = _parse_ints(args.batches, DEFAULT_BATCHES)
    contexts = _parse_ints(args.contexts, DEFAULT_CONTEXTS)
    torch.manual_seed(0)
    if args.check:
        return run_check(batches, contexts)

    print_manifest("folding A/B: paged INT8 decode", args.warmup, args.repeat)
    print(
        f"  shape: nq={NUM_Q_HEADS} nkv={NUM_KV_HEADS} head_dim={HEAD_DIM} "
        f"block_size={BLOCK_SIZE} dtype={DTYPE} num_splits=1\n"
    )
    records = run_benchmark(batches, contexts, args.warmup, args.repeat)
    if args.output:
        config = {
            "benchmark": "kv_decode_folding_bench",
            "seed": 0,
            "batches": list(batches),
            "contexts": list(contexts),
            "block_size": BLOCK_SIZE,
            "num_q_heads": NUM_Q_HEADS,
            "num_kv_heads": NUM_KV_HEADS,
            "head_dim": HEAD_DIM,
            "dtype": str(DTYPE),
            "num_splits": 1,
            "folding_check_rel_tol": FOLDING_CHECK_REL_TOL,
        }
        fingerprint = fingerprint_dataset(
            {
                "seed": 0,
                "batch": batch,
                "context": context,
                "block_size": BLOCK_SIZE,
                "num_q_heads": NUM_Q_HEADS,
                "num_kv_heads": NUM_KV_HEADS,
                "head_dim": HEAD_DIM,
            }
            for batch in batches
            for context in contexts
        )
        result, manifest = write_result_document(
            args.output,
            {
                "benchmark": "kv_decode_folding_bench",
                "scope": "single-kernel decode only; split-K not covered",
                "records": records,
            },
            config=config,
            dataset_fingerprint=fingerprint,
            warmup=args.warmup,
            repeats=args.repeat,
        )
        print(f"结果已落盘: {result}\nmanifest: {manifest}")
    print("split-K 路径的 folding 收益未覆盖。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
