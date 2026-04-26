"""驱逐决策微基准的正确性单测（需 CUDA，不测耗时）。

回扫路径读量化后数值、融合路径读量化前数值，两者分数有量化噪声级差异；
在范数差距远大于量化噪声的构造数据上，排序结论必须一致。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="需要 CUDA"
)

L, BLOCKS, BS, H, D = 2, 4, 256, 2, 64


def _build_storage():
    from myvllm.kernels.store_kvcache_int8 import quantize_and_scatter_int8

    torch.manual_seed(0)
    payload = torch.zeros(
        (2, L, BLOCKS, BS, H, D), dtype=torch.uint8, device="cuda"
    )
    qparams = torch.zeros(
        (2, L, BLOCKS, BS, H, 2), dtype=torch.bfloat16, device="cuda"
    )
    score_sum = torch.zeros(BLOCKS, dtype=torch.float32, device="cuda")
    # 每块 V 的振幅显著不同（0.5/1/2/4 倍），K 同振幅 → 分数按块单调递增
    slots = torch.arange(BLOCKS * BS, dtype=torch.int32, device="cuda")
    key = torch.randn(BLOCKS * BS, H, D, dtype=torch.bfloat16, device="cuda")
    value = torch.randn_like(key)
    amps = torch.tensor([0.5, 1.0, 2.0, 4.0], device="cuda", dtype=torch.bfloat16)
    value *= amps.repeat_interleave(BS)[:, None, None]
    for layer in range(L):
        quantize_and_scatter_int8(
            key, value, slots,
            payload[0, layer], payload[1, layer],
            qparams[0, layer], qparams[1, layer],
            score_sum=score_sum,
        )
    return payload, qparams, score_sum


def test_rescan_and_fused_scores_rank_identically():
    from benchmarks.eviction_overhead import rescan_block_scores

    payload, qparams, score_sum = _build_storage()
    candidates = torch.arange(BLOCKS, dtype=torch.int64, device="cuda")

    rescan = rescan_block_scores(payload, qparams, candidates)

    assert torch.isfinite(rescan).all()
    # 排序一致（构造的振幅差距远大于量化噪声）
    assert torch.equal(rescan.argsort().cpu(), score_sum.argsort().cpu())
    # 数值也应接近：量化噪声在百分位级
    torch.testing.assert_close(
        rescan, score_sum, rtol=0.05, atol=0.0
    )


def test_rescan_bytes_matches_kv_layout_formula():
    from benchmarks.eviction_overhead import rescan_bytes

    # 与 kv_block_bytes 的 payload+qparams 口径一致（不含旁挂分数本身）
    slots = 2 * L * BS * H
    per_block = slots * D + slots * 2 * 2
    assert rescan_bytes(L, BS, H, D, 3) == 3 * per_block
