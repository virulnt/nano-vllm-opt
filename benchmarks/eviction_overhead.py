"""驱逐决策开销微基准：写入时融合累加 vs 驱逐时反量化回扫整页。

对照两种获得块分数的方式（spec 4.1：「融合统计」不单列质量行，只测决策开销）：

- **fused**：分数已由融合写入核在量化前旁挂累加（写入时零额外显存读），
  决策只需对 score_sum 做一次候选 gather + argsort + 拷回；
- **rescan**：假设没有旁挂统计，决策时必须把候选块的 INT8 payload 与
  缩放页全层读回、反量化、逐 token-head 求范数比再聚合。

两者语义近似（rescan 用的是量化后数值，排序键有量化噪声），差异是
实现开销而非算法：单次驱逐延迟与额外显存读字节数是本表的两列。

运行：
    .venv/bin/python -m benchmarks.eviction_overhead
"""
import argparse
import json
import sys
import time

import torch

from operators.kv_cache.triton.store_int8 import SCORE_EPS


def rescan_block_scores(
    payload: torch.Tensor,
    scale_cache: torch.Tensor,
    candidate_blocks: torch.Tensor,
) -> torch.Tensor:
    """反量化回扫：从 INT8 payload 重建候选块分数（跨层、跨头、跨 token 总和）。

    payload: [2, L, blocks, block_size, H, D] int8；scale_cache 为同前缀的 FP32。
    返回 float32[len(candidate_blocks)]。
    """
    quantized = payload[:, :, candidate_blocks].float()  # [2, L, C, B, H, D]
    scale = scale_cache[:, :, candidate_blocks].unsqueeze(-1)
    restored = quantized * scale
    norms = restored.norm(dim=-1)  # [2, L, C, B, H]
    ratio = norms[1] / (norms[0] + SCORE_EPS)  # V 范数 / K 范数
    return ratio.sum(dim=(0, 2, 3))  # 聚合层、token、head → [C]


def fused_decision(score_sum: torch.Tensor, candidate_blocks: torch.Tensor) -> int:
    """旁挂分数路径的完整决策：gather + argsort + 拷回受害者下标。"""
    order = score_sum[candidate_blocks].argsort()
    return int(order[0].item())


def rescan_decision(
    payload: torch.Tensor, scale_cache: torch.Tensor, candidate_blocks: torch.Tensor
) -> int:
    scores = rescan_block_scores(payload, scale_cache, candidate_blocks)
    return int(scores.argmin().item())


def rescan_bytes(num_layers: int, block_size: int, heads: int, head_dim: int,
                 num_candidates: int, scale_itemsize: int = 4) -> int:
    """回扫必须读的字节数：候选块的 K/V payload 与缩放页全层。

    缩放页每 (token, kv_head) 一个 FP32，因此默认 ``scale_itemsize=4``；
    旧非对称契约是 2 个模型 dtype 值，BF16 下同为 4 B。
    """
    slots = 2 * num_layers * block_size * heads
    per_block = slots * head_dim + slots * scale_itemsize
    return per_block * num_candidates


def _time_cuda(fn, iters: int = 20, warmup: int = 5) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / iters


def run_bench(num_layers=36, num_blocks=48, num_candidates=28, block_size=256,
              heads=8, head_dim=128, dtype=torch.bfloat16) -> dict:
    """构造真实形状的 INT8 KV 存储并对拍两种决策路径。"""
    device = "cuda"
    torch.manual_seed(0)
    payload = torch.randint(
        -128, 128, (2, num_layers, num_blocks, block_size, heads, head_dim),
        dtype=torch.int8, device=device,
    )
    scale_cache = torch.rand(
        (2, num_layers, num_blocks, block_size, heads),
        dtype=torch.float32, device=device,
    ) * 0.01 + 0.005
    score_sum = torch.rand(num_blocks, dtype=torch.float32, device=device)
    candidates = torch.arange(1, 1 + num_candidates, dtype=torch.int64, device=device)

    fused_s = _time_cuda(lambda: fused_decision(score_sum, candidates))
    rescan_s = _time_cuda(lambda: rescan_decision(payload, scale_cache, candidates))
    bytes_read = rescan_bytes(num_layers, block_size, heads, head_dim, num_candidates)
    return {
        "num_layers": num_layers,
        "num_candidates": num_candidates,
        "fused_decision_us": fused_s * 1e6,
        "rescan_decision_us": rescan_s * 1e6,
        "slowdown_x": rescan_s / fused_s,
        # fused 路径决策时不读 payload/缩放页，仅读 score_sum 的候选项
        "fused_extra_bytes": num_candidates * 4,
        "rescan_extra_bytes": bytes_read,
        "rescan_extra_mb": bytes_read / 1e6,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidates", default="4,12,28")
    p.add_argument("--layers", type=int, default=36)
    p.add_argument("--block-size", type=int, default=256,
                    help="KV cache 物理块大小，需与被测引擎的 kvcache_block_size 一致")
    args = p.parse_args()
    rows = []
    for c in (int(x) for x in args.candidates.split(",")):
        row = run_bench(num_layers=args.layers, num_candidates=c,
                        num_blocks=max(48, c + 4), block_size=args.block_size)
        rows.append(row)
        print(
            f"# candidates={c}: fused {row['fused_decision_us']:.0f}us / "
            f"rescan {row['rescan_decision_us']:.0f}us "
            f"({row['slowdown_x']:.1f}x)，回扫额外读 {row['rescan_extra_mb']:.0f}MB",
            flush=True,
        )
    print("EVICTION_OVERHEAD " + json.dumps(rows, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
