"""Qwen3.5 producer-fused FP8 activation 的 CUDA microbenchmark。

分别测 GDN 的 Gated RMSNorm + SiLU + FP8 quant，以及 full-attention output 的
sigmoid gate + FP8 quant。baseline 是独立的 eager 张量流水，不导入 native kernel；
fused 是生产 CUDA wrapper。两者均不含后续 FP8 GEMM，避免把 producer 与 consumer
的成本混成一个数字。
"""

from __future__ import annotations

import argparse
from collections.abc import Callable

import torch
import torch.nn.functional as F

from tests.benchmarks.protocol import write_result_document
from tests.benchmarks.timing import measure_cuda_us

GDN_HEADS, GDN_DIM = 32, 128
ATTN_HEADS, ATTN_DIM = 16, 256
FP8_MAX = 448.0


def _quantize_fp8(y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """独立 eager quant baseline；保持 Qwen3.5 的 per-token scale 粒度。"""
    y32 = y.float()
    absmax = torch.where(torch.isnan(y32), 0.0, y32.abs()).flatten(1).amax(-1)
    scale = torch.where(absmax == 0, torch.ones_like(absmax), absmax / FP8_MAX)
    scaled = y32 / scale[:, None, None]
    scaled = torch.where(torch.isinf(y32), y32.sign() * FP8_MAX, scaled)
    return scaled.clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn), scale


def gdn_eager(x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor) -> None:
    """未融合 Qwen3.5 GDN producer：RMSNorm → SiLU/mul → FP8 quant。"""
    normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
    y = ((normalized.to(x.dtype) * weight).to(x.dtype).float() * F.silu(gate.float())).to(x.dtype)
    _quantize_fp8(y)


def attention_eager(x: torch.Tensor, gate: torch.Tensor) -> None:
    """未融合 attention producer：sigmoid/mul → FP8 quant。"""
    _quantize_fp8((x * torch.sigmoid(gate)).to(x.dtype))


def _row(name: str, tokens: int, baseline: Callable[[], None], fused: Callable[[], None], warmup: int, repeats: int) -> dict:
    eager = measure_cuda_us(baseline, warmup=warmup, repeats=repeats)
    native = measure_cuda_us(fused, warmup=warmup, repeats=repeats)
    return {
        "operator": name,
        "tokens": tokens,
        "eager_median_us": eager.median_us,
        "eager_p90_us": eager.p90_us,
        "fused_median_us": native.median_us,
        "fused_p90_us": native.p90_us,
        "speedup": eager.median_us / native.median_us if native.median_us else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", default="1,2,16,256,1024")
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=1000)
    parser.add_argument("--json", default=".pi/work/gdn-producer-fusion.json")
    args = parser.parse_args()
    tokens = [int(value) for value in args.tokens.split(",")]
    if not tokens or any(value < 1 for value in tokens):
        raise SystemExit("--tokens 必须是逗号分隔正整数")

    from operators.fused_quant.cuda import attention_gate_quantized_fp8
    from operators.gdn.cuda import gated_rmsnorm_quantized_fp8

    rows = []
    for m in tokens:
        torch.manual_seed(260908 + m)
        gdn_x = torch.randn(m, GDN_HEADS, GDN_DIM, device="cuda", dtype=torch.bfloat16)
        gdn_gate = torch.randn_like(gdn_x)
        gdn_weight = torch.randn(GDN_DIM, device="cuda", dtype=torch.bfloat16)
        attn_x = torch.randn(m, ATTN_HEADS, ATTN_DIM, device="cuda", dtype=torch.bfloat16)
        # 模拟 q_proj 的 Q/G split：gate 不是 contiguous，但最后一维连续。
        packed = torch.randn(m, ATTN_HEADS, ATTN_DIM * 2, device="cuda", dtype=torch.bfloat16)
        attn_gate = packed[..., ATTN_DIM:]
        rows.append(
            _row(
                "gdn_gated_rmsnorm_fp8",
                m,
                lambda x=gdn_x, gate=gdn_gate, weight=gdn_weight: gdn_eager(x, gate, weight),
                lambda x=gdn_x, gate=gdn_gate, weight=gdn_weight: gated_rmsnorm_quantized_fp8(x, gate, weight, 1e-6),
                args.warmup,
                args.repeats,
            )
        )
        rows.append(
            _row(
                "attention_gate_fp8",
                m,
                lambda x=attn_x, gate=attn_gate: attention_eager(x, gate),
                lambda x=attn_x, gate=attn_gate: attention_gate_quantized_fp8(x, gate),
                args.warmup,
                args.repeats,
            )
        )
    result, manifest = write_result_document(
        args.json,
        {"kind": "qwen35_producer_fusion_microbenchmark", "dtype": "bfloat16", "rows": rows},
        config={"tokens": tokens, "gdn_shape": [GDN_HEADS, GDN_DIM], "attention_shape": [ATTN_HEADS, ATTN_DIM]},
        warmup=args.warmup,
        repeats=args.repeats,
    )
    for row in rows:
        print(
            f"{row['operator']:>24} M={row['tokens']:>4}: "
            f"eager {row['eager_median_us']:.1f} us, fused {row['fused_median_us']:.1f} us, "
            f"{row['speedup']:.2f}x"
        )
    print(f"结果 {result}\nmanifest {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
