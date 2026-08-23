"""README 表 3 同工作点的单轮诊断入口，不是五组成对汇总。

固定四臂对照（A no-preempt / B recompute / C sync-swap / D async-swap）、BF16 权重 +
BF16 KV、两条请求的语义边界抢占 trace。README 主表的五组复测由
`tests/benchmarks/test_hybrid_swap_repeats.py` 驱动，协议见报告 §7.8.1。实际单轮测量逻辑在
`tests/benchmarks/hybrid_swap_bench.py`（本地保留，未随这个仓库一起发布版本控制，见仓库根
`.gitignore` 的 `tests/` 一行），这里只固定表 3 需要的参数并转发。

本地单轮诊断（需完整 tests/ 与模型，不带参数使用 README 表 3 的工作点）：

```bash
uv run python -m benchmark.hybrid_state_preemption
```
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_DEFAULT_MODEL = str(Path.home() / "huggingface" / "Qwen3.5-4B")
_DEFAULT_JSON = str(_REPO_ROOT / "data" / "hybrid_swap" / "table3-8k.json")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=_DEFAULT_MODEL, help="Qwen3.5-4B BF16 checkpoint 目录")
    parser.add_argument("--contexts", default="8192", help="逗号分隔 prompt 长度")
    parser.add_argument("--hybrid-swap-host-bytes", type=int, default=8 * 2**30)
    # 这两个默认值让两个抢占边界在同一条 trace 上同时成立：0.92 的预算才装得下两条
    # 8192 请求共存（0.85 下第二条请求永远分配不到 KV，恢复窗口无事可做退化为空转），
    # 256 的 prefill 批让第二条请求在首次抢占时仍停在 prefill 中段。
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    parser.add_argument("--max-num-batched-tokens", type=int, default=256)
    parser.add_argument("--json", default=_DEFAULT_JSON)
    args = parser.parse_args()

    models_root = str(Path(args.model).resolve().parent)
    model_name = Path(args.model).name
    from tests.benchmarks import hybrid_swap_bench

    # `hybrid_swap_bench.WEIGHT_DIRS["bf16"]` 决定 `models_root / WEIGHT_DIRS["bf16"]`
    # 拼出的路径；用户传入的是完整模型目录，因此临时把 bf16 档指向该目录名，跑完恢复，
    # 不影响其它调用方。
    original = dict(hybrid_swap_bench.WEIGHT_DIRS)
    hybrid_swap_bench.WEIGHT_DIRS["bf16"] = model_name
    try:
        sys.argv = [
            "hybrid_swap_bench.py",
            "--models-root",
            models_root,
            "--contexts",
            args.contexts,
            "--kv",
            "fp16",
            "--weights",
            "bf16",
            "--arms",
            "A,B,C,D",
            "--hybrid-swap-host-bytes",
            str(args.hybrid_swap_host_bytes),
            "--gpu-memory-utilization",
            str(args.gpu_memory_utilization),
            "--max-num-batched-tokens",
            str(args.max_num_batched_tokens),
            "--json",
            args.json,
        ]
        return hybrid_swap_bench.main()
    finally:
        hybrid_swap_bench.WEIGHT_DIRS.clear()
        hybrid_swap_bench.WEIGHT_DIRS.update(original)


if __name__ == "__main__":
    raise SystemExit(main())
