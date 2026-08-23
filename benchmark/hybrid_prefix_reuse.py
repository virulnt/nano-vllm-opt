"""README 表 2（混合前缀复用）的固定参数入口。

固定 6 篇 × 2,048-token 共享前缀的 revisit workload、`hybrid_state_cache_interval=512`、
2 个 HBM 检查点槽位、2 GiB CPU 检查点层、staging=2；只保留表 2 需要的三档
（A 仅 GPU checkpoint / C 同步恢复 / D 异步恢复，跳过纯 capture-only 的 B 档）。到达率与
seed 数由调用方传入，用于在固定负载点采样或扫描寻找联合 SLO 通过边界。实际测量逻辑在
`tests/benchmarks/bench_serving.py`（本地保留，未随这个仓库一起发布版本控制，见仓库根
`.gitignore` 的 `tests/` 一行），这里只固定表 2 需要的 stage/workload 参数并转发。

一键复现（不带参数即用 README 表 2 的实测配置）：

```bash
uv run python -m benchmark.hybrid_prefix_reuse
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
_DEFAULT_JSON = str(_REPO_ROOT / "data" / "serving" / "table2-rate1.json")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=_DEFAULT_MODEL, help="Qwen3.5-4B checkpoint 目录")
    parser.add_argument("--rates", default="1", help="逗号分隔到达率阶梯（req/s）")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--warmup-duration-s", type=float, default=10.0)
    parser.add_argument("--measurement-duration-s", type=float, default=120.0)
    parser.add_argument("--drain-timeout-s", type=float, default=120.0)
    parser.add_argument("--host-bytes", type=int, default=2 * 2**30)
    parser.add_argument(
        "--max-num-seqs",
        type=int,
        default=6,
        help="GDN active + checkpoint 槽位共享 cache budget；引擎默认值会在小显存卡上把 "
        "GDN state pool 挤爆，6 是本卡上 rate<=3 req/s revisit 负载实测能跑通的规模"
        "（8 会在 C/D 两档的 host staging 预算上差几 MiB 而 OOM）",
    )
    parser.add_argument("--json", default=_DEFAULT_JSON)
    args = parser.parse_args()

    from tests.benchmarks import bench_serving

    argv = [
        "--model",
        args.model,
        "--prompt-tokens",
        "2304",
        "--output-tokens",
        "8",
        "--traffic-pattern",
        "revisit",
        "--revisit-docs",
        "6",
        "--revisit-prefix-tokens",
        "2048",
        "--kvcache-dtype",
        "fp16",
        "--attention-backend",
        "flash_attn",
        "--kvcache-block-size",
        "256",
        "--hybrid-state-cache-interval",
        "512",
        "--hybrid-state-cache-slots",
        "2",
        "--max-num-seqs",
        str(args.max_num_seqs),
        "--profile",
        "confirmation",
        "--rates",
        args.rates,
        "--seeds",
        args.seeds,
        "--warmup-duration-s",
        str(args.warmup_duration_s),
        "--measurement-duration-s",
        str(args.measurement_duration_s),
        "--drain-timeout-s",
        str(args.drain_timeout_s),
        "--stage",
        "A:host_bytes=0",
        "--stage",
        f"C:host_bytes={args.host_bytes},host_staging_slots=2,host_lookup=1,host_sync_restore=1",
        "--stage",
        f"D:host_bytes={args.host_bytes},host_staging_slots=2,host_lookup=1,host_sync_restore=0",
        "--json",
        args.json,
    ]
    return bench_serving.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
