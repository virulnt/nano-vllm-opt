"""GDN 检查点两层复用的分阶段参数扫描。

`hybrid_prefix_trace.py` 一次只跑一格；这里按 spec §7 的分阶段网格把它跑成一张表。
**不做全笛卡尔积**：三个自变量各自固定其余两个扫一遍，重合格去重。全积在这台卡上是
27 格 × 一次模型加载，而分阶段能回答同样的问题——每个自变量单独的敏感性。

每格都是一个独立进程：`interval` / `slots` / `host_bytes` 都影响引擎构造期的池分配，
同进程内换不了。模型加载因此是主要开销，格数要省着用。

结论边界与这张表本身一样重要：它是**闭环批量提交**下的相位墙钟与逐请求延迟，
不是开环 serving；样本量小，分位数一律连 n 一起报。
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tests.benchmarks.protocol import write_result_document

GIB = 1024**3
TRACE = Path(__file__).resolve().parent / "hybrid_prefix_trace.py"


def cell_key(interval: int, slots: int, host_bytes: int, sync: bool) -> tuple:
    return (interval, slots, host_bytes, sync)


def build_grid(*, host_budget: int) -> list[dict]:
    """分阶段网格：每个自变量单独扫，其余两个固定在基线档。"""
    baseline = {"interval": 512, "slots": 2, "host_bytes": 0, "sync": False}
    cells: dict[tuple, dict] = {}

    def add(stage: str, **overrides):
        cell = {**baseline, **overrides}
        key = cell_key(cell["interval"], cell["slots"], cell["host_bytes"], cell["sync"])
        # 重合格只跑一次，但记下它属于哪几个阶段，读表时不会以为漏了
        if key in cells:
            cells[key]["stages"].append(stage)
            return
        cells[key] = {**cell, "stages": [stage]}

    # 阶段 1：检查点间隔。4096 大于本 trace 的 prompt 长度，届时只有 KV 前缀边界可用
    for interval in (512, 1024, 4096):
        for host in (0, host_budget):
            add("interval", interval=interval, host_bytes=host)
    # 阶段 2：HBM 槽位数
    for slots in (1, 2, 8):
        for host in (0, host_budget):
            add("slots", slots=slots, host_bytes=host)
    # 阶段 3：CPU 层容量。含「装不下工作集」的档，它是最重要的那一格
    for host in (0, host_budget // 4, host_budget // 2, host_budget):
        add("capacity", host_bytes=host)
    # 阶段 4：同步恢复对照（C 臂），只在基线档跑一格
    add("sync", host_bytes=host_budget, sync=True)
    return list(cells.values())


def run_cell(cell: dict, args, workdir: Path) -> dict:
    target = workdir / f"cell-{cell['interval']}-{cell['slots']}-{cell['host_bytes']}-{int(cell['sync'])}.json"
    command = [
        sys.executable,
        str(TRACE),
        "--model", args.model,
        "--docs", str(args.docs),
        "--doc-blocks", str(args.doc_blocks),
        "--interval", str(cell["interval"]),
        "--slots", str(cell["slots"]),
        "--host-bytes", str(cell["host_bytes"]),
        "--host-staging-slots", str(args.host_staging_slots),
        "--host-sync-restore", "1" if cell["sync"] else "0",
        "--max-num-seqs", str(args.max_num_seqs),
        "--output-tokens", str(args.output_tokens),
        "--warmup", str(args.warmup),
        "--repeats", str(args.repeats),
        "--json", str(target),
        "--arm", "+".join(cell["stages"]),
    ]
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        # 失败格保留原始错误，不删掉后只展示成功样本
        return {**cell, "status": f"error:{completed.stderr.strip()[-400:]}"}
    payload = json.loads(target.read_text())
    revisit = payload["phases"]["revisit"]
    seed = payload["phases"]["seed"]
    return {
        **cell,
        "status": "ok",
        "host_checkpoints": payload["capacity"]["host_checkpoints"],
        "seed_wall_s": seed["wall_s_median"],
        "revisit_wall_s": revisit["wall_s_median"],
        "revisit_wall_min_s": revisit["wall_s_min"],
        "revisit_wall_max_s": revisit["wall_s_max"],
        "revisit_ttft_median_s": revisit["ttft_median_s"],
        "revisit_ttft_p95_s": revisit["ttft_p95_s"],
        "revisit_ttft_samples": revisit["ttft_samples"],
        "revisit_tpot_median_s": revisit["tpot_median_s"],
        "revisit_reused_blocks": revisit["delta"]["reused_blocks"],
        "revisit_clamped_blocks": revisit["delta"]["clamped_blocks"],
        "revisit_host_completed": revisit["host_delta"].get("completed", 0),
        "seed_host_published": seed["host_delta"].get("published", 0),
        "revisit_output_sha256": revisit["output_sha256"],
    }


def format_table(rows: list[dict]) -> str:
    header = (
        f"{'阶段':<18}{'interval':>9}{'slots':>6}{'host':>8}{'份':>5}{'sync':>5}"
        f"{'seed s':>8}{'revisit s':>10}{'TTFT 中位':>10}{'TTFT P95':>10}{'兑现':>6}{'夹掉':>6}"
    )
    lines = [header, "-" * len(header)]
    for row in rows:
        if row["status"] != "ok":
            lines.append(f"{'+'.join(row['stages']):<18}{row['interval']:>9}{row['slots']:>6}  {row['status'][:60]}")
            continue
        host = "off" if row["host_bytes"] == 0 else f"{row['host_bytes'] / GIB:.2f}G"
        lines.append(
            f"{'+'.join(row['stages']):<18}{row['interval']:>9}{row['slots']:>6}{host:>8}"
            f"{row['host_checkpoints']:>5}{'Y' if row['sync'] else '-':>5}"
            f"{row['seed_wall_s']:>8.3f}{row['revisit_wall_s']:>10.3f}"
            f"{row['revisit_ttft_median_s']:>10.3f}{row['revisit_ttft_p95_s']:>10.3f}"
            f"{row['revisit_reused_blocks']:>6}{row['revisit_clamped_blocks']:>6}"
        )
    return "\n".join(lines)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="V3-A 分阶段参数扫描")
    parser.add_argument("--model", default="~/huggingface/Qwen3.5-4B")
    parser.add_argument("--docs", type=int, default=6)
    parser.add_argument("--doc-blocks", type=int, default=8)
    parser.add_argument("--host-budget", type=int, default=2 * GIB, help="CPU 层的最大档预算")
    parser.add_argument("--host-staging-slots", type=int, default=2)
    parser.add_argument("--max-num-seqs", type=int, default=2)
    parser.add_argument("--output-tokens", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--json", default=".pi/work/v3a-sweep.json")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    grid = build_grid(host_budget=args.host_budget)
    rows = []
    with tempfile.TemporaryDirectory() as workdir:
        for index, cell in enumerate(grid, 1):
            print(f"[{index}/{len(grid)}] {cell}", flush=True)
            rows.append(run_cell(cell, args, Path(workdir)))
    table = format_table(rows)
    print("\n" + table)
    result_path, manifest_path = write_result_document(
        args.json,
        {"kind": "v3a_staged_sweep", "cells": rows, "table": table},
        config={
            "model": args.model,
            "docs": args.docs,
            "doc_blocks": args.doc_blocks,
            "host_budget": args.host_budget,
            "host_staging_slots": args.host_staging_slots,
            "max_num_seqs": args.max_num_seqs,
            "output_tokens": args.output_tokens,
        },
        warmup=args.warmup,
        repeats=args.repeats,
    )
    print(f"\n结果 {result_path}\nmanifest {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
