"""README 全量 benchmark 的两步入口。

```bash
# 跑全部 README 表；默认使用 benchmark/readme-full.json。
uv run python -m benchmark.experiments pilot --out data/readme-run

# 纯 CPU 汇总为可复制到 README 的 Markdown。
uv run python -m benchmark.experiments render --batch data/readme-run
```

测量 worker 位于本地的 `tests/benchmarks/`，因此换机时仍需准备模型、数据与 harness。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmark import orchestrator as rforch  # noqa: E402
from benchmark import summary as rfsummary  # noqa: E402


FULL_CONFIG = _REPO_ROOT / "benchmark" / "readme-full.json"


def completed_cell(out: Path, request, fingerprint: str) -> bool:
    """该格是否已在同一冻结配置下成功落盘，可在续跑时跳过。

    只认索引登记、指纹与内容 hash 都一致且状态为 ok 的结果；失败格与被改动过的文件照常重跑。
    """
    result = out / "pilot" / request.table / request.cell_dirname / "result.json"
    index = rfsummary.index_path_for(out, "pilot")
    if not result.is_file() or not index.is_file():
        return False
    entry = json.loads(index.read_text(encoding="utf-8")).get("entries", {}).get(
        str(Path(request.table) / request.cell_dirname / "result.json"))
    if not entry or entry.get("frozen_fingerprint") != fingerprint:
        return False
    if entry.get("sha256") != rfsummary.file_sha256(result):
        return False
    return json.loads(result.read_text(encoding="utf-8")).get("status") == "ok"


def _run(args) -> int:
    frozen, fingerprint = rforch.load_frozen(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tables = tuple(frozen.matrix)
    group_tables = tuple(table for table in tables if table in rforch.GROUP_TABLES)
    cell_tables = tuple(table for table in tables if table not in rforch.GROUP_TABLES)
    requests = rforch.build_cell_requests(frozen, cell_tables)
    groups = [group for _ in group_tables for group in rforch.build_table3_groups(frozen)]
    print(f"批次 {frozen.batch_id}，配置指纹 {fingerprint[:16]}…，"
          f"共 {len(requests)} 格 + {len(groups)} 组", flush=True)

    (out / "pilot-config.json").write_text(
        Path(args.config).read_text(encoding="utf-8"), encoding="utf-8"
    )

    workdir_root = out / "workdir"
    failures = 0
    for index, request in enumerate(requests, start=1):
        if args.resume and completed_cell(out, request, fingerprint):
            print(f"[{index}/{len(requests)}] {request.table}/{request.arm} g{request.group} "
                  f"c{request.concurrency}: 已完成，续跑跳过", flush=True)
            continue
        started = time.perf_counter()
        workdir = workdir_root / "pilot" / request.table / request.cell_dirname
        cell = rforch.run_cell(
            request,
            batch_dir=out,
            phase="pilot",
            frozen_fingerprint=fingerprint,
            worker=lambda payload, _w=workdir: rforch.subprocess_worker(payload, workdir=_w),
            artifact_path=(request.model_path
                           if (Path(request.model_path) / "artifact_manifest.json").is_file()
                           else None),
        )
        failures += cell["status"] != "ok"
        print(
            f"[{index}/{len(requests)}] {request.table}/{request.arm} "
            f"g{request.group} c{request.concurrency}"
            f"{(' scenario=' + request.scenario) if request.scenario else ''}: {cell['status']} "
            f"{cell['observation'].get('tpot_s', '')} ({time.perf_counter() - started:.1f}s)"
            + (f" ← {cell['error']}" if cell["status"] != "ok" else ""),
            flush=True,
        )
    for index, group in enumerate(groups, start=1):
        started = time.perf_counter()
        workdir = workdir_root / "pilot" / group.table / f"g{group.group}"
        cells = rforch.run_table3_group(
            group,
            batch_dir=out,
            phase="pilot",
            frozen_fingerprint=fingerprint,
            worker=lambda payload, _w=workdir: rforch.subprocess_worker(
                payload, workdir=_w / payload["recovery"]
            ),
            artifact_path=(group.model_path
                           if (Path(group.model_path) / "artifact_manifest.json").is_file()
                           else None),
        )
        failures += sum(cell["status"] != "ok" for cell in cells)
        print(
            f"[组 {index}/{len(groups)}] {group.table} g{group.group}: "
            f"{sum(cell['status'] == 'ok' for cell in cells)}/{len(cells)} 档成功 "
            f"({time.perf_counter() - started:.1f}s)",
            flush=True,
        )

    print(f"完成：{len(requests)} 格 + {len(groups)} 组，失败 {failures} 项；"
          f"结果在 {out / 'pilot'}", flush=True)
    return int(bool(failures))


def _render(args) -> int:
    batch = Path(args.batch)
    (batch / "summary.json").unlink(missing_ok=True)
    (batch / "readme-tables.md").unlink(missing_ok=True)
    result = rfsummary.summarize(batch, phase="pilot")
    (batch / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2), encoding="utf-8"
    )
    if not result["headline_allowed"]:
        print("汇总失败：", flush=True)
        for blocker in result["blockers"]:
            print(f"  - {blocker}", flush=True)
        return 1
    text = rfsummary.render_tables(result)
    (batch / "readme-tables.md").write_text(text, encoding="utf-8")
    print(text)
    if result["warnings"]:
        print("样本量提示：", flush=True)
        for warning in result["warnings"]:
            print(f"  - {warning}", flush=True)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    pilot = sub.add_parser("pilot", help="跑完整 README benchmark")
    pilot.add_argument("--config", default=str(FULL_CONFIG), help="完整工作负载配置")
    pilot.add_argument("--out", required=True, help="本地结果目录（应为空；续跑时为中断的批次目录）")
    pilot.add_argument("--resume", action="store_true",
                       help="跳过同一冻结配置下已成功落盘的格（仅 cell 表；Table 3 的组照常重跑）")

    render = sub.add_parser("render", help="从 pilot 结果生成 README 表格")
    render.add_argument("--batch", required=True, help="pilot 的输出目录")

    args = parser.parse_args(argv)
    if args.command == "render":
        return _render(args)
    os.environ["TORCH_COMPILE_DISABLE"] = "0"
    return _run(args)


if __name__ == "__main__":
    raise SystemExit(main())
