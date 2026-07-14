"""README 最终 FP8 实验批次的固定参数入口：pilot / confirmation / render。

用法（配置文件是唯一的参数来源，不依赖隐含默认预算）：

```bash
# 探索：结果写本地 data/，不入库，不参与最终统计
uv run python -m benchmark.experiments pilot \
  --config data/readme-fp8/pilot-20260910/pilot.json \
  --out data/readme-fp8/pilot-20260910

# 正式：可按 table 分次完成同一 frozen 批次；重复同一 table 会被拒绝
uv run python -m benchmark.experiments confirmation \
  --config benchmark/results/readme-fp8/<batch-id>/frozen.json \
  --out benchmark/results/readme-fp8/<batch-id> --tables table1

# 门禁：正式测量之前先验证四档融合、host 恢复与 swap 确实接对（不产生 headline 数字）
uv run python -m benchmark.experiments correctness \
  --config data/readme-fp8/pilot-20260910/correctness.json \
  --out data/readme-fp8/pilot-20260910

# 纯 CPU：从已落盘结果重新生成表格，不加载模型、不建引擎
uv run python -m benchmark.experiments render \
  --batch benchmark/results/readme-fp8/<batch-id>
```

测量实现在 `tests/benchmarks/`（本地保留，见仓库根 `.gitignore` 的 `tests/` 一行）：
这个入口不是自包含脚本，换机需要完整的本地 harness、模型与数据。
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

from benchmark import correctness as rfcorrect  # noqa: E402
from benchmark import orchestrator as rforch  # noqa: E402
from benchmark import summary as rfsummary  # noqa: E402


# 生产路径开着 torch.compile（activation / layernorm / rope / sampler 四处）。这个入口
# 不经 pytest 运行，`tests/conftest.py` 的 `setdefault("TORCH_COMPILE_DISABLE", "1")`
# 不生效，于是取值完全取决于调用者的 shell——那正是不能依赖的东西。这里显式钉死，
# 并由每个 worker 进程把实际生效的值回报进自己的 cell。
DEFAULT_TORCH_COMPILE_DISABLE = "0"


def _pin_compile_mode(value: str) -> None:
    if value not in ("0", "1"):
        raise SystemExit(f"--torch-compile-disable 必须是 0 或 1，实际 {value!r}")
    os.environ["TORCH_COMPILE_DISABLE"] = value


def _validate_requested_compile_mode(frozen: rforch.FrozenBatch, value: str) -> None:
    expected = frozen.metadata.get("torch_compile_disable")
    if expected is not None and value != expected:
        raise SystemExit(
            f"CLI compile 模式 {value!r} 与 frozen 值 {expected!r} 不一致；"
            "正式批次不能只保证各臂彼此相同"
        )


def _run_phase(args, phase: str) -> int:
    frozen, fingerprint = rforch.load_frozen(args.config)
    _validate_requested_compile_mode(frozen, args.torch_compile_disable)
    if phase == "confirmation":
        rforch.validate_confirmation_frozen(frozen)
        # 个人测量允许在同一冻结配置下改进编排入口；继续运行仍核对模型、产物和
        # correctness 证据，但不因 launcher 的源码 hash 漂移强迫已完成的 table 重跑。
        rforch.verify_frozen_assets(frozen, repo_root=_REPO_ROOT)
        rforch.verify_frozen_correctness(
            frozen, repo_root=_REPO_ROOT, verify_sources=False
        )
    out = Path(args.out)
    tables = tuple(t.strip() for t in args.tables.split(",")) if args.tables else tuple(frozen.matrix)
    out.mkdir(parents=True, exist_ok=True)
    # Table 3 的一组档共用一次引擎构建（既有 harness 的结构，也是同组容量与 trace
    # 指纹严格相同的前提），因此它按组编排，不按格编排。
    group_tables = tuple(t for t in tables if t in rforch.GROUP_TABLES)
    cell_tables = tuple(t for t in tables if t not in rforch.GROUP_TABLES)
    requests = rforch.build_cell_requests(frozen, cell_tables) if cell_tables else []
    if phase == "confirmation":
        requests, completed = _pending_requests(out / phase, requests)
        if completed:
            print(f"续跑：跳过 {len(completed)} 个已有 cell，不覆盖原始结果", flush=True)
    groups = [g for t in group_tables for g in rforch.build_table3_groups(frozen)]
    print(f"批次 {frozen.batch_id}（{phase}），冻结指纹 {fingerprint[:16]}…，"
          f"共 {len(requests)} 格 + {len(groups)} 组", flush=True)

    # 冻结配置随批次落一份：事后核对「这批结果是哪份配置跑的」不必依赖外部文件还在。
    (out / f"{phase}-config.json").write_text(
        Path(args.config).read_text(encoding="utf-8"), encoding="utf-8")

    workdir_root = out / "workdir"
    failures = 0
    for index, request in enumerate(requests, start=1):
        started = time.perf_counter()
        workdir = workdir_root / phase / request.table / request.cell_dirname
        cell = rforch.run_cell(
            request, batch_dir=out, phase=phase, frozen_fingerprint=fingerprint,
            worker=lambda payload, _w=workdir: rforch.subprocess_worker(payload, workdir=_w),
            artifact_path=(request.model_path
                           if (Path(request.model_path) / "artifact_manifest.json").is_file()
                           else None),
        )
        if cell["status"] != "ok":
            failures += 1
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
        workdir = workdir_root / phase / group.table / f"g{group.group}"
        cells = rforch.run_table3_group(
            group, batch_dir=out, phase=phase, frozen_fingerprint=fingerprint,
            worker=lambda payload, _w=workdir: rforch.subprocess_worker(
                payload, workdir=_w / payload["recovery"]),
            artifact_path=(group.model_path
                           if (Path(group.model_path) / "artifact_manifest.json").is_file()
                           else None),
        )
        bad = [c for c in cells if c["status"] != "ok"]
        failures += len(bad)
        print(
            f"[组 {index}/{len(groups)}] {group.table} g{group.group}: "
            f"{len(cells) - len(bad)}/{len(cells)} 档成功 "
            f"({time.perf_counter() - started:.1f}s)",
            flush=True,
        )

    print(f"完成：{len(requests)} 格 + {len(groups)} 组，其中失败 {failures} 项；"
          f"结果在 {out / phase}", flush=True)
    return 1 if failures else 0


def _correctness(args) -> int:
    """T3 门禁：跑完各 case 再判定。任一 case 未过就返回非零，不允许"部分通过"。"""
    config_payload = json.loads(Path(args.config).read_text(encoding="utf-8"))
    source_identity = config_payload.get("source_identity", {})
    rforch.verify_source_snapshot(
        source_identity.get("manifest"), source_identity.get("manifest_sha256"),
        repo_root=_REPO_ROOT,
    )
    spec, fingerprint = rfcorrect.load_config(args.config)
    out = Path(args.out)
    cases = tuple(c.strip() for c in args.cases.split(",")) if args.cases else rfcorrect.CASES
    unknown = [c for c in cases if c not in rfcorrect.CASES]
    if unknown:
        raise SystemExit(f"未知 case {unknown}；可用：{list(rfcorrect.CASES)}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "correctness-config.json").write_text(
        Path(args.config).read_text(encoding="utf-8"), encoding="utf-8")

    workdir_root = out / "workdir" / rfcorrect.CORRECTNESS_PHASE
    payload = rfcorrect.run_gate(
        spec, out_dir=out, fingerprint=fingerprint, cases=cases,
        worker=lambda request: rfcorrect.subprocess_worker(
            request, workdir=workdir_root / request["case"]),
    )
    (out / "correctness-verdict.json").write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2), encoding="utf-8")
    print(rfcorrect.render_verdict(payload), flush=True)
    return 0 if payload["passed"] else 1


def _pending_requests(phase_dir: Path, requests):
    """返回尚未落盘的 cell，保留已完成或失败的原始结果而不覆盖。"""
    completed = []
    pending = []
    for request in requests:
        result = phase_dir / request.table / request.cell_dirname / "result.json"
        (completed if result.is_file() else pending).append(request)
    return pending, completed


def _validate(args) -> int:
    frozen, fingerprint = rforch.load_frozen(args.config)
    rforch.validate_confirmation_frozen(frozen)
    rforch.verify_frozen_assets(frozen, repo_root=_REPO_ROOT)
    rforch.verify_frozen_correctness(
        frozen, repo_root=_REPO_ROOT, verify_sources=False
    )
    requests = rforch.build_cell_requests(
        frozen, tuple(table for table in frozen.matrix if table not in rforch.GROUP_TABLES))
    groups = rforch.build_table3_groups(frozen)
    print(f"冻结配置有效：{frozen.batch_id}，指纹 {fingerprint}，"
          f"{len(requests)} 个独立 cell + {len(groups)} 个 Table 3 组")
    return 0


def _render(args) -> int:
    from benchmark.evidence import ensure_evidence_index

    batch = Path(args.batch)
    tables = tuple(t.strip() for t in args.tables.split(",")) if args.tables else None
    # 个人项目默认从原始 JSON 汇总；--strict 才额外封存 evidence、复验 source 和样本门槛。
    strict = bool(getattr(args, "strict", False))
    # 派生物不能在 strict 门禁前以 headline 形态存在。索引只在首次 render 封存，
    # 后续 render 必须验证旧 seal，不能用被修改后的 raw 悄悄重建索引。
    (batch / "summary.json").unlink(missing_ok=True)
    (batch / "readme-tables.md").unlink(missing_ok=True)
    if strict:
        ensure_evidence_index(batch)
    result = rfsummary.summarize(
        batch, tables=tables, phase=args.phase, strict_evidence=strict,
        enforce_sample_gates=strict,
    )
    (batch / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2), encoding="utf-8")
    if not result["headline_allowed"]:
        (batch / "readme-tables.md").unlink(missing_ok=True)
        print("门禁未通过，不生成表格：", flush=True)
        for blocker in result["blockers"]:
            print(f"  - {blocker}", flush=True)
        return 1
    text = rfsummary.render_tables(result)
    (batch / "readme-tables.md").write_text(text, encoding="utf-8")
    if strict:
        from benchmark.evidence import validate_delivery_size

        validate_delivery_size(batch)
    print(text)
    if result["warnings"]:
        print("样本不足，以下数字只用于快速核对，不能替代 README 的正式协议：", flush=True)
        for warning in result["warnings"]:
            print(f"  - {warning}", flush=True)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    for phase in ("pilot", "confirmation"):
        p = sub.add_parser(phase)
        p.add_argument("--config", required=True, help="pilot 配置或已冻结的 frozen.json")
        p.add_argument("--out", required=True, help="批次输出目录")
        p.add_argument("--tables", default="", help="逗号分隔，只跑其中几张表")
        p.add_argument("--torch-compile-disable", default=DEFAULT_TORCH_COMPILE_DISABLE,
                       help="显式钉死 TORCH_COMPILE_DISABLE；默认 0 = 与生产路径一致")

    p = sub.add_parser("correctness")
    p.add_argument("--config", required=True, help="门禁配置（含 models 与 correctness 段）")
    p.add_argument("--out", required=True, help="门禁输出目录")
    p.add_argument("--cases", default="", help="逗号分隔，只跑其中几个 case")
    p.add_argument("--torch-compile-disable", default=DEFAULT_TORCH_COMPILE_DISABLE,
                   help="显式钉死 TORCH_COMPILE_DISABLE；默认 0 = 与生产路径一致")

    p = sub.add_parser("validate")
    p.add_argument("--config", required=True, help="待确认的 frozen.json")

    p = sub.add_parser("render")
    p.add_argument("--batch", required=True)
    p.add_argument("--phase", default="confirmation")
    p.add_argument("--tables", default="")
    p.add_argument("--strict", action="store_true",
                   help="额外验证 evidence/source 与正式样本门槛；默认关闭")

    args = parser.parse_args(argv)
    if args.command == "render":
        return _render(args)  # 纯 CPU，不建引擎，与 compile 模式无关
    if args.command == "validate":
        return _validate(args)
    _pin_compile_mode(args.torch_compile_disable)
    if args.command == "correctness":
        return _correctness(args)
    return _run_phase(args, args.command)


if __name__ == "__main__":
    raise SystemExit(main())
