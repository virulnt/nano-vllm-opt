"""只读汇总：从落盘的 cell 结果算出五张表，并在任一门禁不通过时拒绝发布 headline。

本模块刻意不 import torch、不建引擎、不读模型：它唯一的输入是批次目录里的文件，
唯一的输出是统计量与 Markdown。这样「同一批原始结果能不能再次生成逐字相同的表」
才是可验证的，而不是依赖某次运行时的进程状态。
"""

from __future__ import annotations

import json
import math
from hashlib import sha256
from pathlib import Path
from statistics import median
from typing import Any, Iterable, Sequence

from benchmark.config import TABLES, TableSpec

CELL_SCHEMA = "readme-fp8-cell/1"

_PLACEHOLDERS = ("TBD", "待测", "TODO", "XXX")


class SummaryError(RuntimeError):
    """汇总期发现的身份、样本或统计问题。一律抛出而不是降级成告警。"""


INDEX_FILENAME = "index.json"


def index_path_for(batch_dir: Path | str, phase: str) -> Path:
    return Path(batch_dir) / phase / INDEX_FILENAME


def load_index(batch_dir: Path | str, phase: str) -> dict:
    path = index_path_for(batch_dir, phase)
    if not path.is_file():
        raise SummaryError(f"批次索引缺失：{path}")
    return json.loads(path.read_text(encoding="utf-8"))


def record_in_index(batch_dir: Path | str, result_path: Path | str, *, phase: str,
                    frozen_fingerprint: str) -> None:
    """把一格结果的相对路径、内容 hash 与冻结指纹登记进批次索引。

    索引是「这个批次由哪些文件构成」的事实源；逐格 manifest 记的是运行身份。
    两者都要有：只有 manifest 时无法发现有人往目录里塞了一份额外的结果，
    只有索引时无法回答某一格是哪个 revision、哪块卡、哪个 seed 跑的。
    """
    batch_dir = Path(batch_dir)
    path = index_path_for(batch_dir, phase)
    entries = {}
    if path.is_file():
        entries = json.loads(path.read_text(encoding="utf-8")).get("entries", {})
    relative = str(Path(result_path).resolve().relative_to((batch_dir / phase).resolve()))
    entries[relative] = {
        "sha256": file_sha256(result_path),
        "frozen_fingerprint": frozen_fingerprint,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"phase": phase, "entries": entries}, ensure_ascii=False,
                              sort_keys=True, indent=2), encoding="utf-8")
    tmp.replace(path)


def file_sha256(path: Path | str) -> str:
    digest = sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --- 读取与身份校验 -------------------------------------------------------------


def load_cells(batch_dir: Path | str, *, phase: str = "confirmation",
               subdir: str | None = None) -> list[dict]:
    """读入一个批次某个阶段的全部 cell，逐份校验身份后按稳定顺序返回。

    失败格照常返回（`status="error"`），完整 stdout/stderr 原样保留——只保留成功臂
    的结果表没法回答「有没有跑不起来的配置」，那正是最需要出现在报告里的信息。
    """
    # phase 是"这批数是 pilot 还是 confirmation"，subdir 是"放在哪个子目录"。
    # 两者是不同的轴：diagnostics 里放的仍是同一次 confirmation 的观测，只是不进主表。
    directory = subdir or phase
    batch_dir = Path(batch_dir)
    frozen_path = batch_dir / "frozen.json"
    frozen_payload = (json.loads(frozen_path.read_text(encoding="utf-8"))
                      if frozen_path.is_file() else {})
    strict_confirmation = (
        phase == "confirmation"
        and frozen_payload.get("metadata", {}).get("status") == "ready_for_confirmation"
    )
    root = batch_dir / directory
    if not root.is_dir():
        raise SummaryError(f"批次缺少 {directory} 目录：{root}")

    index_entries = load_index(batch_dir, directory).get("entries", {})
    result_paths = sorted(root.rglob("result.json"))
    actual_relatives = {
        str(path.resolve().relative_to(root.resolve())) for path in result_paths
    }
    if set(index_entries) != actual_relatives:
        missing = sorted(actual_relatives - set(index_entries))
        stale = sorted(set(index_entries) - actual_relatives)
        raise SummaryError(f"批次索引与结果目录不一致：未登记={missing}，无文件条目={stale}")

    cells: list[dict] = []
    fingerprints: set[str] = set()
    from tests.benchmarks.protocol import RunManifest

    for result_path in result_paths:
        manifest_path = result_path.with_name("result.manifest.json")
        if not manifest_path.is_file():
            raise SummaryError(f"缺少 manifest：{result_path} 旁边没有 result.manifest.json")
        relative = str(result_path.resolve().relative_to(root.resolve()))
        entry = index_entries.get(relative)
        if entry is None:
            raise SummaryError(
                f"结果文件未登记进批次索引，内容 hash 无从核对：{result_path}"
            )
        actual = file_sha256(result_path)
        if entry.get("sha256") != actual:
            raise SummaryError(
                f"结果内容 hash 与批次索引不符：{result_path}，"
                f"索引记 {entry.get('sha256')!r}，实际 {actual}"
            )
        try:
            manifest = RunManifest.from_json(
                json.loads(manifest_path.read_text(encoding="utf-8"))
            )
        except (ValueError, TypeError, KeyError) as exc:
            raise SummaryError(f"manifest 格式或派生字段无效：{manifest_path}：{exc}") from exc
        cell = json.loads(result_path.read_text(encoding="utf-8"))
        if cell.get("schema") != CELL_SCHEMA:
            raise SummaryError(f"cell schema 不是 {CELL_SCHEMA}：{result_path} 为 {cell.get('schema')!r}")
        if cell.get("phase") != phase:
            raise SummaryError(
                f"阶段不符：{result_path} 标记为 {cell.get('phase')!r}，"
                f"不能把 pilot 结果混进 {phase}"
            )
        fingerprint = cell.get("frozen_fingerprint") or entry.get("frozen_fingerprint")
        if fingerprint:
            fingerprints.add(fingerprint)
        config = manifest.benchmark_config
        dataset_seed = cell.get("dataset_seed", cell.get("seed"))
        expected_identity = {
            "batch_id": cell.get("batch_id"), "phase": phase,
            "frozen_fingerprint": fingerprint, "seed": dataset_seed,
        }
        if "dataset_seed" in cell:
            expected_identity["group_seed"] = cell.get("seed")
        drift = {key: {"cell": value, "manifest": config.get(key)}
                 for key, value in expected_identity.items() if config.get(key) != value}
        if manifest.seed != dataset_seed:
            drift["manifest.seed"] = {"cell": dataset_seed, "manifest": manifest.seed}
        if drift:
            raise SummaryError(f"cell 与 manifest 身份不一致：{result_path}：{drift}")
        if strict_confirmation and not manifest.is_official:
            raise SummaryError(
                f"confirmation cell 不是 official：{manifest_path} 缺 {manifest.missing_for_official()}"
            )
        quantized = cell.get("resolved_config", {}).get("quantization") == "w8a8_fp8"
        expected_artifact = tuple(frozen_payload.get("metadata", {}).get("artifact_triple", ()))
        if strict_confirmation and quantized and manifest.artifact_triple != expected_artifact:
            raise SummaryError(
                f"FP8 cell 的量化产物血缘不符：期望 {expected_artifact}，"
                f"实际 {manifest.artifact_triple}（{manifest_path}）"
            )
        if strict_confirmation and not quantized and manifest.artifact_triple is not None:
            raise SummaryError(f"原精度 cell 不应携带量化产物血缘：{manifest_path}")
        cell["_manifest"] = manifest.to_json()
        cell["_path"] = str(result_path)
        cells.append(cell)

    if len(fingerprints) > 1:
        raise SummaryError(f"批次内 frozen 指纹不一致，混入了不同冻结配置：{sorted(fingerprints)}")
    if strict_confirmation:
        actual_frozen = file_sha256(frozen_path)
        if fingerprints != {actual_frozen}:
            raise SummaryError(
                f"cell 的 frozen 指纹与 frozen.json 不一致：cell={sorted(fingerprints)}，"
                f"文件={actual_frozen}"
            )
        batch_ids = {cell.get("batch_id") for cell in cells}
        frozen_batch_id = frozen_payload.get("batch_id")
        if batch_ids != {frozen_batch_id}:
            raise SummaryError(
                f"cell batch_id 与 frozen.json 不一致：cell={sorted(batch_ids, key=str)}，"
                f"frozen={frozen_batch_id!r}"
            )
    cells.sort(key=lambda c: (c["table"], c["arm"], c.get("group", 0),
                              c.get("concurrency", 0), c.get("seed", 0)))
    return cells


def _rows_for(cells: Iterable[dict], table: str, *, ok_only: bool = True) -> list[dict]:
    return [c for c in cells
            if c.get("table") == table and (not ok_only or c.get("status") == "ok")]


# --- 统计 ----------------------------------------------------------------------


def _measurement(cell: dict, value_key: str) -> float:
    if value_key not in cell.get("observation", {}):
        raise SummaryError(f"cell 缺少观测量 {value_key}：{cell.get('_path', cell)}")
    value = cell["observation"][value_key]
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise SummaryError(f"观测量 {value_key} 不是数值：{value!r}（{cell.get('_path')}）")
    value = float(value)
    if not math.isfinite(value):
        raise SummaryError(f"观测量 {value_key} 非有限：{value!r}（{cell.get('_path')}）")
    if value <= 0.0:
        raise SummaryError(f"观测量 {value_key} 非正：{value!r}（{cell.get('_path')}）")
    return value


def _index_by_pair_key(rows: Sequence[dict], arm: str, spec: TableSpec) -> dict[tuple, dict]:
    indexed: dict[tuple, dict] = {}
    for row in rows:
        if row.get("arm") != arm:
            continue
        key = tuple(row.get(k) for k in spec.pair_keys)
        if key in indexed:
            raise SummaryError(
                f"{spec.name} 的 {arm} 出现重复配对键 {dict(zip(spec.pair_keys, key))}："
                f"{indexed[key].get('_path')} 与 {row.get('_path')}"
            )
        indexed[key] = row
    return indexed


def _paired_values(rows, *, table, baseline_arm, arm, value_key=None):
    spec = TABLES[table]
    value_key = value_key or spec.value_key
    table_rows = _rows_for(rows, table)
    base = _index_by_pair_key(table_rows, baseline_arm, spec)
    treat = _index_by_pair_key(table_rows, arm, spec)
    if set(base) != set(treat):
        missing = sorted(set(base) ^ set(treat))
        raise SummaryError(
            f"{table} 的 {baseline_arm} 与 {arm} 配对缺失：{missing} 只在一侧出现；"
            "不允许丢掉单侧样本后继续统计"
        )
    if not base:
        raise SummaryError(f"{table} 的 {baseline_arm}/{arm} 没有任何配对样本")
    pairs = []
    for key in sorted(base, key=lambda k: tuple((v is None, v) for v in k)):
        pairs.append({
            "key": dict(zip(spec.pair_keys, key)),
            "baseline": _measurement(base[key], value_key),
            "treatment": _measurement(treat[key], value_key),
        })
    return spec, value_key, pairs


def paired_median_reduction(rows, *, table, baseline_arm, arm, value_key=None) -> dict:
    """逐对降幅的中位数（百分比，正数表示 treatment 更小）。

    先配对再取中位数，不是「两个中位数相除」：组间波动会让后者在同一批数据上给出
    完全不同的答案，而组内配对才是这批样本真正控制住的东西。
    """
    _spec, value_key, pairs = _paired_values(rows, table=table, baseline_arm=baseline_arm,
                                             arm=arm, value_key=value_key)
    reductions = [(p["baseline"] - p["treatment"]) / p["baseline"] * 100.0 for p in pairs]
    return {
        "statistic": "paired_median_reduction_pct",
        "value_key": value_key,
        "baseline_arm": baseline_arm,
        "arm": arm,
        "reduction_pct": median(reductions),
        "n_pairs": len(pairs),
        "per_pair_reduction_pct": reductions,
        "baseline_median": median(p["baseline"] for p in pairs),
        "treatment_median": median(p["treatment"] for p in pairs),
    }


def paired_median_ratio(rows, *, table, baseline_arm, arm, value_key=None) -> dict:
    """逐对比值的中位数（treatment / baseline）。"""
    _spec, value_key, pairs = _paired_values(rows, table=table, baseline_arm=baseline_arm,
                                             arm=arm, value_key=value_key)
    ratios = [p["treatment"] / p["baseline"] for p in pairs]
    # speedup 单独逐对求中位数，而不是对 ratio 取倒数：偶数样本时中位数是两个中间值
    # 的平均，`median(1/x)` 与 `1/median(x)` 并不相等，headline 必须用自己的口径算。
    speedups = [p["baseline"] / p["treatment"] for p in pairs]
    return {
        "statistic": "paired_median_ratio",
        "value_key": value_key,
        "baseline_arm": baseline_arm,
        "arm": arm,
        "ratio": median(ratios),
        "speedup": median(speedups),
        "n_pairs": len(pairs),
        "per_pair_ratio": ratios,
        "per_pair_speedup": speedups,
        "baseline_median": median(p["baseline"] for p in pairs),
        "treatment_median": median(p["treatment"] for p in pairs),
    }


def table_a_tpot_ratios(rows, *, table: str = "tableA_tpot") -> dict[str, dict]:
    """Table A 的每一档都对 BF16 求比值，绝不对上一行。

    对上一行会让第三档的数字变成「相对第二档」，读者却会按表头理解成「相对 BF16」；
    这是同一张表里最容易被误读、也最容易被误写的一处。
    """
    spec = TABLES[table]
    baseline = spec.baseline_arm
    out: dict[str, dict] = {}
    for arm in spec.arms:
        if arm == baseline:
            base_rows = [r for r in _rows_for(rows, table) if r.get("arm") == baseline]
            values = [_measurement(r, spec.value_key) for r in base_rows]
            if not values:
                raise SummaryError(f"{table} 缺少基线 {baseline} 的样本")
            out[arm] = {"ratio_vs_bf16": 1.0, "median": median(values), "n_pairs": len(values)}
            continue
        paired = paired_median_ratio(rows, table=table, baseline_arm=baseline, arm=arm)
        out[arm] = {
            "ratio_vs_bf16": paired["ratio"],
            "median": paired["treatment_median"],
            "n_pairs": paired["n_pairs"],
        }
    return out


# --- 可比性 --------------------------------------------------------------------


def check_comparability(cells, table: str) -> list[str]:
    """返回该表的非目标配置差异清单（空表示可比）。

    白名单之外的任何字段只要在臂之间不一致就是违规——包括 `num_kvcache_blocks`
    这种「观测到的」量：两臂拿到的实际 KV 容量不同，它们比的就不是同一件事。
    """
    spec = TABLES[table]
    rows = _rows_for(cells, table, ok_only=False)
    if not rows:
        return []
    violations: list[str] = []
    paired_units: dict[tuple, list[dict]] = {}
    for row in rows:
        pair = tuple(row.get(key) for key in spec.pair_keys)
        paired_units.setdefault(pair, []).append(row)

    # allocator 容量允许随冷启动组轻微波动；公平性要求的是同一个 paired unit 内
    # 除目标轴外一致，不能把跨组波动误判成臂间配置差异。
    keys = sorted({k for row in rows for k in row.get("resolved_config", {})})
    for pair, unit in paired_units.items():
        for key in keys:
            if key in spec.allowed_diff_fields:
                continue
            seen: dict[str, list[str]] = {}
            for row in unit:
                value = json.dumps(row.get("resolved_config", {}).get(key), sort_keys=True,
                                   ensure_ascii=False)
                seen.setdefault(value, []).append(row.get("arm", "?"))
            if len(seen) > 1:
                detail = "；".join(
                    f"{value} ← {sorted(set(arms))}" for value, arms in sorted(seen.items())
                )
                violations.append(
                    f"{table} 配对 {dict(zip(spec.pair_keys, pair))} 的非目标字段 {key} "
                    f"在臂之间不一致：{detail}"
                )

    # 每个配对单元必须使用同一 workload、trace 与运行环境。配置白名单只能约束
    # resolved Config，不能发现某一臂换了请求表或换了源码 revision。
    for pair, unit in paired_units.items():
        identities = {
            "workload": {json.dumps(row.get("workload", {}), sort_keys=True, ensure_ascii=False)
                         for row in unit},
            "dataset_fingerprint": {
                row.get("_manifest", {}).get("dataset_fingerprint", "") for row in unit},
            "git_revision": {row.get("_manifest", {}).get("git_revision", "") for row in unit},
            "gpu_name": {row.get("_manifest", {}).get("gpu_name", "") for row in unit},
            "compile_mode": {json.dumps(row.get("compile_mode", {}), sort_keys=True)
                             for row in unit},
        }
        for name, values in identities.items():
            if len(values) > 1:
                violations.append(
                    f"{table} 配对 {dict(zip(spec.pair_keys, pair))} 的 {name} 不一致："
                    f"{sorted(values)}"
                )

    for equal_arms in spec.capacity_equal_arms:
        for pair, unit in paired_units.items():
            blocks = {
                row.get("arm"): row.get("resolved_config", {}).get("num_kvcache_blocks")
                for row in unit if row.get("arm") in equal_arms
            }
            if set(blocks) != set(equal_arms):
                continue  # 缺臂由完整性门禁单独报告，避免在此重复噪声。
            distinct = {value for value in blocks.values() if value is not None}
            if len(distinct) > 1:
                violations.append(
                    f"{table} 配对 {dict(zip(spec.pair_keys, pair))} 的 {list(equal_arms)} "
                    f"必须拿到相同的实际 KV 容量，实际 {blocks}；"
                    "这几臂之间的容量差不是方案成本，是不公平对照"
                )
    return violations


# --- 汇总 ----------------------------------------------------------------------


def _absolute_stats(values: Sequence[float], *, allow_zero: bool = False) -> dict[str, float | int]:
    if not values:
        raise SummaryError("没有可汇总的样本")
    checked = []
    for value in values:
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise SummaryError(f"绝对量含非法样本：{value!r}")
        numeric = float(value)
        invalid_sign = numeric < 0 if allow_zero else numeric <= 0
        if not math.isfinite(numeric) or invalid_sign:
            raise SummaryError(f"绝对量含非法样本：{value!r}")
        checked.append(numeric)
    return {"median": median(checked), "min": min(checked), "max": max(checked), "n": len(checked)}


def _base_entry(cells: list[dict], table: str, blockers: list[str]) -> tuple[dict, list[dict]]:
    spec = TABLES[table]
    rows = _rows_for(cells, table, ok_only=False)
    entry: dict[str, Any] = {"arms": {}, "n_cells": len(rows)}
    if not rows:
        blockers.append(f"{table} 没有任何 cell")
        return entry, rows
    failed = [row for row in rows if row.get("status") != "ok"]
    entry["failed_cells"] = [
        {"arm": row.get("arm"), "group": row.get("group"),
         "concurrency": row.get("concurrency"), "status": row.get("status"),
         "path": row.get("_path")} for row in failed
    ]
    blockers.extend(
        f"{table}/{row.get('arm')} group={row.get('group')} "
        f"concurrency={row.get('concurrency')} 未成功（status={row.get('status')!r}）"
        for row in failed
    )
    violations = check_comparability(cells, table)
    entry["comparability_violations"] = violations
    blockers.extend(violations)
    present = {row.get("arm") for row in rows}
    missing = [arm for arm in spec.arms if arm not in present]
    entry["missing_arms"] = missing
    if missing:
        blockers.append(f"{table} 缺臂：{missing}")
    return entry, rows


def _summarize_decode_table(cells: list[dict], table: str, blockers: list[str],
                            sample_gate: list[str] | None = None) -> dict:
    gate = blockers if sample_gate is None else sample_gate
    spec = TABLES[table]
    entry, rows = _base_entry(cells, table, blockers)
    concurrencies = sorted({int(row.get("concurrency", 0)) for row in rows})
    expected = list(spec.concurrencies)
    if concurrencies != expected:
        blockers.append(f"{table} 的并发档必须是 {expected}，实际 {concurrencies}")
    entry["concurrency"] = {}
    for concurrency in concurrencies:
        selected = [row for row in cells
                    if row.get("table") == table and row.get("concurrency") == concurrency]
        arm_stats = {}
        for arm in spec.arms:
            arm_rows = [row for row in selected if row.get("arm") == arm and row.get("status") == "ok"]
            try:
                absolute = _absolute_stats([
                    _measurement(row, spec.value_key) for row in arm_rows
                ])
            except SummaryError as exc:
                blockers.append(f"{table}/{arm}/C={concurrency} 绝对量失败：{exc}")
                continue
            result: dict[str, Any] = {"absolute": absolute}
            if arm != spec.baseline_arm:
                try:
                    paired = (paired_median_reduction(
                        selected, table=table, baseline_arm=spec.baseline_arm, arm=arm)
                              if spec.statistic == "reduction" else paired_median_ratio(
                                  selected, table=table, baseline_arm=spec.baseline_arm, arm=arm))
                    result["paired"] = paired
                    if paired["n_pairs"] < spec.min_pairs:
                        gate.append(
                            f"{table}/{arm}/C={concurrency} 样本不足："
                            f"{paired['n_pairs']} 对，门槛 {spec.min_pairs}"
                        )
                except SummaryError as exc:
                    blockers.append(f"{table}/{arm}/C={concurrency} 配对失败：{exc}")
            arm_stats[arm] = result
            for row in arm_rows:
                if row.get("observation", {}).get("preemptions") not in (0, None):
                    blockers.append(f"{table}/{arm}/C={concurrency} 计时窗口发生抢占")
        entry["concurrency"][str(concurrency)] = {"arms": arm_stats}
    return entry


def _table2_request_slo(request: dict, workload: dict) -> bool:
    if request.get("timed_out") is True or request.get("completed") is not True:
        return False
    ttft = request.get("ttft_s")
    tpot = request.get("request_tpot_s")
    if not isinstance(ttft, (int, float)) or isinstance(ttft, bool) or not math.isfinite(ttft):
        return False
    if not isinstance(tpot, (int, float)) or isinstance(tpot, bool) or not math.isfinite(tpot):
        return False
    return ttft * 1000 <= float(workload["slo_ttft_ms"]) \
        and tpot * 1000 <= float(workload["slo_tpot_ms"])


def _summarize_table2(cells: list[dict], blockers: list[str],
                      sample_gate: list[str] | None = None) -> dict:
    """按 scenario × arm 合并 Table 2 的逐请求 cohort，绝不把 S1/S2 混入同一池。"""
    from tests.benchmarks.serving_metrics import quantile, wilson_interval

    gate = blockers if sample_gate is None else sample_gate
    table = "table2"
    spec = TABLES[table]
    entry, rows = _base_entry(cells, table, blockers)
    entry["scenarios"] = {}
    scenarios = sorted({str(row.get("scenario", "")) for row in rows})

    for scenario in scenarios:
        scenario_rows = [row for row in rows if str(row.get("scenario", "")) == scenario]
        label = scenario or "default"
        scenario_entry: dict[str, Any] = {"arms": {}, "paired_per_seed": []}
        for arm in spec.arms:
            arm_rows = [row for row in scenario_rows
                        if row.get("arm") == arm and row.get("status") == "ok"]
            seeds = [row.get("seed") for row in arm_rows]
            if len(seeds) != len(set(seeds)):
                blockers.append(f"table2/{label}/{arm} 出现重复 seed：{seeds}")
            requests: list[dict] = []
            per_seed: list[dict[str, Any]] = []
            measurement_s = 0.0
            for row in arm_rows:
                observation = row.get("observation", {})
                cohort = observation.get("cohort")
                expected = observation.get("cohort_requests")
                seed = row.get("seed")
                if not isinstance(cohort, list) or len(cohort) != expected:
                    blockers.append(
                        f"table2/{label}/{arm}/seed={seed} 的逐请求 cohort 不完整："
                        f"期望 {expected}，实际 {None if not isinstance(cohort, list) else len(cohort)}"
                    )
                    continue
                measurement_s += float(row.get("workload", {}).get("measurement_duration_s", 0.0))
                if len(cohort) < 100:
                    gate.append(f"table2/{label}/{arm}/seed={seed} 仅 {len(cohort)} 请求，门槛 100")
                request_ids = [request.get("request_id") for request in cohort]
                if len(request_ids) != len(set(request_ids)) or any(value is None for value in request_ids):
                    blockers.append(f"table2/{label}/{arm}/seed={seed} 的 request_id 缺失或重复")
                recomputed_slo = [_table2_request_slo(request, row.get("workload", {}))
                                  for request in cohort]
                mismatches = [index for index, (request, actual) in enumerate(
                    zip(cohort, recomputed_slo)
                ) if request.get("slo_ok") is not actual]
                if mismatches:
                    blockers.append(
                        f"table2/{label}/{arm}/seed={seed} 的逐请求 SLO/timeout 状态不一致："
                        f"{mismatches[:10]}"
                    )
                prefill_values = [request.get("executed_prefill_tokens") for request in cohort]
                if not all(isinstance(value, int) and not isinstance(value, bool) and value >= 0
                           for value in prefill_values):
                    blockers.append(f"table2/{label}/{arm}/seed={seed} 的 cohort prefill 账含缺失或负值")
                else:
                    total = sum(prefill_values)
                    if observation.get("executed_prefill_tokens_total") != total:
                        blockers.append(f"table2/{label}/{arm}/seed={seed} 的 cohort prefill 总量不一致")
                    reported_mean = observation.get("prefill_tokens_executed")
                    if not isinstance(reported_mean, (int, float)) or not math.isclose(
                            float(reported_mean), total / len(cohort), rel_tol=1e-12):
                        blockers.append(f"table2/{label}/{arm}/seed={seed} 的 cohort prefill 均值不一致")
                actual_slo = sum(recomputed_slo)
                if observation.get("slo_ok") != actual_slo or observation.get("slo_total") != len(cohort):
                    blockers.append(f"table2/{label}/{arm}/seed={seed} 的 SLO 汇总与逐请求状态不一致")
                if observation.get("prefill_accounting_mismatches") != 0:
                    blockers.append(f"table2/{label}/{arm}/seed={seed} 的 prefill 总账不一致")
                for counter in ("preemptions", "swap_preemptions"):
                    if observation.get(counter) != 0:
                        blockers.append(
                            f"table2/{label}/{arm}/seed={seed} 的 measurement {counter} "
                            f"必须为 0，实际 {observation.get(counter)!r}"
                        )
                requests.extend({**request, "slo_ok": actual}
                                for request, actual in zip(cohort, recomputed_slo))
                allocation = observation.get("hybrid_state_allocation", {})
                checkpoint_slots = allocation.get("checkpoint_slots", 0) \
                    if isinstance(allocation, dict) else 0
                checkpoint_bytes = allocation.get("checkpoint_bytes", 0) \
                    if isinstance(allocation, dict) else 0
                checkpoint_state_bytes = (
                    checkpoint_bytes // checkpoint_slots
                    if isinstance(checkpoint_slots, int) and checkpoint_slots > 0
                    and isinstance(checkpoint_bytes, int) and checkpoint_bytes % checkpoint_slots == 0
                    else 0
                )
                host_measurement = observation.get("host_checkpoint_windows") or {}
                host_measurement = host_measurement.get("measurement", {}) \
                    if isinstance(host_measurement, dict) else {}
                per_seed.append({
                    "seed": seed, "requests": len(cohort),
                    "ttft_p95_s": _measurement(row, spec.value_key),
                    "preemptions": observation.get("preemptions"),
                    "swap_preemptions": observation.get("swap_preemptions"),
                    "gpu_checkpoint_windows": observation.get("gpu_checkpoint_windows"),
                    "host_checkpoint_windows": observation.get("host_checkpoint_windows"),
                    "gpu_checkpoint_seed_delta": observation.get("gpu_checkpoint_seed_delta"),
                    "host_checkpoint_seed_delta": observation.get("host_checkpoint_seed_delta"),
                    "checkpoint_state_bytes": checkpoint_state_bytes,
                    "host_d2h_measurement_bytes": int(host_measurement.get("published", 0) or 0)
                    * checkpoint_state_bytes,
                    "host_h2d_measurement_bytes": int(host_measurement.get("completed", 0) or 0)
                    * checkpoint_state_bytes,
                })
            if len(requests) < 1000:
                gate.append(f"table2/{label}/{arm} 聚合仅 {len(requests)} 请求，门槛 1000")
            if not requests:
                continue
            prefill = [request.get("executed_prefill_tokens") for request in requests]
            if any(not isinstance(value, int) or isinstance(value, bool) or value < 0 for value in prefill):
                blockers.append(f"table2/{label}/{arm} 的逐请求 prefill 账含缺失或负值")
                continue
            ttft = [float(request["ttft_s"]) for request in requests
                    if isinstance(request.get("ttft_s"), (int, float))
                    and not isinstance(request.get("ttft_s"), bool)
                    and math.isfinite(float(request["ttft_s"]))]
            tpot = [float(request["request_tpot_s"]) for request in requests
                    if isinstance(request.get("request_tpot_s"), (int, float))
                    and not isinstance(request.get("request_tpot_s"), bool)
                    and math.isfinite(float(request["request_tpot_s"]))]
            if len(ttft) != len(requests) or len(tpot) != len(requests):
                blockers.append(f"table2/{label}/{arm} 的 TTFT/TPOT 含缺失或非有限样本")
            slo_ok = sum(request.get("slo_ok") is True for request in requests)
            ci_low, ci_high = wilson_interval(slo_ok, len(requests))
            timed_out = sum(request.get("timed_out") is True for request in requests)
            incomplete = sum(request.get("completed") is not True for request in requests)
            if timed_out or incomplete:
                blockers.append(
                    f"table2/{label}/{arm} measurement 含超时/未完成：{timed_out}/{incomplete}"
                )
            if measurement_s <= 0:
                blockers.append(f"table2/{label}/{arm} 缺少 measurement_duration_s，无法计算达标吞吐")
            scenario_entry["arms"][arm] = {
                "seeds": seeds, "per_seed": sorted(per_seed, key=lambda item: item["seed"]),
                "requests": len(requests), "timed_out": timed_out, "incomplete": incomplete,
                "measurement_duration_s": measurement_s,
                "goodput_req_s": slo_ok / measurement_s if measurement_s > 0 else None,
                "prefill_tokens_per_request": sum(prefill) / len(requests),
                "ttft_p50_s": quantile(ttft, 50), "ttft_p95_s": quantile(ttft, 95),
                "ttft_p99_s": quantile(ttft, 99),
                "request_tpot_p50_s": quantile(tpot, 50),
                "request_tpot_p99_s": quantile(tpot, 99),
                "slo_ok": slo_ok, "slo_total": len(requests),
                "slo_attainment": slo_ok / len(requests),
                "slo_ci_low": ci_low, "slo_ci_high": ci_high,
            }
        if all(arm in scenario_entry["arms"] for arm in spec.arms):
            try:
                paired = paired_median_reduction(
                    scenario_rows, table=table, baseline_arm=spec.baseline_arm,
                    arm="host_async", value_key=spec.value_key,
                )
                scenario_entry["paired"] = paired
                if paired["n_pairs"] < 3:
                    gate.append(f"table2/{label}/host_async 仅 {paired['n_pairs']} 对，门槛 3")
                baseline = {item["seed"]: item for item in scenario_entry["arms"]["gpu_only"]["per_seed"]}
                treatment = {item["seed"]: item for item in scenario_entry["arms"]["host_async"]["per_seed"]}
                for seed in sorted(set(baseline) & set(treatment)):
                    base_p95 = baseline[seed]["ttft_p95_s"]
                    host_p95 = treatment[seed]["ttft_p95_s"]
                    scenario_entry["paired_per_seed"].append({
                        "seed": seed, "gpu_only_ttft_p95_s": base_p95,
                        "host_async_ttft_p95_s": host_p95,
                        "reduction_pct": (base_p95 - host_p95) / base_p95 * 100.0,
                    })
            except SummaryError as exc:
                blockers.append(f"table2/{label}/host_async 配对失败：{exc}")
        entry["scenarios"][scenario] = scenario_entry
    try:
        paired_all = paired_median_reduction(
            rows, table=table, baseline_arm=spec.baseline_arm, arm="host_async",
            value_key=spec.value_key,
        )
        entry["paired_all_scenarios"] = paired_all
        if paired_all["n_pairs"] < spec.min_pairs:
            gate.append(f"table2/host_async 仅 {paired_all['n_pairs']} 对，门槛 {spec.min_pairs}")
    except SummaryError as exc:
        blockers.append(f"table2/host_async 全场景配对失败：{exc}")
    return entry


def _summarize_table3(cells: list[dict], blockers: list[str],
                      sample_gate: list[str] | None = None) -> dict:
    gate = blockers if sample_gate is None else sample_gate
    table = "table3"
    spec = TABLES[table]
    entry, rows = _base_entry(cells, table, blockers)
    # recompute 不参与逐 token 一致性门禁：它重新 prefill 走 chunk kernel，且另一条
    # 请求被抢占后本请求的 decode 批结构也随之改变，与 no_preempt 逐位等价从不是它的
    # 设计保证——`benchmark/correctness.py`（6ebfb56c）与 `orchestrator._validate_
    # table3_harness_group` 都已把这条比较改成只记录不否决，这里补齐同一政策。
    bad = [row for row in _rows_for(cells, table)
           if row.get("arm") != "recompute"
           and row.get("observation", {}).get(spec.correctness_key) is not True]
    entry["correctness_failures"] = [
        {"arm": row.get("arm"), "group": row.get("group"), "path": row.get("_path")}
        for row in bad
    ]
    if bad:
        blockers.append(f"table3 的逐 token 一致性门禁未通过：{sorted({r.get('arm') for r in bad})}")
    for arm in spec.arms:
        arm_rows = [row for row in rows if row.get("arm") == arm and row.get("status") == "ok"]
        arm_entry: dict[str, Any] = {
            "wall_s": _absolute_stats([row["observation"]["wall_s"] for row in arm_rows]),
            "recomputed_prefill_tokens": _absolute_stats([
                row["observation"]["recomputed_prefill_tokens"] for row in arm_rows
            ], allow_zero=True),
        }
        if arm not in spec.reference_arms:
            arm_entry["stall_s"] = _absolute_stats([
                _measurement(row, "stall_s") for row in arm_rows
            ])
        if arm != spec.baseline_arm and arm not in spec.reference_arms:
            paired = paired_median_ratio(cells, table=table,
                                         baseline_arm=spec.baseline_arm, arm=arm)
            arm_entry["paired"] = paired
            if paired["n_pairs"] < spec.min_pairs:
                gate.append(f"table3/{arm} 仅 {paired['n_pairs']} 对，门槛 {spec.min_pairs}")
        entry["arms"][arm] = arm_entry
    return entry


def _summarize_table_a_absolute(cells: list[dict], table: str, blockers: list[str],
                                sample_gate: list[str] | None = None) -> dict:
    gate = blockers if sample_gate is None else sample_gate
    spec = TABLES[table]
    entry, rows = _base_entry(cells, table, blockers)
    baseline_median = None
    key = spec.value_key
    for arm in spec.arms:
        arm_rows = [row for row in rows if row.get("arm") == arm and row.get("status") == "ok"]
        values = [_measurement(row, key) for row in arm_rows]
        stats = _absolute_stats(values)
        if len(values) < spec.min_pairs:
            gate.append(f"{table}/{arm} 仅 {len(values)} 个样本，门槛 {spec.min_pairs}")
        if arm == spec.baseline_arm:
            baseline_median = stats["median"]
        entry["arms"][arm] = {"absolute": stats}
        if table == "tableA_capacity":
            entry["arms"][arm]["weight_gib"] = _absolute_stats([
                row["observation"]["weight_gib"] for row in arm_rows
            ])
    if baseline_median is not None:
        for arm in spec.arms:
            if arm in entry["arms"]:
                entry["arms"][arm]["ratio_vs_bf16"] = (
                    entry["arms"][arm]["absolute"]["median"] / baseline_median
                )
    return entry


def _range_text(values: Iterable[int]) -> str:
    unique = sorted(set(int(value) for value in values))
    if not unique:
        return "n/a"
    return f"{unique[0]:,}" if len(unique) == 1 else f"{unique[0]:,}–{unique[-1]:,}"


def _mib(value: int) -> str:
    return f"{value / 2**20:.1f} MiB"


def _build_table0_rows(frozen: dict, cells: list[dict]) -> list[list[str]]:
    matrix = frozen.get("matrix", {})
    workload = frozen.get("workload", {})
    metadata = frozen.get("metadata", {})
    stack = metadata.get("execution_stack", {})

    def rows(table: str, arm: str | None = None) -> list[dict]:
        return [cell for cell in cells if cell.get("table") == table
                and (arm is None or cell.get("arm") == arm)]

    def blocks(table: str, arm: str | None = None) -> str:
        return _range_text(
            cell["resolved_config"]["num_kvcache_blocks"] for cell in rows(table, arm)
            if cell.get("status") == "ok"
        )

    t1 = matrix.get("table1", {})
    t2 = matrix.get("table2", {})
    t2w = {**workload, **t2.get("workload", {})}
    t3 = matrix.get("table3", {})
    t3w = {**workload, **t3.get("workload", {})}
    capa = matrix.get("tableA_capacity", {})
    ppl = matrix.get("tableA_ppl", {})
    tpot = matrix.get("tableA_tpot", {})
    common_stack = (
        f"Qwen3.5-4B; {stack.get('quantization')}; KV={stack.get('kvcache_dtype')} / "
        f"block {stack.get('kvcache_block_size')}; attention={stack.get('attention_backend')}; "
        f"GEMM={stack.get('w8a8_fp8_gemm_backend')}; producer={stack.get('w8a8_fp8_producer_backend')}; "
        f"TP={metadata.get('tensor_parallel_size')}"
    )
    table_rows = [
        ["Public FP8 stack", common_stack],
        ["Table 1 protocol",
         f"synthetic identical-token prompts; {workload.get('prompt_tokens')} / "
         f"{workload.get('output_tokens')} tokens; "
         f"C={'/'.join(str(c) for c in t1.get('concurrency', TABLES['table1'].concurrencies))}; "
         f"{t1.get('groups')} paired groups; "
         f"randomized arm order; prefix cache off; "
         f"GPU util={t1.get('engine_overrides', {}).get('gpu_memory_utilization')}; "
         f"KV blocks={blocks('table1')}"],
        ["Table 2 protocol",
         f"scenarios=" + ", ".join(
             f"{name}: {spec.get('revisit_docs')} docs"
             for name, spec in t2.get("scenarios", {}).items()
         ) + f"; shared prefix={t2w.get('revisit_prefix_tokens')}; "
         f"{t2w.get('prompt_tokens')} / {t2w.get('output_tokens')} tokens; "
         f"revisit={t2w.get('revisit_pattern')}; Poisson {t2w.get('offered_rate_req_s')} req/s; "
         f"warmup/measure/drain={int(t2w.get('warmup_duration_s', 0))}/"
         f"{int(t2w.get('measurement_duration_s', 0))}/{int(t2w.get('drain_timeout_s', 0))} s × "
         f"{t2.get('groups')} seeds; SLO TTFT/TPOT={t2w.get('slo_ttft_ms')}/"
         f"{t2w.get('slo_tpot_ms')} ms; max_len/batched/seqs={t2w.get('max_model_len')}/"
         f"{t2w.get('max_num_batched_tokens')}/{t2w.get('max_num_seqs')}; GPU util="
         f"{t2.get('engine_overrides', {}).get('gpu_memory_utilization')}; cache interval/slots="
         f"{t2.get('engine_overrides', {}).get('hybrid_state_cache_interval')}/"
         f"{t2.get('engine_overrides', {}).get('hybrid_state_cache_slots')}; host="
         f"{t2.get('engine_overrides', {}).get('hybrid_state_host_bytes', 0) / 2**30:.0f} GiB; "
         f"staging={t2.get('engine_overrides', {}).get('hybrid_state_host_staging_slots')} "
         f"(额外 HBM 见 Actual 行); KV blocks 钉死="
         f"{t2.get('engine_overrides', {}).get('num_kvcache_blocks')}，resolved GPU/host="
         f"{blocks('table2', 'gpu_only')}/{blocks('table2', 'host_async')}"],
        ["Table 3 protocol",
         f"2 deterministic requests (prompt seed 20260908), "
         f"{t3w.get('context')} / {t3w.get('decode_tokens')} tokens; "
         f"batched={t3w.get('max_num_batched_tokens')}; warmup={t3w.get('warmup_passes')}; "
         f"events={t3w.get('trace_events')}; {t3.get('groups')} paired groups; "
         f"GPU util={t3.get('engine_overrides', {}).get('gpu_memory_utilization')}; "
         f"swap host={t3.get('engine_overrides_by_arm', {}).get('hybrid_swap', {}).get('hybrid_swap_host_bytes', 0) / 2**30:.0f} GiB; "
         f"KV blocks={blocks('table3')}"],
        ["Table A protocols",
         f"capacity: util={capa.get('engine_overrides', {}).get('gpu_memory_utilization')}, "
         f"max_len/batched/seqs={capa.get('engine_overrides', {}).get('max_model_len')}/"
         f"{capa.get('engine_overrides', {}).get('max_num_batched_tokens')}/"
         f"{capa.get('engine_overrides', {}).get('max_num_seqs')}, {capa.get('groups')} cold builds; "
         f"TPOT: synthetic {workload.get('prompt_tokens')}/{workload.get('output_tokens')}, C=1/8, "
         f"util={tpot.get('engine_overrides', {}).get('gpu_memory_utilization')}, "
         f"{tpot.get('groups')} paired groups; PPL: WikiText-2 test, "
         f"util={ppl.get('engine_overrides', {}).get('gpu_memory_utilization')}, prefix off, "
         f"ctx/stride/chunk={ppl.get('workload', {}).get('context_length')}/"
         f"{ppl.get('workload', {}).get('stride')}/{ppl.get('workload', {}).get('cache_chunk_size')}"],
    ]
    # 预算是请求值；以下逐臂行来自已构建引擎的 resolved config 和真实 tensor allocation。
    for table in ("table1", "table2", "table3", "tableA_capacity", "tableA_tpot",
                  "tableA_ppl"):
        for arm in sorted({cell["arm"] for cell in rows(table)}):
            arm_rows = [cell for cell in rows(table, arm) if cell.get("status") == "ok"]
            allocations = [cell.get("observation", {}).get("hybrid_state_allocation", {})
                           for cell in arm_rows]
            allocations = [item for item in allocations if item]
            if not allocations:
                continue
            fields = ("active_slots", "active_bytes", "checkpoint_slots", "checkpoint_bytes",
                      "host_checkpoint_slots", "host_bytes", "staging_slots", "staging_bytes")
            allocation_text = "; ".join(
                f"{name}={_range_text(item[name] for item in allocations)}"
                + (f" ({_mib(max(item[name] for item in allocations))} max)"
                   if name.endswith("bytes") else "")
                for name in fields
            )
            resolved = [cell.get("resolved_config", {}) for cell in arm_rows]
            budget_text = "; ".join(
                f"{name}={_range_text(item[name] for item in resolved if name in item)}"
                for name in ("max_model_len", "max_num_batched_tokens", "max_num_seqs",
                             "num_kvcache_blocks")
            )
            table_rows.append([f"Actual {table}/{arm}", f"{budget_text}; {allocation_text}"])
    return table_rows


def _cell_label(cell: dict) -> str:
    scenario = f" scenario={cell.get('scenario')}" if cell.get("scenario") else ""
    return (f"{cell.get('table')}/{cell.get('arm')} group={cell.get('group')} "
            f"concurrency={cell.get('concurrency')}{scenario}")


def _worker_directory(batch_dir: Path, cell: dict) -> Path:
    table = cell["table"]
    root = batch_dir / "workdir" / cell["phase"] / table
    if table == "table3":
        harness = {"no_preempt": "A", "recompute": "B",
                   "sync_swap": "C", "hybrid_swap": "D"}[cell["arm"]]
        recovery = "recompute" if harness in "AB" else "hybrid_swap"
        return root / f"g{cell['group']}" / recovery
    parts = [cell["arm"]]
    for key in TABLES[table].pair_keys:
        parts.append(f"{key[0]}{cell[key]}")
    return root / "-".join(parts)


def _validate_correctness_evidence(batch_dir: Path, frozen: dict) -> list[str]:
    errors = []
    metadata = frozen.get("metadata", {})
    try:
        from benchmark import correctness as rfcorrect
        from benchmark.orchestrator import FrozenBatch, verify_frozen_correctness

        verify_frozen_correctness(
            FrozenBatch(
                batch_id=frozen["batch_id"], models=frozen["models"],
                workload=frozen["workload"], matrix=frozen["matrix"],
                metadata=metadata,
            ),
            repo_root=batch_dir.parents[3],
        )
        verdict_path = batch_dir.parents[3] / metadata["correctness_verdict"]
        correctness_cells = load_cells(verdict_path.parent, phase=rfcorrect.CORRECTNESS_PHASE)
        for cell in correctness_cells:
            label = _cell_label(cell)
            if cell.get("compile_mode", {}).get("torch_compile_disable") != "0":
                errors.append(f"correctness {label} 未使用 frozen compile 模式")
            worker_arm = cell["arm"]
            if cell["table"] == rfcorrect.CASE_SWAP:
                worker_arm = ("recompute" if cell["arm"] in ("no_preempt", "recompute")
                              else "hybrid_swap")
            workdir = verdict_path.parent / "workdir" / rfcorrect.CORRECTNESS_PHASE \
                / cell["table"] / worker_arm
            for stream in ("stdout", "stderr"):
                try:
                    if (workdir / f"{stream}.log").read_text(encoding="utf-8") \
                            != cell.get(stream, ""):
                        errors.append(f"correctness {label} 的 {stream}.log 不一致")
                except OSError as exc:
                    errors.append(f"correctness {label} 缺 {stream}.log：{exc}")
    except (OSError, TypeError, ValueError, KeyError, RuntimeError) as exc:
        errors.append(f"correctness evidence 校验失败：{exc}")
    return errors


def _validate_expected_cells(frozen: dict, cells: list[dict],
                             tables: Sequence[str] | None = None) -> list[str]:
    from benchmark.orchestrator import (
        GROUP_TABLES, FrozenBatch, build_cell_requests, build_table3_groups,
    )

    frozen_batch = FrozenBatch(
        batch_id=frozen["batch_id"], models=frozen["models"],
        workload=frozen["workload"], matrix=frozen["matrix"],
        metadata=frozen.get("metadata", {}),
    )
    selected_tables = set(tables) if tables is not None else set(frozen_batch.matrix)
    unknown = selected_tables - set(frozen_batch.matrix)
    if unknown:
        return [f"strict render 请求的表不在 frozen matrix：{sorted(unknown)}"]
    cell_tables = tuple(table for table in frozen_batch.matrix
                        if table in selected_tables and table not in GROUP_TABLES)
    expected = {
        (request.table, request.arm, request.group, request.concurrency, request.seed,
         request.scenario)
        for request in build_cell_requests(frozen_batch, cell_tables)
    }
    if "table3" in selected_tables:
        for group in build_table3_groups(frozen_batch):
            expected.update({
                ("table3", arm, group.group, 0, group.seed, "")
                for arm in ("no_preempt", "recompute", "sync_swap", "hybrid_swap")
            })
    actual_list = [
        (cell.get("table"), cell.get("arm"), cell.get("group"),
         cell.get("concurrency"), cell.get("seed"), cell.get("scenario", ""))
        for cell in cells
    ]
    actual = set(actual_list)
    errors = []
    if len(actual) != len(actual_list):
        duplicates = sorted(identity for identity in actual if actual_list.count(identity) > 1)
        errors.append(f"confirmation 含重复 cell identity：{duplicates}")
    if actual != expected:
        errors.append(
            f"confirmation cell 集合不完整：missing={sorted(expected - actual)}，"
            f"unexpected={sorted(actual - expected)}"
        )
    return errors


def _validate_table2_session(raw_cell: dict, expected_request) -> None:
    """从 frozen arrival plan 独立验证 raw records 的请求集合、窗口和 prefill 总账。"""
    from tests.benchmarks.serving_runner import plan_open_loop_arrivals

    workload = expected_request.workload
    seed = expected_request.seed
    warmup = float(workload["warmup_duration_s"])
    measurement = float(workload["measurement_duration_s"])
    arrivals = plan_open_loop_arrivals(
        float(workload["offered_rate_req_s"]), warmup + measurement, seed,
    )
    exact_fields = {
        "seed": seed,
        "prompt_tokens": int(workload["prompt_tokens"]),
        "output_tokens": int(workload["output_tokens"]),
        "warmup_duration_s": warmup,
        "measurement_duration_s": measurement,
        "drain_timeout_s": float(workload["drain_timeout_s"]),
        "measurement_start_s": warmup,
        "measurement_end_s": warmup + measurement,
        "num_planned_requests": len(arrivals),
    }
    drift = {name: {"expected": expected, "actual": raw_cell.get(name)}
             for name, expected in exact_fields.items() if raw_cell.get(name) != expected}
    if drift:
        raise SummaryError(f"Table 2 raw session 配置漂移：{drift}")
    records = raw_cell.get("records")
    if not isinstance(records, list) or len(records) != len(arrivals):
        raise SummaryError(
            f"Table 2 raw 请求数不符：期望 {len(arrivals)}，实际 "
            f"{len(records) if isinstance(records, list) else None}"
        )
    measurement_records = []
    for request_id, (record, arrival) in enumerate(zip(records, arrivals)):
        expected_phase = "warmup" if arrival < warmup else "measurement"
        if record.get("request_id") != request_id \
                or record.get("planned_arrival_s") != arrival \
                or record.get("phase") != expected_phase:
            raise SummaryError(
                f"Table 2 raw arrival/phase 不符：request={request_id}，"
                f"expected=({arrival}, {expected_phase})，"
                f"actual=({record.get('planned_arrival_s')}, {record.get('phase')})"
            )
        output_tokens = record.get("num_output_tokens")
        if not isinstance(output_tokens, int) or not 0 <= output_tokens <= workload["output_tokens"]:
            raise SummaryError(f"Table 2 request={request_id} 输出 token 记账无效")
        prefill = record.get("executed_prefill_tokens")
        if not isinstance(prefill, int) or prefill < 0:
            raise SummaryError(f"Table 2 request={request_id} prefill 记账无效")
        if expected_phase == "measurement":
            measurement_records.append(record)
    session_prefill = sum(record["executed_prefill_tokens"] for record in records)
    measurement_prefill = sum(
        record["executed_prefill_tokens"] for record in measurement_records
    )
    accounting = {
        "cohort_requests": len(measurement_records),
        "session_prefill_tokens": session_prefill,
        "executed_prefill_tokens": measurement_prefill,
    }
    mismatch = {name: {"expected": expected, "actual": raw_cell.get(name)}
                for name, expected in accounting.items() if raw_cell.get(name) != expected}
    if mismatch:
        raise SummaryError(f"Table 2 raw cohort/prefill 总账不一致：{mismatch}")


def _validate_batch_evidence(batch_dir: Path, frozen: dict, fingerprint: str,
                             cells: list[dict], tables: Sequence[str] | None = None) -> list[str]:
    """复验 frozen/source/correctness/raw/log 身份；可按本次 strict render 的表 scope 校验。"""
    selected_tables = set(tables) if tables is not None else set(frozen.get("matrix", {}))
    errors = _validate_expected_cells(frozen, cells, tables=tables)
    try:
        from benchmark.evidence import validate_evidence_index

        validate_evidence_index(batch_dir)
    except (OSError, ValueError, RuntimeError) as exc:
        errors.append(f"evidence index 校验失败：{exc}")

    try:
        from benchmark.orchestrator import (
            FrozenBatch, validate_confirmation_frozen, verify_frozen_assets,
            verify_frozen_sources,
        )

        frozen_batch = FrozenBatch(
            batch_id=frozen["batch_id"], models=frozen["models"],
            workload=frozen["workload"], matrix=frozen["matrix"],
            metadata=frozen.get("metadata", {}),
        )
        validate_confirmation_frozen(frozen_batch)
        verify_frozen_sources(frozen_batch, repo_root=batch_dir.parents[3])
        verify_frozen_assets(frozen_batch, repo_root=batch_dir.parents[3])
    except (OSError, ValueError, RuntimeError) as exc:
        errors.append(f"frozen source 校验失败：{exc}")

    try:
        manifest = json.loads((batch_dir / "frozen.manifest.json").read_text(encoding="utf-8"))
        manifest_config = dict(manifest["benchmark_config"])
        manifest_config.pop("seed", None)
        if manifest_config != frozen or manifest.get("official") is not True \
                or manifest.get("missing_for_official"):
            errors.append("frozen manifest 与 frozen.json/official 状态不一致")
    except (OSError, ValueError, KeyError) as exc:
        errors.append(f"frozen manifest 校验失败：{exc}")

    metadata = frozen.get("metadata", {})
    errors.extend(_validate_correctness_evidence(batch_dir, frozen))

    expected_compile = str(metadata.get("torch_compile_disable"))
    try:
        from benchmark.orchestrator import (
            FrozenBatch, build_cell_requests,
        )

        frozen_batch = FrozenBatch(
            batch_id=frozen["batch_id"], models=frozen["models"],
            workload=frozen["workload"], matrix=frozen["matrix"], metadata=metadata,
        )
        expected_requests = {
            (request.table, request.arm, request.group, request.concurrency, request.seed,
             request.scenario): request
            for request in build_cell_requests(frozen_batch, ("table2",))
        }
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        errors.append(f"Table 2 frozen request 重建失败：{exc}")
        expected_requests = {}
    for cell in cells:
        label = _cell_label(cell)
        if cell.get("frozen_fingerprint") != fingerprint:
            errors.append(f"{label} frozen fingerprint 与 frozen.json 不一致")
        if cell.get("batch_id") != frozen.get("batch_id"):
            errors.append(f"{label} batch_id 与 frozen.json 不一致")
        if str(cell.get("compile_mode", {}).get("torch_compile_disable")) != expected_compile:
            errors.append(f"{label} compile 模式与 frozen 不一致")
        allocation = cell.get("observation", {}).get("hybrid_state_allocation")
        allocation_keys = {"active_slots", "active_bytes", "checkpoint_slots",
                           "checkpoint_bytes", "host_checkpoint_slots", "host_bytes",
                           "staging_slots", "staging_bytes"}
        if cell.get("status") == "ok" and (not isinstance(allocation, dict)
                                            or set(allocation) != allocation_keys):
            errors.append(f"{label} 缺完整实际 GDN state allocation")
        table = cell.get("table")
        if table == "table3" and cell.get("status") == "ok" \
                and cell.get("observation", {}).get("trace_validated") is not True:
            errors.append(f"{label} 未通过原始 trace validator")
        workdir = _worker_directory(batch_dir, cell)
        for stream in ("stdout", "stderr"):
            try:
                if (workdir / f"{stream}.log").read_text(encoding="utf-8") != cell.get(stream, ""):
                    errors.append(f"{label} 的 {stream}.log 与 compact cell 不一致")
            except OSError as exc:
                errors.append(f"{label} 缺完整 {stream}.log：{exc}")
        if table in ("table1", "tableA_capacity", "tableA_tpot", "tableA_ppl"):
            try:
                raw = json.loads((workdir / "result.json").read_text(encoding="utf-8"))
                if table == "tableA_ppl":
                    raw_cell = raw["cell"]
                    raw_observation = {
                        name: raw_cell[name] for name in (
                            "ppl", "mean_nll", "num_scored_tokens", "num_windows",
                            "actual_corpus_tokens", "hybrid_state_allocation",
                        )
                    }
                else:
                    raw_observation = raw["observation"]
                if raw_observation != cell.get("observation") \
                        or raw.get("resolved_config") != cell.get("resolved_config") \
                        or raw.get("compile_mode") != cell.get("compile_mode"):
                    errors.append(f"{label} 的 raw result 与 compact cell 不一致")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                errors.append(f"{label} raw result 不能重建/对账：{exc}")
        if table == "table2":
            split_path = workdir / "result.split-manifest.json"
            if not split_path.is_file() or (workdir / "result.json").exists():
                errors.append(f"{label} 缺 lossless raw split 或仍保留超限 result.json")
            else:
                try:
                    from benchmark.evidence import reconstruct_split
                    from benchmark.orchestrator import (
                        _table2_observation, _table2_resolved_config, _table2_worker_request,
                    )

                    raw_cell = reconstruct_split(split_path)["cell"]
                    identity = (cell["table"], cell["arm"], cell["group"],
                                cell["concurrency"], cell["seed"], cell.get("scenario", ""))
                    expected_request = expected_requests[identity]
                    _validate_table2_session(raw_cell, expected_request)
                    raw_observation = _table2_observation(raw_cell, expected_request.workload)
                    observation = cell.get("observation", {})
                    if raw_observation != observation:
                        errors.append(f"{label} 的 raw timeline/records 与 compact observation 不一致")
                    request_document = json.loads(
                        (workdir / "request.json").read_text(encoding="utf-8")
                    )
                    expected_worker_document = json.loads(
                        _table2_worker_request(expected_request.to_payload()).to_json()
                    )
                    if request_document != expected_worker_document:
                        errors.append(f"{label} 的 worker request 与 frozen 不一致")
                    if raw_cell.get("compile_mode") != cell.get("compile_mode") \
                            or _table2_resolved_config(expected_request.to_payload(), raw_cell) \
                            != cell.get("resolved_config"):
                        errors.append(f"{label} 的 raw config/compile 与 compact cell 不一致")
                except (OSError, ValueError, KeyError, RuntimeError) as exc:
                    errors.append(f"{label} raw split 不能重建/对账：{exc}")

    # Table 3 最终门禁从两次 worker 的 raw result 重跑 validator，不信 compact
    # observation 中历史写入的 trace_validated 布尔值。partial confirmation 未选择
    # Table 3 时不要求它的原始结果已存在。
    if "table3" in selected_tables:
      try:
        from benchmark.orchestrator import (
            FrozenBatch, _output_fingerprints, _table3_observation,
            _validate_table3_harness_group, build_table3_groups,
        )

        frozen_batch = FrozenBatch(
            batch_id=frozen["batch_id"], models=frozen["models"],
            workload=frozen["workload"], matrix=frozen["matrix"],
            metadata=frozen.get("metadata", {}),
        )
        compact_by_arm_group = {
            (cell["arm"], cell["group"]): cell for cell in cells
            if cell.get("table") == "table3"
        }
        arm_names = {"A": "no_preempt", "B": "recompute",
                     "C": "sync_swap", "D": "hybrid_swap"}
        for group in build_table3_groups(frozen_batch):
            raw_cells = {}
            for recovery in group.recovery_order:
                phase = cells[0]["phase"] if cells else "confirmation"
                raw_path = batch_dir / "workdir" / phase / "table3" \
                    / f"g{group.group}" / recovery / "result.json"
                raw = json.loads(raw_path.read_text(encoding="utf-8"))
                for harness_cell in raw["cells"]:
                    if harness_cell["arm"] in raw_cells:
                        raise SummaryError(f"Table 3 g{group.group} raw arm 重复")
                    raw_cells[harness_cell["arm"]] = harness_cell
            validation = _validate_table3_harness_group(group, raw_cells)
            reference = _output_fingerprints(raw_cells["A"])
            for harness_arm, arm in arm_names.items():
                compact = compact_by_arm_group.get((arm, group.group))
                if compact is None or compact.get("observation") != _table3_observation(
                        raw_cells[harness_arm], reference, validation):
                    errors.append(
                        f"table3/{arm} group={group.group} 的 raw trace 与 compact observation 不一致"
                    )
      except (OSError, ValueError, KeyError, RuntimeError) as exc:
        errors.append(f"Table 3 raw trace 最终复验失败：{exc}")
    return errors


def summarize(batch_dir: Path | str, *, tables: Sequence[str] | None = None,
              phase: str = "confirmation", strict_evidence: bool = False,
              enforce_sample_gates: bool = True) -> dict:
    """先校验身份与完整性，再按各表自己的统计协议汇总。

    `enforce_sample_gates=False` 只把组数/seed/请求数门槛降为 warnings，用于快速复现；
    身份、完整性与配对失败仍是 blockers。
    """
    batch_dir = Path(batch_dir)
    cells = load_cells(batch_dir, phase=phase)
    tables = tuple(tables) if tables is not None else tuple(TABLES)
    blockers: list[str] = []
    warnings: list[str] = []
    sample_gate = None if enforce_sample_gates else warnings
    out_tables: dict[str, dict] = {}
    for table in tables:
        try:
            if table in ("table1", "tableA_tpot"):
                entry = _summarize_decode_table(cells, table, blockers, sample_gate=sample_gate)
            elif table == "table2":
                entry = _summarize_table2(cells, blockers, sample_gate=sample_gate)
            elif table == "table3":
                entry = _summarize_table3(cells, blockers, sample_gate=sample_gate)
            elif table in ("tableA_capacity", "tableA_ppl"):
                entry = _summarize_table_a_absolute(cells, table, blockers, sample_gate=sample_gate)
            else:
                raise SummaryError(f"未知表 {table!r}")
            out_tables[table] = entry
        except (SummaryError, KeyError, TypeError) as exc:
            blockers.append(f"{table} 汇总失败：{exc}")

    batch_id = cells[0].get("batch_id") if cells else None
    frozen_path = batch_dir / "frozen.json"
    if not strict_evidence and not frozen_path.is_file():
        # pilot 没有 frozen.json，Table 0 的工作点改读运行时落盘的那份配置副本。
        frozen_path = batch_dir / f"{phase}-config.json"
    frozen_raw = frozen_path.read_bytes() if frozen_path.is_file() else b"{}"
    frozen = json.loads(frozen_raw)
    if strict_evidence:
        diagnostic_cells = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted((batch_dir / "diagnostics").glob("**/result.json"))
        ] if (batch_dir / "diagnostics").is_dir() else []
        blockers.extend(_validate_batch_evidence(
            batch_dir, frozen, sha256(frozen_raw).hexdigest(), cells + diagnostic_cells,
            tables=tables,
        ))
    setup = dict(frozen.get("metadata", {}))
    setup["table0_rows"] = _build_table0_rows(frozen, cells)
    return {
        "schema": "readme-fp8-summary/2", "batch_id": batch_id, "phase": phase,
        "batch_dir": str(batch_dir), "setup": setup,
        "tables": out_tables, "blockers": blockers, "warnings": warnings,
        "headline_allowed": not blockers,
    }


# --- 渲染 ----------------------------------------------------------------------


def _fmt(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}"


def _fmt_range(stats: dict, *, scale: float = 1.0, digits: int = 3) -> str:
    return (f"{stats['median'] * scale:.{digits}f} "
            f"[{stats['min'] * scale:.{digits}f}–{stats['max'] * scale:.{digits}f}]")


def render_tables(summary: dict) -> str:
    """渲染冻结的五张表；任何 blocker 存在时拒绝生成 headline。"""
    if not summary.get("headline_allowed"):
        raise SummaryError(
            "门禁未通过，拒绝生成 headline 表格：" + "；".join(summary.get("blockers", []))
        )
    lines: list[str] = []
    tables = summary["tables"]
    setup = summary.get("setup", {})

    if setup:
        hardware = setup.get("hardware", {})
        software = setup.get("software", {})
        lines += ["### Table 0 — Experimental Setup", "", "| 项目 | 冻结值 |", "| --- | --- |",
                  f"| Batch | `{summary['batch_id']}` |",
                  f"| GPU | {hardware.get('gpu', '')}；driver {hardware.get('driver', '')} |",
                  f"| Runtime | PyTorch {software.get('torch', '')}；CUDA {software.get('cuda', '')}；"
                  f"Triton {software.get('triton', '')} |",
                  "| Execution | eager；`TORCH_COMPILE_DISABLE=0` |"]
        lines += [f"| {name} | {value} |" for name, value in setup.get("table0_rows", ())]
        lines += [""]

    if "table1" in tables:
        entry, spec = tables["table1"], TABLES["table1"]
        columns = [str(c) for c in spec.concurrencies]
        lines += ["### 表 1：CUDA 融合消融（GDN frontend 固定 cuda）", "",
                  "| GDN decode core | producer 融合 | "
                  + " | ".join(f"稳态 TPOT，并发 {c}（ms/token）" for c in columns) + " | "
                  + " | ".join(f"并发 {c} 成对降幅" for c in columns[1:]) + " |",
                  "| --- | --- | " + " | ".join("---" for _ in columns) + " | "
                  + " | ".join("---" for _ in columns[1:]) + " |"]
        for arm in spec.arms:
            stats = {c: entry["concurrency"][c]["arms"][arm] for c in columns}
            reductions = ["—" if arm == spec.baseline_arm else f"{stats[c]['paired']['reduction_pct']:.2f}%"
                          for c in columns[1:]]
            core = "✅" if arm in ("core_only", "core_producer") else "❌"
            producer = "✅" if arm in ("producer_only", "core_producer") else "❌"
            lines.append(f"| {core} | {producer} | "
                         + " | ".join(_fmt_range(stats[c]["absolute"], scale=1000) for c in columns)
                         + " | " + " | ".join(reductions) + " |")
        lines.append("")

    if "table2" in tables:
        entry, spec = tables["table2"], TABLES["table2"]
        lines += ["### 表 2：混合前缀复用", "",
                  "| 场景 | 配置 | TTFT p50 / p95 / p99（ms） | 实际预填充 token/请求 | "
                  "请求级 TPOT p50 / p99（ms/token） | SLO 达标 / 总请求 [95% 区间] | "
                  "超时 / 未完成 | 达标吞吐（请求/秒） |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for scenario, scenario_entry in entry.get("scenarios", {}).items():
            label = scenario or "default"
            for arm in spec.arms:
                stat = scenario_entry["arms"].get(arm)
                if stat is None:
                    continue
                goodput = "—" if stat.get("goodput_req_s") is None else f"{stat['goodput_req_s']:.3f}"
                lines.append(
                    f"| {label} | {arm} | {stat['ttft_p50_s'] * 1000:.1f} / "
                    f"{stat['ttft_p95_s'] * 1000:.1f} / {stat['ttft_p99_s'] * 1000:.1f} | "
                    f"{stat['prefill_tokens_per_request']:.1f} | "
                    f"{stat['request_tpot_p50_s'] * 1000:.2f} / "
                    f"{stat['request_tpot_p99_s'] * 1000:.2f} | {stat['slo_ok']} / "
                    f"{stat['slo_total']} [{stat['slo_ci_low'] * 100:.1f}%, "
                    f"{stat['slo_ci_high'] * 100:.1f}%] | {stat['timed_out']} / "
                    f"{stat['incomplete']} | {goodput} |"
                )
        lines += ["", "#### 表 2 附表：同 seed 的 cell p95 与成对变化", "",
                  "| 场景 | seed | gpu_only p95（ms） | host_async p95（ms） | 成对降幅 |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        for scenario, scenario_entry in entry.get("scenarios", {}).items():
            label = scenario or "default"
            for pair in scenario_entry.get("paired_per_seed", ()):
                lines.append(
                    f"| {label} | {pair['seed']} | {pair['gpu_only_ttft_p95_s'] * 1000:.1f} | "
                    f"{pair['host_async_ttft_p95_s'] * 1000:.1f} | {pair['reduction_pct']:.2f}% |"
                )
            paired = scenario_entry.get("paired")
            if paired is not None:
                lines.append(
                    f"| {label} | pooled paired statistic | — | — | "
                    f"{paired['reduction_pct']:.2f}%（{paired['n_pairs']} 对的中位数） |"
                )
        lines += ["", "#### 表 2 机制统计（仅 measurement 窗口）", "",
                  "| 场景 | 配置 | GPU 命中 / lookup | GPU published（含 miss 补种） | "
                  "host restore | host D2H / H2D（MiB） | seed host published / skipped_no_staging |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]

        def window_total(per_seed, key, counter):
            return sum(int(((item.get(key) or {}).get("measurement", {}).get(counter, 0)) or 0)
                       for item in per_seed)

        def seed_total(per_seed, key, counter):
            return sum(int((item.get(key) or {}).get(counter, 0) or 0) for item in per_seed)

        for scenario, scenario_entry in entry.get("scenarios", {}).items():
            label = scenario or "default"
            for arm in spec.arms:
                stat = scenario_entry["arms"].get(arm)
                if stat is None:
                    continue
                per_seed = stat.get("per_seed", ())
                gpu_hits = window_total(per_seed, "gpu_checkpoint_windows", "hits")
                gpu_lookups = window_total(per_seed, "gpu_checkpoint_windows", "lookups")
                gpu_published = window_total(per_seed, "gpu_checkpoint_windows", "published")
                host_restores = window_total(per_seed, "host_checkpoint_windows", "completed")
                d2h = sum(item.get("host_d2h_measurement_bytes", 0) for item in per_seed) / 2**20
                h2d = sum(item.get("host_h2d_measurement_bytes", 0) for item in per_seed) / 2**20
                seed_published = seed_total(per_seed, "host_checkpoint_seed_delta", "published")
                seed_skipped = seed_total(per_seed, "host_checkpoint_seed_delta", "skipped_no_staging")
                lines.append(
                    f"| {label} | {arm} | {gpu_hits} / {gpu_lookups} | {gpu_published} | "
                    f"{host_restores} | {d2h:.1f} / {h2d:.1f} | {seed_published} / {seed_skipped} |"
                )
        lines += ["", "> `published` 是该窗口目录计数，包含 KV/checkpoint miss 后的共享前缀补种；"
                  "它不是“measurement 命中率”的分母，也不能单独解释为 decode 收尾污染。"
                  "整段 warmup＋measurement＋drain 的 traffic delta 仅保留在原始 cell，不混入本表。", ""]

    if "table3" in tables:
        entry, spec = tables["table3"], TABLES["table3"]
        lines += ["### 表 3：混合状态抢占恢复", "",
                  "| 恢复策略 | 抢占恢复停顿（秒） | 额外重算 token | trace 总耗时（秒） |",
                  "| --- | --- | --- | --- |"]
        for arm in spec.arms:
            stat = entry["arms"][arm]
            stall = "—" if arm in spec.reference_arms else _fmt_range(stat["stall_s"], digits=4)
            recompute = _fmt_range(stat["recomputed_prefill_tokens"], digits=0)
            lines.append(f"| {arm} | {stall} | {recompute} | {_fmt_range(stat['wall_s'], digits=3)} |")
        speedup = entry["arms"]["hybrid_swap"]["paired"]
        lines += ["", f"> 主结论：逐组比值 `recompute 停顿 / hybrid_swap 停顿` 的中位数为 "
                  f"{speedup['speedup']:.2f}×（{speedup['n_pairs']} 组）。"
                  "所有有效样本均与同组 no_preempt 逐 token 一致。", ""]

    required_a = {"tableA_tpot", "tableA_capacity", "tableA_ppl"}
    if required_a <= set(tables):
        tpot, capacity, ppl = (tables["tableA_tpot"], tables["tableA_capacity"],
                               tables["tableA_ppl"])
        spec = TABLES["tableA_tpot"]
        lines += ["### 表 A：量化取舍", "",
                  "| 精度路径 | 权重显存（GiB） | KV 容量（token） | 稳态 TPOT，并发 1（ms/token） "
                  "| 稳态 TPOT，并发 8（ms/token） | WikiText-2 困惑度（经运行时 KV 路径） |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for arm in spec.arms:
            cap = capacity["arms"][arm]
            pp = ppl["arms"][arm]
            c1 = tpot["concurrency"]["1"]["arms"][arm]
            c8 = tpot["concurrency"]["8"]["arms"][arm]
            c1_ratio = 1.0 if arm == spec.baseline_arm else c1["paired"]["ratio"]
            c8_ratio = 1.0 if arm == spec.baseline_arm else c8["paired"]["ratio"]
            lines.append(
                f"| {arm} | {cap['weight_gib']['median']:.2f} "
                f"({cap['weight_gib']['median'] / capacity['arms'][spec.baseline_arm]['weight_gib']['median']:.2f}×) | "
                f"{cap['absolute']['median']:.0f} ({cap['ratio_vs_bf16']:.2f}×) | "
                f"{c1['absolute']['median'] * 1000:.3f} ({c1_ratio:.2f}×) | "
                f"{c8['absolute']['median'] * 1000:.3f} ({c8_ratio:.2f}×) | "
                f"{pp['absolute']['median']:.4f} ({pp['ratio_vs_bf16']:.2f}×) |"
            )
        lines.append("")

    text = "\n".join(lines)
    for placeholder in _PLACEHOLDERS:
        if placeholder in text:
            raise SummaryError(f"渲染结果含占位符 {placeholder}，不是可发布的表格")
    return text
