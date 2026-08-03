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

from benchmark.config import TABLES, TableSpec, table_spec
from benchmark.mooncake_trace import MOONCAKE_BLOCK_TOKENS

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


def load_cells(batch_dir: Path | str, *, phase: str = "pilot",
               subdir: str | None = None) -> list[dict]:
    """读入一个批次某个阶段的全部 cell，逐份校验身份后按稳定顺序返回。

    失败格照常返回（`status="error"`），完整 stdout/stderr 原样保留——只保留成功臂
    的结果表没法回答「有没有跑不起来的配置」，那正是最需要出现在报告里的信息。
    """
    directory = subdir or phase
    batch_dir = Path(batch_dir)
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
        cell["_manifest"] = manifest.to_json()
        cell["_path"] = str(result_path)
        cells.append(cell)

    if len(fingerprints) > 1:
        raise SummaryError(f"批次内 frozen 指纹不一致，混入了不同冻结配置：{sorted(fingerprints)}")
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


def check_comparability(cells, table: str, spec: TableSpec | None = None) -> list[str]:
    """返回该表的非目标配置差异清单（空表示可比）。

    白名单之外的任何字段只要在臂之间不一致就是违规——包括 `num_kvcache_blocks`
    这种「观测到的」量：两臂拿到的实际 KV 容量不同，它们比的就不是同一件事。
    """
    spec = spec or TABLES[table]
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


def _base_entry(cells: list[dict], table: str, blockers: list[str],
                spec: TableSpec | None = None) -> tuple[dict, list[dict]]:
    spec = spec or TABLES[table]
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
    violations = check_comparability(cells, table, spec)
    entry["comparability_violations"] = violations
    blockers.extend(violations)
    present = {row.get("arm") for row in rows}
    missing = [arm for arm in spec.arms if arm not in present]
    unexpected = present - set(spec.arms)
    if unexpected:
        blockers.append(f"{table} 存在配置未声明的臂：{sorted(unexpected)}")
    entry["missing_arms"] = missing
    if missing:
        blockers.append(f"{table} 缺臂：{missing}")
    return entry, rows


def _summarize_decode_table(cells: list[dict], table: str, blockers: list[str],
                            sample_gate: list[str] | None = None, spec: TableSpec | None = None) -> dict:
    gate = blockers if sample_gate is None else sample_gate
    spec = spec or TABLES[table]
    entry, rows = _base_entry(cells, table, blockers, spec)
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


def _single_token_output(request: dict) -> bool:
    count = request.get("num_output_tokens")
    return isinstance(count, int) and not isinstance(count, bool) and count <= 1


def _table2_request_slo(request: dict, workload: dict) -> bool:
    if request.get("timed_out") is True or request.get("completed") is not True:
        return False
    ttft = request.get("ttft_s")
    tpot = request.get("request_tpot_s")
    if not isinstance(ttft, (int, float)) or isinstance(ttft, bool) or not math.isfinite(ttft):
        return False
    # 与 serving_metrics.meets_joint_slo 一致：恰好 1 token 的输出没有 request TPOT，只受 TTFT 约束。
    if _single_token_output(request):
        return ttft * 1000 <= float(workload["slo_ttft_ms"])
    if not isinstance(tpot, (int, float)) or isinstance(tpot, bool) or not math.isfinite(tpot):
        return False
    return ttft * 1000 <= float(workload["slo_ttft_ms"]) \
        and tpot * 1000 <= float(workload["slo_tpot_ms"])


def _table2_arrival_bursts(rows: Sequence[dict]) -> dict | None:
    """measurement 段（trace 时间轴）的成批到达统计；trace 缺失或 sha 不符时返回 None。

    与拉伸系数无关：拉伸只缩放批间间隔，批大小不变。
    """
    from benchmark.mooncake_trace import arrival_burst_stats, load_trace

    workload = next((row.get("workload", {}) for row in rows if "trace_path" in row.get("workload", {})), None)
    if workload is None:
        return None
    path = Path(__file__).resolve().parent.parent / workload["trace_path"]
    if not path.is_file() or file_sha256(path) != workload.get("trace_sha256"):
        return None
    requests = load_trace(path)
    start = requests[0].arrival_s
    offset = float(workload.get("trace_window_offset_s", 0.0))
    measured = [r for r in requests
                if offset + float(workload["trace_warmup_s"])
                <= r.arrival_s - start < offset + float(workload["trace_window_s"])]
    return arrival_burst_stats(measured)


def _summarize_table2(cells: list[dict], blockers: list[str],
                      sample_gate: list[str] | None = None, spec: TableSpec | None = None) -> dict:
    """按 scenario × arm 合并 Table 2 的逐请求 cohort，绝不把 S1/S2 混入同一池。"""
    from tests.benchmarks.serving_metrics import quantile, wilson_interval

    gate = blockers if sample_gate is None else sample_gate
    table = "table2"
    spec = spec or TABLES[table]
    entry, rows = _base_entry(cells, table, blockers, spec)
    entry["scenarios"] = {}
    scenarios = sorted({str(row.get("scenario", "")) for row in rows})

    for scenario in scenarios:
        scenario_rows = [row for row in rows if str(row.get("scenario", "")) == scenario]
        label = scenario or "default"
        scenario_entry: dict[str, Any] = {"arms": {}, "paired_per_seed": []}
        for arm in spec.arms:
            arm_rows = [row for row in scenario_rows
                        if row.get("arm") == arm and row.get("status") == "ok"]
            if not any(row.get("arm") == arm for row in scenario_rows):
                continue  # 该场景按白名单不展开此臂（例如与槽位无关的 no_prefix）。
            seeds = [row.get("seed") for row in arm_rows]
            if len(seeds) != len(set(seeds)):
                blockers.append(f"table2/{label}/{arm} 出现重复 seed：{seeds}")
            requests: list[dict] = []
            per_seed: list[dict[str, Any]] = []
            measurement_s = 0.0
            gdn_unavailable_tokens = 0
            gdn_unavailable_known = True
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
                measurement_s += float(observation.get("measurement_duration_s")
                                     or row.get("workload", {}).get("measurement_duration_s", 0.0))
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
                gpu_measurement = (observation.get("gpu_checkpoint_windows") or {}).get("measurement")
                block_size = int(row.get("resolved_config", {}).get("kvcache_block_size") or 0)
                # 缺窗口计数器时记为未知，不能按 0 损失出表。
                if isinstance(gpu_measurement, dict) and "clamped_blocks" in gpu_measurement and block_size:
                    gdn_unavailable_tokens += int(gpu_measurement["clamped_blocks"]) * block_size
                elif arm != "no_prefix":
                    gdn_unavailable_known = False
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
            multi_token = sum(not _single_token_output(request) for request in requests)
            if len(ttft) != len(requests) or len(tpot) != multi_token:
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
            capture = None
            oracle_total = [request.get("oracle_reuse_tokens") for request in requests]
            prompt_total = [request.get("prompt_tokens") for request in requests]
            if all(isinstance(v, int) for v in oracle_total + prompt_total):
                reused = sum(prompt_total) - sum(prefill)
                oracle_sum = sum(oracle_total)
                if reused < 0 or reused > oracle_sum:
                    blockers.append(
                        f"table2/{label}/{arm} 实际复用 {reused} 超出 [0, oracle={oracle_sum}]，"
                        "oracle 与引擎口径不一致"
                    )
                capture = {
                    "oracle_reuse_ratio": oracle_sum / sum(prompt_total),
                    "capture_ratio": reused / oracle_sum if oracle_sum else None,
                    "gdn_unavailable_ratio": (gdn_unavailable_tokens / oracle_sum
                                              if oracle_sum and gdn_unavailable_known else None),
                }
            scenario_entry["arms"][arm] = {
                "capture": capture,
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
        # 预算档（GPU checkpoint 槽位 / dtype / 实际字节）取自真实分配与 resolved Config。
        budget_rows = [row for row in scenario_rows
                       if row.get("arm") != "no_prefix" and row.get("status") == "ok"]
        budgets = {json.dumps({
            "slots": _hybrid_state_allocation(row).get("checkpoint_slots"),
            "bytes": _hybrid_state_allocation(row).get("checkpoint_bytes"),
            "dtype": row.get("resolved_config", {}).get("hybrid_state_checkpoint_dtype"),
            "materialization": row.get("resolved_config", {}).get("hybrid_state_materialization"),
        }, sort_keys=True) for row in budget_rows}
        if len(budgets) > 1:
            blockers.append(f"table2/{label} 场景内 GPU checkpoint 预算不一致：{sorted(budgets)}")
        scenario_entry["checkpoint_budget"] = json.loads(budgets.pop()) if len(budgets) == 1 else None
        if all(arm in scenario_entry["arms"] for arm in ("gpu_only", "host_async")):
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
        stretches = {row.get("workload", {}).get("trace_time_stretch") for row in scenario_rows}
        scenario_entry["trace_time_stretch"] = stretches.pop() if len(stretches) == 1 else None
        entry["scenarios"][scenario] = scenario_entry
    # 截断统计只取决于 trace 窗口与输入上限，跨场景、臂、seed 必须一致。
    trace_stats = {json.dumps(row.get("observation", {}).get("trace_stats"), sort_keys=True)
                   for row in rows if row.get("observation", {}).get("trace_stats") is not None}
    if len(trace_stats) > 1:
        blockers.append(f"table2 的 trace_stats 跨 cell 不一致：{sorted(trace_stats)[:2]}")
    elif trace_stats:
        entry["trace_stats"] = json.loads(trace_stats.pop())
        entry["arrival_bursts"] = _table2_arrival_bursts(rows)
    intervals = {row.get("resolved_config", {}).get("hybrid_state_cache_interval")
                 for row in rows if row.get("arm") != "no_prefix"} - {None}
    entry["checkpoint_interval"] = intervals.pop() if len(intervals) == 1 else None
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
                      sample_gate: list[str] | None = None, spec: TableSpec | None = None) -> dict:
    gate = blockers if sample_gate is None else sample_gate
    table = "table3"
    spec = spec or TABLES[table]
    entry, rows = _base_entry(cells, table, blockers, spec)
    # recompute 不参与逐 token 一致性门禁：它重新 prefill 走 chunk kernel，且另一条
    # 请求被抢占后本请求的 decode 批结构也随之改变，与 no_preempt 逐位等价从不是它的
    # 设计保证，因此该差异只记录、不否决。hybrid_swap 行是异步 swap，同样改变批结构，
    # 门禁改看同组同步 swap（批结构与 no_preempt 相同）的逐 token 结果。
    def _correct(row: dict) -> bool:
        observation = row.get("observation", {})
        if row.get("arm") == "hybrid_swap":
            return observation.get("sync_swap_token_identical") is True
        return observation.get(spec.correctness_key) is True

    bad = [row for row in _rows_for(cells, table)
           if row.get("arm") != "recompute" and not _correct(row)]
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


_PRESSURE_DIAGNOSTICS = (
    "preemptions", "swap_preemptions", "swap_overflow_recompute", "recomputed_prefill_tokens",
    "repeat_preemptions", "repeat_preemptions_no_progress", "proactive_swap_preemptions",
    "headroom_deferrals", "swap_out_bytes", "swap_in_bytes",
)
_PRESSURE_SERVICE = ("output_throughput_tok_s", "e2e_p95_s", "itl_p99_s", "ttft_p95_s",
                     "e2e_p50_s", "itl_p50_s")


_BURST_SERVICE = ("burst_makespan_s", "burst_stall_p99_s", "background_ttft_p99_s", "background_e2e_p99_s")
_BURST_COUNTS = ("burst_requests", "burst_preempted_requests", "burst_preemptions", "burst_swap_preemptions",
                 "burst_recomputed_prefill_tokens", "burst_repeat_preemptions",
                 "burst_repeat_preemptions_no_progress", "burst_proactive_swap_preemptions",
                 "burst_swap_overflow_recompute", "burst_swap_out_bytes", "burst_swap_in_bytes")


def _summarize_burst(cells: list[dict], blockers: list[str], gate: list[str], spec: TableSpec) -> dict:
    """突发口径：每臂取突发批完成时间、停顿与背景请求时延，逐对比较完成时间。

    运行到全部完成，所以有未完成请求的格没有 makespan，直接否决 headline；没有抢占说明
    突发没压出显存压力，同样否决。突发规模与实测压力比随表报出，不隐藏人为参数。
    """
    table = "table3_pressure"
    entry, rows = _base_entry(cells, table, blockers, spec)
    entry["measurement"] = "burst"
    entry["scenarios"] = {}
    for scenario in sorted({str(row.get("scenario", "")) for row in rows}):
        scenario_rows = [row for row in rows if str(row.get("scenario", "")) == scenario]
        scenario_entry: dict[str, Any] = {"arms": {}}
        for arm in spec.arms:
            arm_rows = [row for row in scenario_rows if row.get("arm") == arm and row.get("status") == "ok"]
            if not arm_rows:
                continue
            observations = [row["observation"] for row in arm_rows]
            if not all(obs.get("burst_complete") is True for obs in observations):
                blockers.append(f"{table}/{scenario}/{arm} 突发批有未完成请求，没有可比的完成时间")
                continue
            arm_entry: dict[str, Any] = {"n": len(arm_rows)}
            for key in _BURST_SERVICE:
                values = [obs.get(key) for obs in observations]
                if any(not isinstance(v, (int, float)) or isinstance(v, bool) for v in values):
                    blockers.append(f"{table}/{scenario}/{arm} 缺少 {key}")
                    continue
                arm_entry[key] = _absolute_stats(values, allow_zero=True)
            for key in _BURST_COUNTS:
                values = [obs.get(key) for obs in observations]
                arm_entry[key] = sum(values) if all(isinstance(v, int) for v in values) else None
            arm_entry["burst_unfinished_background"] = sum(
                int(obs.get("background_unfinished") or 0) for obs in observations)
            ratios = [obs.get("burst_demand_ratio") for obs in observations]
            arm_entry["burst_demand_ratio"] = (
                _absolute_stats(ratios, allow_zero=True)
                if all(isinstance(v, (int, float)) for v in ratios) else None)
            total = (None if arm_entry["burst_preemptions"] is None or arm_entry["burst_swap_preemptions"] is None
                     else arm_entry["burst_preemptions"] + arm_entry["burst_swap_preemptions"])
            arm_entry["burst_total_preemptions"] = total
            if total == 0 and spec.require_preemption:
                blockers.append(f"{table}/{scenario}/{arm} 突发期间没有任何抢占，压力未打出")
            arm_entry["kv_blocks"] = sorted({
                row.get("resolved_config", {}).get("num_kvcache_blocks") for row in arm_rows} - {None})
            if len(arm_rows) < spec.min_pairs:
                gate.append(f"{table}/{scenario}/{arm} 仅 {len(arm_rows)} 次观测，门槛 {spec.min_pairs}")
            scenario_entry["arms"][arm] = arm_entry
        paired = {}
        for arm in spec.arms:
            if arm == spec.baseline_arm or arm not in scenario_entry["arms"] \
                    or spec.baseline_arm not in scenario_entry["arms"]:
                continue
            try:
                paired[arm] = paired_median_reduction(scenario_rows, table=table, baseline_arm=spec.baseline_arm,
                                                      arm=arm, value_key="burst_makespan_s")
            except SummaryError as exc:
                blockers.append(f"{table}/{scenario}/{arm} 配对失败：{exc}")
        scenario_entry["paired_burst_makespan"] = paired
        entry["scenarios"][scenario] = scenario_entry
    return entry


def _summarize_table3_pressure(cells: list[dict], blockers: list[str],
                               sample_gate: list[str] | None = None, spec: TableSpec | None = None) -> dict:
    """自然压力主表：每场景 × 臂取 seed 间中位数 [min–max]，诊断计数取 seed 合计。

    超时 / 未完成请求不是 blocker（高压下它们本身就是结果），但必须逐臂报出；
    measurement 段一次抢占都没有的场景说明压力没打出来，按 blocker 处理。
    """
    gate = blockers if sample_gate is None else sample_gate
    table = "table3_pressure"
    spec = spec or TABLES[table]
    if spec.measurement == "burst":
        return _summarize_burst(cells, blockers, gate, spec)
    entry, rows = _base_entry(cells, table, blockers, spec)
    entry["scenarios"] = {}
    # 按 offered rate 从低到高排场景：压力轴要按强度读，不按场景名的字母序。
    def offered_rate(scenario: str) -> float:
        # ServeGen 档没有固定到达率，按 rate_scale 排序。
        rates = [row.get("workload", {}).get("offered_rate_req_s",
                                             row.get("workload", {}).get("servegen_rate_scale"))
                 for row in rows if str(row.get("scenario", "")) == scenario]
        return min((float(r) for r in rates if isinstance(r, (int, float))), default=math.inf)

    for scenario in sorted({str(row.get("scenario", "")) for row in rows}, key=offered_rate):
        scenario_rows = [row for row in rows if str(row.get("scenario", "")) == scenario]
        scenario_entry: dict[str, Any] = {"arms": {}}
        rates = {row.get("workload", {}).get("offered_rate_req_s") for row in scenario_rows}
        scenario_entry["offered_rate_req_s"] = rates.pop() if len(rates) == 1 else None
        for arm in spec.arms:
            arm_rows = [row for row in scenario_rows
                        if row.get("arm") == arm and row.get("status") == "ok"]
            if not arm_rows:
                continue
            observations = [row["observation"] for row in arm_rows]
            arm_entry: dict[str, Any] = {"n": len(arm_rows)}
            for key in _PRESSURE_SERVICE:
                values = [obs.get(key) for obs in observations]
                if any(not isinstance(v, (int, float)) or isinstance(v, bool) for v in values):
                    blockers.append(f"{table}/{scenario}/{arm} 缺少 {key}")
                    continue
                arm_entry[key] = _absolute_stats(values, allow_zero=True)
            for key in _PRESSURE_DIAGNOSTICS:
                values = [obs.get(key) for obs in observations]
                arm_entry[key] = (sum(values) if all(isinstance(v, int) for v in values) else None)
            for key in ("cohort_requests", "num_timed_out", "num_failed", "incomplete"):
                arm_entry[key] = sum(int(obs.get(key) or 0) for obs in observations)
            # stats.preemptions 只计走重算的抢占（含 swap 资源不足的退回），成功换出另计在
            # swap_preemptions；两者之和才是这一臂的抢占总数。
            arm_entry["total_preemptions"] = (
                None if arm_entry["preemptions"] is None or arm_entry["swap_preemptions"] is None
                else arm_entry["preemptions"] + arm_entry["swap_preemptions"])
            if arm_entry["total_preemptions"] == 0:
                if spec.require_preemption:
                    blockers.append(f"{table}/{scenario}/{arm} measurement 段没有任何抢占，压力未打出")
                else:
                    gate.append(f"{table}/{scenario}/{arm} measurement 段没有抢占（真实负载档，按结果报告）")
            # 真实负载档的补充指标：旧批次没有这些字段时不渲染、不否决。
            for key in ("e2e_p99_s", "max_itl_p99_s"):
                values = [obs.get(key) for obs in observations]
                if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
                    arm_entry[key] = _absolute_stats(values, allow_zero=True)
            # 分段速率负载的洪峰口径；旧批次或单段负载没有这些字段，不渲染、不否决。
            for key in ("surge_e2e_p95_s", "surge_stall_p95_s"):
                values = [obs.get(key) for obs in observations]
                if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
                    arm_entry[key] = _absolute_stats(values, allow_zero=True)
            if all("recovery_clear_s" in obs for obs in observations):
                # 没清空的 seed 是 None：不能剔除后取中位数，否则把「没恢复」读成「恢复得快」。
                cleared = [obs["recovery_clear_s"] for obs in observations]
                arm_entry["recovery_not_cleared"] = sum(v is None for v in cleared)
                if arm_entry["recovery_not_cleared"] == 0:
                    arm_entry["recovery_clear_s"] = _absolute_stats(cleared, allow_zero=True)
            arm_entry["surge_incomplete"] = sum(int(obs.get("surge_incomplete") or 0) for obs in observations)
            preempted = [obs.get("cohort_preempted_requests") for obs in observations]
            arm_entry["cohort_preempted_requests"] = (
                sum(preempted) if all(isinstance(v, int) for v in preempted) else None)
            # natural 容量下各臂 KV 不同，容量本身是结果的一部分，必须随表报出。
            arm_entry["kv_blocks"] = sorted({
                row.get("resolved_config", {}).get("num_kvcache_blocks") for row in arm_rows}
                - {None})
            if len(arm_rows) < spec.min_pairs:
                gate.append(f"{table}/{scenario}/{arm} 仅 {len(arm_rows)} 个 seed，门槛 {spec.min_pairs}")
            scenario_entry["arms"][arm] = arm_entry
        paired = {}
        for arm in spec.arms:
            if arm == spec.baseline_arm or arm not in scenario_entry["arms"]:
                continue
            try:
                paired[arm] = paired_median_reduction(
                    scenario_rows, table=table, baseline_arm=spec.baseline_arm, arm=arm)
            except SummaryError as exc:
                blockers.append(f"{table}/{scenario}/{arm} 配对失败：{exc}")
        scenario_entry["paired_e2e_p95"] = paired
        entry["scenarios"][scenario] = scenario_entry
    return entry


def _summarize_table_a_absolute(cells: list[dict], table: str, blockers: list[str],
                                sample_gate: list[str] | None = None, spec: TableSpec | None = None) -> dict:
    gate = blockers if sample_gate is None else sample_gate
    spec = spec or TABLES[table]
    entry, rows = _base_entry(cells, table, blockers, spec)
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
        if table == "tableA_ppl":
            entry["arms"][arm]["num_scored_tokens"] = [
                row["observation"].get("num_scored_tokens") for row in arm_rows
            ]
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


def _values_text(values: Iterable[Any]) -> str:
    unique = sorted({str(value) for value in values})
    return "/".join(unique) if unique else "n/a"


def _seed_count(matrix: dict) -> int:
    return len(set(matrix.get("seeds", ()))) or int(matrix.get("groups", 0))


def _seed_count_text(matrix: dict) -> str:
    count = _seed_count(matrix)
    return "1 seed（单 seed）" if count == 1 else f"{count} seeds"


def _repeat_text(matrix: dict) -> str:
    """区分「同一负载重复」与「多个独立 seed」：单 seed 的重复只反映运行波动。"""
    groups = int(matrix.get("groups", 0))
    order = matrix.get("arm_order_by_group")
    if order:
        letters = {arm: chr(ord("A") + index) for index, arm in enumerate(order[0])}
        order_text = "/".join("".join(letters[arm] for arm in group) for group in order)
    else:
        order_text = "组间交替"
    if _seed_count(matrix) == 1 and groups > 1:
        return f"同负载 {groups} 次成对重复（{order_text}）"
    return f"{groups} paired groups（arm order {order_text}）"


def _mib(value: int) -> str:
    return f"{value / 2**20:.1f} MiB"


_HOST_POOL_LOG = "HYBRID_PREFIX_HOST_POOL "


def _hybrid_state_allocation(cell: dict) -> dict:
    """返回 cell 的 GDN 状态分配；host/staging 缺报时用引擎启动日志回填。

    2026-09-25 之前的 worker 从 runner 上找 CPU 层，而它只挂在 worker.resources，
    于是 host/staging 恒报 0。引擎建池时打印的 ``HYBRID_PREFIX_HOST_POOL`` 行来自真实
    分配，可以替代；日志缺失时保持原值，不猜。
    """
    allocation = dict(cell.get("observation", {}).get("hybrid_state_allocation") or {})
    if not allocation or allocation.get("host_checkpoint_slots"):
        return allocation
    logged = [line[len(_HOST_POOL_LOG):] for line in str(cell.get("stdout") or "").splitlines()
              if line.startswith(_HOST_POOL_LOG)]
    if len(logged) != 1:
        return allocation
    pool = json.loads(logged[0])
    allocation.update(host_checkpoint_slots=pool["checkpoints"], host_bytes=pool["host_bytes"],
                      staging_slots=pool["staging_slots"], staging_bytes=pool["staging_bytes"])
    return allocation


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
    t3p = matrix.get("table3_pressure", {})
    t3p_w = {**workload, **t3p.get("workload", {})}
    capa = matrix.get("tableA_capacity", {})
    ppl = matrix.get("tableA_ppl", {})
    tpot = matrix.get("tableA_tpot", {})
    max_corpus = ppl.get("workload", {}).get("max_corpus_tokens")
    corpus_text = "完整语料" if max_corpus is None else f"固定前 {int(max_corpus):,} token 子集"
    common_stack = (
        f"{metadata.get('model_name', 'Qwen3.5-4B')}; {stack.get('quantization')}; KV={stack.get('kvcache_dtype')} / "
        f"block {stack.get('kvcache_block_size')}; attention={stack.get('attention_backend')}; "
        f"GEMM={stack.get('w8a8_fp8_gemm_backend')}; producer={stack.get('w8a8_fp8_producer_backend')}; "
        f"TP={metadata.get('tensor_parallel_size')}"
    )
    t2o = t2.get("engine_overrides", {})
    if "trace_path" in t2w:
        t2_protocol = (
            f"Mooncake FAST'25 Tool&Agent trace ({t2w.get('trace_path')}, sha256 "
            f"{str(t2w.get('trace_sha256'))[:12]}); window start={t2w.get('trace_window_offset_s', 0)} s, "
            f"{t2w.get('trace_window_s')} s window, "
            f"first {t2w.get('trace_warmup_s')} s as cache warmup; input capped at "
            f"{t2w.get('trace_input_cap')} (512-aligned); original output lengths; stretch="
            + ", ".join(f"{name}: {spec.get('trace_time_stretch')}x"
                        for name, spec in t2.get("scenarios", {}).items())
            + f"; {_seed_count_text(t2)} (synthetic token seed); max_len/batched/seqs="
            f"{t2w.get('max_model_len')}/{t2w.get('max_num_batched_tokens')}/{t2w.get('max_num_seqs')}; "
            f"cache interval={t2o.get('hybrid_state_cache_interval')}; GPU slots="
            + ", ".join(
                f"{name}: {spec.get('engine_overrides', {}).get('hybrid_state_cache_slots', t2o.get('hybrid_state_cache_slots'))}"
                for name, spec in t2.get("scenarios", {}).items())
            + f"; host={t2o.get('hybrid_state_host_bytes', 0) / 2**30:.0f} GiB; "
            f"KV blocks 钉死={t2o.get('num_kvcache_blocks')}"
        )
    else:
        t2_protocol = (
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
             f"{blocks('table2', 'gpu_only')}/{blocks('table2', 'host_async')}"
        )
    table_rows = [
        ["Public FP8 stack", common_stack],
        ["Table 1 protocol",
         f"synthetic identical-token prompts; {workload.get('prompt_tokens')} / "
         f"{workload.get('output_tokens')} tokens; "
         f"C={'/'.join(str(c) for c in t1.get('concurrency', TABLES['table1'].concurrencies))}; "
         f"{_repeat_text(t1)}; prefix cache off; "
         f"GPU util={t1.get('engine_overrides', {}).get('gpu_memory_utilization')}; "
         f"KV blocks={blocks('table1')}"],
        ["Table 2 protocol", t2_protocol],
        ["Table 3 protocol",
         f"2 deterministic requests (prompt seed 20260908), "
         f"{t3w.get('context')} / {t3w.get('decode_tokens')} tokens; "
         f"batched={t3w.get('max_num_batched_tokens')}; warmup={t3w.get('warmup_passes')}; "
         f"events={t3w.get('trace_events')}; {t3.get('groups')} paired groups; "
         f"GPU util={t3.get('engine_overrides', {}).get('gpu_memory_utilization')}; "
         f"swap host={t3.get('engine_overrides_by_arm', {}).get('hybrid_swap', {}).get('hybrid_swap_host_bytes', 0) / 2**30:.0f} GiB; "
         f"KV blocks={blocks('table3')}"],
        ["Table 3 pressure protocol",
         f"DAPO rollout ({t3p_w.get('rollout_file')}, sha256 {str(t3p_w.get('rollout_sha256'))[:12]}; "
         f"stage={t3p_w.get('rollout_stage')}); "
         + (f"ServeGen background (rate_scale={t3p_w.get('servegen_rate_scale')}) with the rollout injected at "
            f"t={t3p_w.get('burst_at_s')} s, run to completion; "
            if t3p_w.get("traffic_pattern") == "burst" else "all sequences at t=0; ") +
         f"{_seed_count_text(t3p)}; max_len/batched/seqs={t3p_w.get('max_model_len')}/"
         f"{t3p_w.get('max_num_batched_tokens')}/{t3p_w.get('max_num_seqs')}; prefix cache off; "
         f"KV capacity={t3p.get('capacity_policy', 'common')}; swap host="
         f"{t3p.get('engine_overrides_by_arm', {}).get('hybrid_swap', {}).get('hybrid_swap_host_bytes', 0) / 2**30:.0f} GiB"]
        if t3p and t3p_w.get("traffic_pattern") in ("rollout", "burst") else
        ["Table 3 pressure protocol",
         f"ServeGen production-parameter-driven synthetic workload ({t3p_w.get('servegen_dir')}, "
         f"sha256 {str(t3p_w.get('servegen_sha256'))[:12]}; start={t3p_w.get('servegen_start_s')} s); "
         f"variable input/output lengths, caps={t3p_w.get('servegen_input_cap')}/"
         f"{t3p_w.get('servegen_output_cap')} tokens; "
         + "; ".join(
             f"{name}: controlled rate segments={settings['servegen_rate_segments']}"
             if settings.get("servegen_rate_segments") is not None
             else f"{name}: rate_scale={settings.get('servegen_rate_scale')}"
             for name, scenario in (t3p.get("scenarios") or {"default": {}}).items()
             for settings in [{**t3p_w, **scenario}])
         + f"; warmup/measure/drain={t3p_w.get('warmup_duration_s')}/"
         f"{t3p_w.get('measurement_duration_s')}/{t3p_w.get('drain_timeout_s')} s; "
         f"{_seed_count_text(t3p)}; max_len/batched/seqs={t3p_w.get('max_model_len')}/"
         f"{t3p_w.get('max_num_batched_tokens')}/{t3p_w.get('max_num_seqs')}; prefix cache off; "
         f"GPU util={t3p.get('engine_overrides', {}).get('gpu_memory_utilization')}; "
         f"KV capacity={t3p.get('capacity_policy', 'common')}; "
         f"requested blocks={t3p.get('engine_overrides', {}).get('num_kvcache_blocks', 'auto')}; "
         f"swap host={t3p.get('engine_overrides_by_arm', {}).get('hybrid_swap', {}).get('hybrid_swap_host_bytes', 0) / 2**30:.0f} GiB"]
        if t3p and t3p_w.get("traffic_pattern") == "servegen" else
        ["Table 3 pressure protocol",
         f"unique prompts, {t3p_w.get('prompt_tokens')} / {t3p_w.get('output_tokens')} tokens, Poisson "
         + ", ".join(f"{name}: {spec.get('offered_rate_req_s')} req/s"
                     for name, spec in t3p.get("scenarios", {}).items())
         + f"; warmup/measure/drain={int(t3p_w.get('warmup_duration_s', 0))}/"
         f"{int(t3p_w.get('measurement_duration_s', 0))}/{int(t3p_w.get('drain_timeout_s', 0))} s × "
         f"{_seed_count_text(t3p)}; max_len/batched/seqs={t3p_w.get('max_model_len')}/"
         f"{t3p_w.get('max_num_batched_tokens')}/{t3p_w.get('max_num_seqs')}; prefix cache off; "
         f"KV blocks 钉死={t3p.get('engine_overrides', {}).get('num_kvcache_blocks')}; swap host="
         f"{t3p.get('engine_overrides_by_arm', {}).get('hybrid_swap', {}).get('hybrid_swap_host_bytes', 0) / 2**30:.0f} GiB"]
        if t3p else ["Table 3 pressure protocol", "n/a"],
        ["Table A protocols",
         f"capacity: util={capa.get('engine_overrides', {}).get('gpu_memory_utilization')}, "
         f"max_len/batched/seqs={capa.get('engine_overrides', {}).get('max_model_len')}/"
         f"{capa.get('engine_overrides', {}).get('max_num_batched_tokens')}/"
         f"{capa.get('engine_overrides', {}).get('max_num_seqs')}, {capa.get('groups')} cold builds; "
         + (f"TPOT: synthetic {workload.get('prompt_tokens')}/{workload.get('output_tokens')}, "
            f"C={'/'.join(str(c) for c in tpot.get('concurrency', ()))}, "
            f"util={tpot.get('engine_overrides', {}).get('gpu_memory_utilization')}, "
            f"{tpot.get('groups')} paired groups; " if tpot else "TPOT: 未安排; ")
         + f"PPL: WikiText-2 test {corpus_text}, "
         f"arms={'无融合 QUANT_ARMS' if ppl.get('arm_set') is None else ppl.get('arm_set') + ' 融合栈'}, "
         f"util={ppl.get('engine_overrides', {}).get('gpu_memory_utilization')}, prefix off, "
         f"ctx/stride/chunk={ppl.get('workload', {}).get('context_length')}/"
         f"{ppl.get('workload', {}).get('stride')}/{ppl.get('workload', {}).get('cache_chunk_size')}; "
         f"resolved enforce_eager={_values_text(cell['resolved_config'].get('enforce_eager') for cell in rows('tableA_ppl') if cell.get('status') == 'ok')}"],
    ]
    # 单表标定没有执行其它协议，不能用 None 占位行暗示跑过 Poisson / 固定抢占。
    protocol_tables = {
        "Table 1 protocol": {"table1"}, "Table 2 protocol": {"table2"},
        "Table 3 protocol": {"table3"}, "Table 3 pressure protocol": {"table3_pressure"},
        "Table A protocols": {"tableA_capacity", "tableA_tpot", "tableA_ppl"},
    }
    table_rows = [row for row in table_rows
                  if row[0] not in protocol_tables or protocol_tables[row[0]] & matrix.keys()]
    # 预算是请求值；以下逐臂行来自已构建引擎的 resolved config 和真实 tensor allocation。
    for table in ("table1", "table2", "table3_pressure", "table3", "tableA_capacity",
                  "tableA_tpot", "tableA_ppl"):
        for arm in sorted({cell["arm"] for cell in rows(table)}):
            arm_rows = [cell for cell in rows(table, arm) if cell.get("status") == "ok"]
            allocations = [_hybrid_state_allocation(cell) for cell in arm_rows]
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


def _check_planned_cells(cells: list[dict], spec: TableSpec, matrix: dict) -> list[str]:
    """精简批次不能把整组成对结果丢失误报成主动减少重复次数。"""
    if "arms" not in matrix:
        return []
    seeds = matrix.get("seeds", [0])
    expected = set()
    for group in range(matrix.get("groups", len(seeds))):
        for scenario, settings in matrix.get("scenarios", {"": {}}).items():
            for arm in settings.get("arms", spec.arms):
                for concurrency in matrix.get("concurrency", [1]):
                    values = {"group": group, "seed": seeds[group % len(seeds)],
                              "scenario": scenario, "concurrency": concurrency}
                    expected.add((arm, *(values[key] for key in spec.pair_keys)))
    actual = [(row.get("arm"), *(row.get(key, "" if key == "scenario" else None)
                                for key in spec.pair_keys)) for row in _rows_for(cells, spec.name, ok_only=False)]
    errors = []
    if expected - set(actual):
        errors.append(f"{spec.name} 缺少计划格：{sorted(expected - set(actual))}")
    if set(actual) - expected:
        errors.append(f"{spec.name} 存在计划外格：{sorted(set(actual) - expected)}")
    if len(actual) != len(set(actual)):
        errors.append(f"{spec.name} 存在重复计划格")
    return errors


def summarize(batch_dir: Path | str, *, tables: Sequence[str] | None = None,
              phase: str = "pilot") -> dict:
    """从落盘 cell 按各表自己的统计协议汇总；样本不足只降级为 warnings。"""
    batch_dir = Path(batch_dir)
    cells = load_cells(batch_dir, phase=phase)
    config_path = batch_dir / f"{phase}-config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    matrix = config.get("matrix", {})
    tables = tuple(tables) if tables is not None else tuple(matrix or TABLES)
    blockers: list[str] = []
    warnings: list[str] = []
    if any("arms" in settings for settings in matrix.values()):
        # 选择哪些臂属于测量身份，不能在出表时编辑快照删掉失败臂。
        snapshot_fingerprint = file_sha256(config_path)
        if any(row.get("frozen_fingerprint") != snapshot_fingerprint for row in cells):
            blockers.append("配置快照指纹与原始结果不一致，拒绝按修改后的矩阵出表")
        extra_tables = {row["table"] for row in cells} - set(matrix)
        if extra_tables:
            blockers.append(f"存在配置未声明的表：{sorted(extra_tables)}")
    out_tables: dict[str, dict] = {}
    for table in tables:
        try:
            spec = table_spec(table, matrix.get(table))
            blockers.extend(_check_planned_cells(cells, spec, matrix.get(table, {})))
            if table in ("table1", "tableA_tpot"):
                entry = _summarize_decode_table(cells, table, blockers, sample_gate=warnings, spec=spec)
            elif table == "table2":
                entry = _summarize_table2(cells, blockers, sample_gate=warnings, spec=spec)
            elif table == "table3":
                entry = _summarize_table3(cells, blockers, sample_gate=warnings, spec=spec)
            elif table == "table3_pressure":
                entry = _summarize_table3_pressure(cells, blockers, sample_gate=warnings, spec=spec)
            elif table in ("tableA_capacity", "tableA_ppl"):
                entry = _summarize_table_a_absolute(cells, table, blockers, sample_gate=warnings, spec=spec)
            else:
                raise SummaryError(f"未知表 {table!r}")
            out_tables[table] = entry
        except (SummaryError, KeyError, TypeError, ValueError) as exc:
            blockers.append(f"{table} 汇总失败：{exc}")

    batch_id = cells[0].get("batch_id") if cells else None
    setup = dict(config.get("metadata", {}))
    setup["table0_rows"] = _build_table0_rows(config, cells)
    return {
        "schema": "readme-fp8-summary/2", "batch_id": batch_id, "phase": phase,
        "batch_dir": str(batch_dir), "setup": setup,
        "tables": out_tables, "matrix": matrix, "blockers": blockers, "warnings": warnings,
        "headline_allowed": not blockers,
    }


# --- 渲染 ----------------------------------------------------------------------


def _fmt(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}"


def _fmt_range(stats: dict, *, scale: float = 1.0, digits: int = 3) -> str:
    return (f"{stats['median'] * scale:.{digits}f} "
            f"[{stats['min'] * scale:.{digits}f}–{stats['max'] * scale:.{digits}f}]")


TABLE1_ROW_LABELS = {
    "baseline": "Baseline（FLA recurrent + 独立 GatedNorm / producer）",
    "core_only": "+ CUDA core / GatedNorm",
    "producer_only": "+ Producer fusion（单独开启）",
    "core_producer": "完整优化",
}
TABLE2_ARM_LABELS = {"no_prefix": "无 prefix cache", "gpu_only": "GPU-only", "host_async": "GPU + host"}
TABLE2_BUDGET_LABELS = {"ample": "8 槽", "tight": "6 槽"}
TABLE3_PRESSURE_LABELS = {"medium": "中等", "high": "高"}
TABLE3_PRESSURE_ARM_LABELS = {
    "recompute": ("Recompute", "关闭"),
    "recompute_watermark": ("Recompute", "开启"),
    "hybrid_swap": ("Hybrid swap", "关闭"),
    "hybrid_swap_watermark": ("Hybrid swap", "开启"),
}
TABLEA_ROW_LABELS = {
    "bf16_fp16kv": "BF16 / 原精度 KV",
    "w8a8_fp16kv": "FP8 W8A8 / 原精度 KV",
    "w8a8_fp8kv": "FP8 W8A8 / FP8 KV",
}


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
                  "| Execution | 以各表 resolved 配置为准；decode 使用精确 batch CUDA Graph，PPL 配置单列 |"]
        if setup.get("note"):
            note = str(setup["note"]).replace("|", "\\|").replace("\n", " ")
            lines.append(f"| Batch note | {note} |")
        lines += [f"| {name} | {value} |" for name, value in setup.get("table0_rows", ())]
        lines += [""]

    def pct(value):
        return "—" if value is None else f"{value * 100:.1f}%"

    def ms(stats, digits=1):
        return f"{stats['median'] * 1000:.{digits}f}"

    def details(summary_text: str, body: list[str]) -> list[str]:
        return ["<details>", f"<summary>{summary_text}</summary>", "", *body, "</details>", ""]

    if "table1" in tables:
        entry, spec = tables["table1"], table_spec("table1", summary.get("matrix", {}).get("table1"))
        columns = [str(c) for c in spec.concurrencies]
        lines += ["### 表 1：GDN decode 执行路径（模型级 TPOT）", "",
                  "| 执行路径 | " + " | ".join(f"TPOT C={c} ↓" for c in columns) + " |",
                  "| --- | " + " | ".join("---:" for _ in columns) + " |"]
        for arm in spec.arms:
            cells_ = [entry["concurrency"][c]["arms"][arm]["absolute"] for c in columns]
            text_ = [f"{ms(stats, 3)} ms" for stats in cells_]
            if arm == "core_producer":
                text_ = [f"**{value}**" for value in text_]
            lines.append(f"| {TABLE1_ROW_LABELS[arm]} | " + " | ".join(text_) + " |")
        lines.append("")
        t1_matrix = summary.get("matrix", {}).get("table1", {})
        if _seed_count(t1_matrix) == 1:
            lines.append(f"成对降幅（相对 Baseline；{_repeat_text(t1_matrix)}，逐组配对后取中位数；"
                         "重复只反映运行波动，不是多个独立负载）：")
        else:
            lines.append("成对降幅（相对 Baseline，逐组配对后取中位数；两轴有重叠，不可相加）：")
        lines.append("")
        lines += ["| 执行路径 | " + " | ".join(f"C={c}" for c in columns) + " |",
                  "| --- | " + " | ".join("---:" for _ in columns) + " |"]
        for arm in spec.arms:
            if arm == spec.baseline_arm:
                continue
            lines.append(f"| {TABLE1_ROW_LABELS[arm]} | " + " | ".join(
                f"{entry['concurrency'][c]['arms'][arm]['paired']['reduction_pct']:.2f}%"
                for c in columns) + " |")
        lines.append("")
        lines += details("表 1 明细：各档中位数与组间范围（ms/token）", [
            "| 执行路径 | " + " | ".join(f"C={c}" for c in columns) + " |",
            "| --- | " + " | ".join("---" for _ in columns) + " |",
            *[f"| {TABLE1_ROW_LABELS[arm]} | " + " | ".join(
                _fmt_range(entry["concurrency"][c]["arms"][arm]["absolute"], scale=1000)
                for c in columns) + " |" for arm in spec.arms],
            ""])

    if "table2" in tables:
        entry, spec = tables["table2"], table_spec("table2", summary.get("matrix", {}).get("table2"))
        scenarios = entry.get("scenarios", {})
        t2_seeds = _seed_count(summary.get("matrix", {}).get("table2", {})) or 3

        def budget_text(scenario: str, scenario_entry: dict) -> str:
            # 只写实测的槽位 / dtype / 字节：「充足」「紧张」是否成立取决于写入量，要由结果说话。
            budget = scenario_entry.get("checkpoint_budget") or {}
            if not budget.get("slots"):
                return TABLE2_BUDGET_LABELS.get(scenario, scenario or "default")
            dtype = budget.get("dtype") or "?"
            return f"{budget['slots']} 槽 · {dtype} · {_mib(budget['bytes'])}"

        lines += ["### 表 2：混合前缀复用（Mooncake Tool&Agent trace 回放）", "",
                  "| GPU checkpoint 预算 | 缓存策略 | 实际 prefill token/请求 ↓ | TTFT p50 ↓ | "
                  "TTFT p95 ↓ | 前缀复用捕获率 ↑ |",
                  "| --- | --- | ---: | ---: | ---: | ---: |"]
        for scenario, scenario_entry in scenarios.items():
            for arm in spec.arms:
                stat = scenario_entry["arms"].get(arm)
                if stat is None:
                    continue
                capture = stat.get("capture") or {}
                budget = "—（不使用 checkpoint）" if arm == "no_prefix" \
                    else budget_text(scenario, scenario_entry)
                lines.append(
                    f"| {budget} | {TABLE2_ARM_LABELS[arm]} | "
                    f"{stat['prefill_tokens_per_request']:,.1f} | "
                    f"{stat['ttft_p50_s'] * 1000:,.0f} ms | {stat['ttft_p95_s'] * 1000:,.0f} ms | "
                    f"{pct(capture.get('capture_ratio')) if arm != 'no_prefix' else '0%'} |"
                )
        oracle = next((stat["capture"]["oracle_reuse_ratio"]
                       for scenario_entry in scenarios.values()
                       for stat in scenario_entry["arms"].values() if stat.get("capture")), None)
        lines += ["", f"engine oracle（无限缓存可复用 token / 输入 token）：{pct(oracle)}。"
                  + (f"TTFT 为 {t2_seeds} 个 seed 合并后的逐请求分位数。" if t2_seeds != 1 else
                     "TTFT 为单 seed 回放的逐请求分位数，只代表该固定负载。"), ""]
        for scenario, scenario_entry in scenarios.items():
            paired = scenario_entry.get("paired")
            if paired is not None:
                lines.append(
                    f"- {TABLE2_BUDGET_LABELS.get(scenario, scenario)}：GPU + host 相对 GPU-only 的 "
                    f"TTFT p95 成对变化中位数 {-paired['reduction_pct']:+.2f}%（{paired['n_pairs']} 对，"
                    "负数表示变快）。")
        lines.append("")
        notes = []
        trace_stats = entry.get("trace_stats")
        if trace_stats:
            notes.append(
                f"输入截断：窗口内 {trace_stats['truncated_requests']} / {trace_stats['requests']} 条请求超出上限，"
                f"截去 {pct(trace_stats['removed_input_fraction'])} 输入 token；trace oracle（512 粒度）因此由 "
                f"{pct(trace_stats['trace_oracle_before_truncation'])} 升至 "
                f"{pct(trace_stats['trace_oracle_after_truncation'])}。复用比例只对截断后的负载成立。"
            )
        bursts = entry.get("arrival_bursts")
        if bursts:
            notes.append(
                f"成批到达：measurement 段 trace 时间戳只有 {bursts['arrival_instants']} 个取值，"
                f"每个时刻平均 {bursts['mean_requests_per_instant']:.1f}、最多 "
                f"{bursts['max_requests_per_instant']} 条请求同时到达。"
            )
        interval = entry.get("checkpoint_interval")
        if trace_stats and interval and MOONCAKE_BLOCK_TOKENS % interval == 0:
            notes.append(
                f"trace 前缀粒度（{MOONCAKE_BLOCK_TOKENS}）是 checkpoint 间隔（{interval}）的整数倍，"
                "分叉点恰好落在 checkpoint 边界，捕获率因此偏乐观。"
            )
        diag = [line for note in notes for line in (f"> {note}", "")]
        diag += ["| 预算 | 缓存策略 | GDN checkpoint 缺失 / 可复用 | TTFT p99 | 请求级 TPOT p50 / p99 | "
                 "请求数 | 超时 / 未完成 |",
                 "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
        for scenario, scenario_entry in scenarios.items():
            for arm in spec.arms:
                stat = scenario_entry["arms"].get(arm)
                if stat is None:
                    continue
                capture = stat.get("capture") or {}
                diag.append(
                    f"| {TABLE2_BUDGET_LABELS.get(scenario, scenario)} | {TABLE2_ARM_LABELS[arm]} | "
                    f"{pct(capture.get('gdn_unavailable_ratio')) if arm != 'no_prefix' else '—'} | "
                    f"{stat['ttft_p99_s'] * 1000:,.0f} ms | "
                    f"{stat['request_tpot_p50_s'] * 1000:.1f} / {stat['request_tpot_p99_s'] * 1000:.1f} ms | "
                    f"{stat['requests']} | {stat['timed_out']} / {stat['incomplete']} |"
                )

        def window_total(per_seed, key, counter):
            return sum(int(((item.get(key) or {}).get("measurement", {}).get(counter, 0)) or 0)
                       for item in per_seed)

        diag += ["", "| 预算 | 缓存策略 | 前缀命中 / lookup（两层合计） | 其中 host 命中 | host 恢复 | "
                 "host 命中回填 GPU | host D2H / H2D |",
                 "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
        for scenario, scenario_entry in scenarios.items():
            for arm in spec.arms:
                stat = scenario_entry["arms"].get(arm)
                if stat is None or arm == "no_prefix":
                    continue
                per_seed = stat.get("per_seed", ())
                d2h = sum(item.get("host_d2h_measurement_bytes", 0) for item in per_seed)
                h2d = sum(item.get("host_h2d_measurement_bytes", 0) for item in per_seed)
                diag.append(
                    f"| {TABLE2_BUDGET_LABELS.get(scenario, scenario)} | {TABLE2_ARM_LABELS[arm]} | "
                    f"{window_total(per_seed, 'gpu_checkpoint_windows', 'hits')} / "
                    f"{window_total(per_seed, 'gpu_checkpoint_windows', 'lookups')} | "
                    f"{window_total(per_seed, 'host_checkpoint_windows', 'hits')} | "
                    f"{window_total(per_seed, 'host_checkpoint_windows', 'completed')} | "
                    f"{window_total(per_seed, 'host_checkpoint_windows', 'backfill_published')} | "
                    f"{_mib(d2h)} / {_mib(h2d)} |"
                )
        diag += ["", f"> 计数只取 measurement 窗口、{t2_seeds} 个 seed 合计。前缀命中由 GPU 目录在每次真实分配时"
                 "记账，命中落在哪一层都计入。", ""]
        lines += details("表 2 诊断：checkpoint 缺失、host 命中与搬运字节、尾延迟", diag)

    if "table3_pressure" in tables and tables["table3_pressure"].get("measurement") == "burst":
        entry, spec = tables["table3_pressure"], table_spec("table3_pressure", summary.get("matrix", {}).get("table3_pressure"))
        lines += ["### 表 3：突发负载下的抢占恢复", "",
                  "| 恢复策略 | 水位策略 | 突发批完成时间 ↓ | 突发请求最长停顿 p99 ↓ | 背景 e2e p99 ↓ | 抢占 | "
                  "无进展再抢占 | 重算 token | D2H / H2D |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for scenario_entry in entry.get("scenarios", {}).values():
            for arm in spec.arms:
                stat = scenario_entry["arms"].get(arm)
                if stat is None:
                    continue
                recovery, watermark = TABLE3_PRESSURE_ARM_LABELS[arm]
                d2h, h2d = stat.get("burst_swap_out_bytes"), stat.get("burst_swap_in_bytes")
                bytes_text = ("—" if not d2h and not h2d else f"{(d2h or 0) / 2**30:.2f} / {(h2d or 0) / 2**30:.2f} GiB")
                lines.append(
                    f"| {recovery} | {watermark} | {stat['burst_makespan_s']['median']:,.1f} s | "
                    f"{stat['burst_stall_p99_s']['median']:,.1f} s | "
                    f"{stat['background_e2e_p99_s']['median']:,.1f} s | {stat['burst_total_preemptions']:,} | "
                    f"{stat['burst_repeat_preemptions_no_progress']:,} | "
                    f"{stat['burst_recomputed_prefill_tokens']:,} | {bytes_text} |")
        single = _seed_count(summary.get("matrix", {}).get("table3_pressure", {})) == 1
        lines += ["", "背景是 ServeGen 在线流量，突发是在固定时刻一次性注入的 DAPO rollout；运行到全部请求完成，"
                  "抢占后的恢复成本计入完成时间。突发规模与注入时刻是人为参数，KV 容量为各臂自然容量。"
                  + ("单次观测，不是多次运行的中位数。" if single else "每格为多次运行的中位数。")
                  + "最长停顿含抢占后一直没恢复、直到收尾的截尾时长。", ""]
    elif "table3_pressure" in tables:
        entry, spec = tables["table3_pressure"], table_spec("table3_pressure", summary.get("matrix", {}).get("table3_pressure"))
        scenarios = entry.get("scenarios", {})
        title = ("### 表 3：ServeGen 工作点标定（非正式性能结果）"
                 if setup.get("benchmark_mode") == "calibration"
                 else "### 表 3：自然内存压力下的抢占恢复")
        # 有分段速率时多给三列洪峰口径：整段窗口的 p95 / p99 会稀释洪峰损失。
        surge_cols = any("surge_e2e_p95_s" in stat and "surge_stall_p95_s" in stat
                         for scenario_entry in scenarios.values()
                         for stat in scenario_entry["arms"].values())
        lines += [title, "",
                  "| 压力场景 | 恢复策略 | 水位策略 | 输出吞吐 ↑ | 请求完成时延 p95 ↓ | 输出间隔 p99 ↓ |"
                  + (" 洪峰请求完成时延 p95 ↓ | 每请求最大停顿 p95 ↓ | 洪峰后队列清空 ↓ |" if surge_cols else ""),
                  "| --- | --- | --- | ---: | ---: | ---: |" + (" ---: | ---: | ---: |" if surge_cols else "")]

        def surge_cells(stat):
            if not surge_cols:
                return ""
            e2e, stall = stat.get("surge_e2e_p95_s"), stat.get("surge_stall_p95_s")
            if "recovery_clear_s" in stat:
                clear = f"{stat['recovery_clear_s']['median']:,.0f} s"
            elif stat.get("recovery_not_cleared"):
                clear = f"未清空（{stat['recovery_not_cleared']} 个 seed）"
            else:
                clear = "—"
            e2e_text = "—" if e2e is None else f"{e2e['median']:,.2f} s"
            stall_text = "—" if stall is None else f"{stall['median']:,.2f} s"
            return f" {e2e_text} | {stall_text} | {clear} |"

        for scenario, scenario_entry in scenarios.items():
            rate = scenario_entry.get("offered_rate_req_s")
            label = TABLE3_PRESSURE_LABELS.get(scenario, scenario)
            if rate is not None:
                label += f"（{rate:g} req/s）"
            for arm in spec.arms:
                stat = scenario_entry["arms"].get(arm)
                if stat is None:
                    continue
                recovery, watermark = TABLE3_PRESSURE_ARM_LABELS[arm]
                lines.append(
                    f"| {label} | {recovery} | {watermark} | "
                    f"{stat['output_throughput_tok_s']['median']:,.1f} tok/s | "
                    f"{stat['e2e_p95_s']['median']:,.2f} s | "
                    f"{ms(stat['itl_p99_s'])} ms |" + surge_cells(stat)
                )
        single_seed = _seed_count(summary.get("matrix", {}).get("table3_pressure", {})) == 1
        lines += ["", ("单 seed：每格是该固定负载下的一次观测，不是 seed 间中位数，尾延迟只代表该负载。"
                       if single_seed else "每格为 seed 间中位数。")
                  + "输出间隔 p99 取 measurement cohort 全部逐 token 间隔，"
                  "不是请求级平均 TPOT。", ""]
        unfinished = [(scenario, arm, stat) for scenario, scenario_entry in scenarios.items()
                      for arm, stat in scenario_entry["arms"].items()
                      if stat["num_timed_out"] or stat["incomplete"] or stat["num_failed"]]
        if unfinished:
            lines += ["未完成请求（仍计入分母）：" + "；".join(
                f"{TABLE3_PRESSURE_LABELS.get(s, s)}/{arm} 超时 {stat['num_timed_out']}、"
                f"未完成 {stat['incomplete']}（共 {stat['cohort_requests']}）"
                for s, arm, stat in unfinished), ""]
        else:
            lines += ["所有 measurement 请求均在 drain 内完成，无超时。", ""]

        def count(value):
            return "—" if value is None else f"{value:,}"

        diag = ["| 压力场景 | 策略 | 抢占（换出 + 重算） | 重复抢占 | 恢复后未前进即再抢占 | 提前换出 | 重算 token | "
                "D2H / H2D | 准入被余量推迟（步） | 请求数 |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for scenario, scenario_entry in scenarios.items():
            for arm in spec.arms:
                stat = scenario_entry["arms"].get(arm)
                if stat is None:
                    continue
                recovery, watermark = TABLE3_PRESSURE_ARM_LABELS[arm]
                d2h, h2d = stat.get("swap_out_bytes"), stat.get("swap_in_bytes")
                bytes_text = "—" if d2h is None or h2d is None else f"{d2h / 2**30:.2f} / {h2d / 2**30:.2f} GiB"
                diag.append(
                    f"| {TABLE3_PRESSURE_LABELS.get(scenario, scenario)} | {recovery} · 水位{watermark} | "
                    f"{count(stat['total_preemptions'])} | {count(stat['repeat_preemptions'])} | "
                    f"{count(stat['repeat_preemptions_no_progress'])} | "
                    f"{count(stat['proactive_swap_preemptions'])} | "
                    f"{count(stat['recomputed_prefill_tokens'])} | {bytes_text} | "
                    f"{count(stat['headroom_deferrals'])} | {stat['cohort_requests']} |"
                )
        diag += ["", "| 压力场景 | 策略 | TTFT p95 | 请求完成时延 p50 | 输出间隔 p50 | swap 资源不足退回重算 |",
                 "| --- | --- | ---: | ---: | ---: | ---: |"]
        for scenario, scenario_entry in scenarios.items():
            for arm in spec.arms:
                stat = scenario_entry["arms"].get(arm)
                if stat is None:
                    continue
                recovery, watermark = TABLE3_PRESSURE_ARM_LABELS[arm]
                diag.append(
                    f"| {TABLE3_PRESSURE_LABELS.get(scenario, scenario)} | {recovery} · 水位{watermark} | "
                    f"{stat['ttft_p95_s']['median']:,.2f} s | {stat['e2e_p50_s']['median']:,.2f} s | "
                    f"{ms(stat['itl_p50_s'])} ms | {count(stat['swap_overflow_recompute'])} |"
                )
        diag += ["", "> 计数为 measurement 窗口、全部 seed 合计。swap 次数减少可能只是准入更保守、"
                 "请求排队更久，必须与主表的吞吐和完成时延一起读。", ""]
        lines += details("表 3 诊断：收益从哪里来", diag)

    if "table3" in tables:
        entry, spec = tables["table3"], table_spec("table3", summary.get("matrix", {}).get("table3"))
        body = ["| 恢复策略 | 抢占恢复停顿 | 额外重算 token | trace 总耗时 |",
                "| --- | ---: | ---: | ---: |"]
        for arm in spec.arms:
            stat = entry["arms"][arm]
            stall = "—" if arm in spec.reference_arms else f"{stat['stall_s']['median'] * 1000:.1f} ms"
            body.append(f"| `{arm}` | {stall} | {stat['recomputed_prefill_tokens']['median']:,.0f} | "
                        f"{stat['wall_s']['median']:.3f} s |")
        speedup = entry["arms"]["hybrid_swap"]["paired"]
        body += ["", f"逐组比值 `recompute 停顿 / hybrid_swap 停顿` 的中位数为 {speedup['speedup']:.2f}×"
                 f"（{speedup['n_pairs']} 组）。hybrid_swap 与同组 no_preempt 逐 token 一致。", ""]
        lines += ["### 表 3b：固定抢占下的恢复成本（机制实验）", "", *body]

    required_a = {"tableA_tpot", "tableA_capacity", "tableA_ppl"}
    if required_a <= set(tables):
        tpot, capacity, ppl = (tables["tableA_tpot"], tables["tableA_capacity"],
                               tables["tableA_ppl"])
        spec = TABLES["tableA_tpot"]
        base_ppl = ppl["arms"][spec.baseline_arm]["absolute"]["median"]
        lines += ["### 表 A：量化取舍（配置组合对比）", "",
                  "| 权重 / KV 配置 | 权重显存 ↓ | KV token 容量 ↑ | TPOT C=8 ↓ | WikiText-2 PPL ↓（ΔPPL） |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        for arm in spec.arms:
            cap = capacity["arms"][arm]
            value = ppl["arms"][arm]["absolute"]["median"]
            delta = "—" if arm == spec.baseline_arm else f"{value - base_ppl:+.4f}"
            lines.append(
                f"| {TABLEA_ROW_LABELS[arm]} | {cap['weight_gib']['median']:.2f} GiB | "
                f"{cap['absolute']['median']:,.0f} | "
                f"{ms(tpot['concurrency']['8']['arms'][arm]['absolute'], 3)} ms | "
                f"{value:.4f}（{delta}） |"
            )
        lines.append("")
        body = ["| 权重 / KV 配置 | TPOT C=1 | TPOT C=1 / BF16 | TPOT C=8 / BF16 | KV 容量 / BF16 |",
                "| --- | ---: | ---: | ---: | ---: |"]
        for arm in spec.arms:
            c1 = tpot["concurrency"]["1"]["arms"][arm]
            c8 = tpot["concurrency"]["8"]["arms"][arm]
            r1 = 1.0 if arm == spec.baseline_arm else c1["paired"]["ratio"]
            r8 = 1.0 if arm == spec.baseline_arm else c8["paired"]["ratio"]
            body.append(f"| {TABLEA_ROW_LABELS[arm]} | {ms(c1['absolute'], 3)} ms | {r1:.3f}× | "
                        f"{r8:.3f}× | {capacity['arms'][arm]['ratio_vs_bf16']:.2f}× |")
        body.append("")
        lines += details("表 A 明细：C=1 TPOT 与相对 BF16 的成对比值", body)

    elif {"tableA_capacity", "tableA_ppl"} <= set(tables):
        capacity, ppl = tables["tableA_capacity"], tables["tableA_ppl"]
        spec = table_spec("tableA_ppl", summary.get("matrix", {}).get("tableA_ppl"))
        base = ppl["arms"][spec.baseline_arm]["absolute"]["median"]
        lines += ["### 表 A：权重显存、KV 容量与 PPL", "",
                  "| 权重 / KV 配置 | 权重显存 | KV token 容量 | PPL | ΔPPL | 相对差 | 计分 token |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for arm in spec.arms:
            cap, quality = capacity["arms"][arm], ppl["arms"][arm]
            value = quality["absolute"]["median"]
            tokens = quality.get("num_scored_tokens", [])
            token_text = "/".join(f"{n:,}" if n is not None else "未记录" for n in tokens)
            lines.append(f"| {TABLEA_ROW_LABELS[arm]} | {cap['weight_gib']['median']:.2f} GiB | "
                         f"{cap['absolute']['median']:,.0f} | {value:.4f} | {value - base:+.4f} | "
                         f"{(value / base - 1) * 100:+.2f}% | {token_text} |")
        lines += ["", "PPL 只覆盖所列语料与配置；不覆盖前缀 INT8 状态快照的质量影响。", ""]

    if summary.get("warnings"):
        lines += ["### 样本量提示", "", *[f"- {w}" for w in summary["warnings"]], ""]
    text = "\n".join(lines)
    for placeholder in _PLACEHOLDERS:
        if placeholder in text:
            raise SummaryError(f"渲染结果含占位符 {placeholder}，不是可发布的表格")
    return text
