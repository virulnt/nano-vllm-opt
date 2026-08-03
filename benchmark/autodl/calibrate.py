"""27B 批次的目标卡标定：生成标定用临时配置，并从落盘结果汇总各 TBD 的建议值。

标定配置复用正式 worker（`benchmark.experiments pilot`），因此容量、派生参数与
正式批次走同一条代码路径，也顺带在目标卡上冒烟每类 worker。它们写入独立目录，
永不进入正式批次；本工具只打印建议值，不回填冻结配置、不启动正式运行。
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

from benchmark.config import TABLES

PERFORMANCE_TABLES = ("table1", "table2", "table3_pressure", "table3")
CALIBRATION_SEED = 20260900
# S×(输入+输出) 与 KV token 容量之比的下限。≤1 时所有并发请求同时驻留也装得下，抢占在
# 数学上不可能（首轮 27B pilot 即此情形）；略高于 1 只在请求末尾才偶发抢占，建立不了持续压力。
MIN_PRESSURE_OVERSUBSCRIPTION = 1.2
# ServeGen 容量探针的负载强度：只需让各类请求形状出现，不追求压力。
PROBE_RATE_SCALE = 0.05


def _load(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write(document: dict, out: Path | str) -> None:
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"已写 {out}")


def _base(base: dict, batch_id: str, note: str) -> dict:
    """复制冻结模板的模型与共享 workload，metadata 换成标定说明，避免带出 TBD。"""
    return {
        "batch_id": batch_id,
        "models": dict(base["models"]),
        "workload": dict(base["workload"]),
        "matrix": {},
        "metadata": {**{key: value for key, value in base["metadata"].items()
                        if key in ("model_name", "target_gpu", "tensor_parallel_size",
                                   "execution_stack", "torch_compile_disable")},
                     "note": f"标定运行，不是正式结果：{note}"},
    }


def _table(base: dict, table: str, *, drop_blocks: bool = True) -> dict:
    settings = copy.deepcopy(base["matrix"][table])
    settings["groups"], settings["seeds"] = 1, [CALIBRATION_SEED]
    settings.pop("arm_order_by_group", None)
    if drop_blocks:
        # 不给 num_kvcache_blocks 即由引擎按 util 自动分配，得到的就是该臂的自然容量。
        settings.get("engine_overrides", {}).pop("num_kvcache_blocks", None)
    return settings


def _is_servegen(base: dict) -> bool:
    return base["matrix"]["table3_pressure"]["workload"].get("traffic_pattern") == "servegen"


def make_probe(base: dict, pressure_batched: list[int], pressure_seqs: tuple[int, ...] = (128, 256)) -> dict:
    """容量探针：每张性能表各臂一次短运行，读取 resolved 的自然 KV 块数。

    除时长外保留一切影响容量的参数（S、max_len、步预算、快照槽、host/staging、swap
    预算、backend）；步预算改变激活预留，所以压力表按每个候选步预算各探一次。
    """
    doc = _base(base, "readme-27b-calib-capacity", "各臂自然 KV 容量探针")
    t1 = _table(base, "table1")
    t1["concurrency"] = [max(base["matrix"]["table1"]["concurrency"])]
    t1["workload"] = {"output_tokens": 16}
    doc["matrix"]["table1"] = t1

    t2 = _table(base, "table2")
    t2["scenarios"] = {"probe": {"trace_time_stretch": 1.0}}
    # 窗口只留 5 s measurement：探针只读容量，负载足够把各类请求形状走一遍即可。
    t2["workload"].update({"trace_window_s": 15.0, "trace_warmup_s": 10.0, "drain_timeout_s": 300.0})
    doc["matrix"]["table2"] = t2

    t3p = _table(base, "table3_pressure")
    if t3p["workload"].get("traffic_pattern") == "rollout":
        # rollout 档只读各臂自然容量：30 s 即收尾。
        t3p["workload"].update({"session_time_limit_s": 30.0})
        t3p["scenarios"] = {"probe": {}}
    elif _is_servegen(base):
        # ServeGen 档按 S 候选各探一次：GDN 活动态按 S 分配，S 直接改变自然 KV 容量。
        # 输出截到 16 只为让探针快速 drain；max_model_len 不变，所以不影响容量读数。
        t3p["workload"].update({"servegen_output_cap": 16, "warmup_duration_s": 5.0,
                                "measurement_duration_s": 20.0, "drain_timeout_s": 300.0})
        t3p["scenarios"] = {f"s{s}": {"max_num_seqs": s, "servegen_rate_scale": PROBE_RATE_SCALE}
                            for s in pressure_seqs}
    else:
        t3p["workload"].update({"output_tokens": 16, "warmup_duration_s": 5.0,
                                "measurement_duration_s": 10.0, "drain_timeout_s": 300.0,
                                "max_num_batched_tokens": pressure_batched[0]})
        t3p["scenarios"] = {f"batched_{b}": {"offered_rate_req_s": 0.5, "max_num_batched_tokens": b}
                            for b in pressure_batched}
    doc["matrix"]["table3_pressure"] = t3p

    doc["matrix"]["table3"] = _table(base, "table3")
    return doc


def extract_capacity(batch: Path, base: dict) -> dict:
    """按 (表, 场景) 收集各臂 resolved num_kvcache_blocks；共同钉值取模板所选各臂的最小值。"""
    found: dict[str, dict[str, dict[str, Any]]] = {}
    for result in sorted((batch / "pilot").glob("*/*/result.json")):
        cell = _load(result)
        table, scenario = cell.get("table"), str(cell.get("scenario") or "")
        blocks = (cell.get("resolved_config") or {}).get("num_kvcache_blocks")
        found.setdefault(table, {}).setdefault(scenario, {})[cell["arm"]] = {
            "status": cell.get("status"), "num_kvcache_blocks": blocks,
            "error": cell.get("error") or None}
    table3 = _table3_raw_capacity(batch, found.get("table3", {}).get("", {}))
    if table3:
        found["table3"] = {"": table3}
    report: dict[str, Any] = {"batch": str(batch), "tables": {}, "errors": []}
    for table, scenarios in found.items():
        for scenario, arms in scenarios.items():
            key = f"{table}/{scenario}" if scenario else table
            values = [a["num_kvcache_blocks"] for a in arms.values() if isinstance(a["num_kvcache_blocks"], int)]
            selected = base["matrix"].get(table, {}).get("arms", TABLES[table].arms)
            missing = [arm for arm in selected if arm not in arms]
            failed = [arm for arm, a in arms.items() if a["status"] != "ok"]
            if failed or missing:
                report["errors"].append(f"{key}：失败 {failed}，缺臂 {missing}")
            report["tables"][key] = {"arms": arms, "pin": min(values) if values else None}
    for table in PERFORMANCE_TABLES:
        if not any(key.split("/")[0] == table for key in report["tables"]):
            report["errors"].append(f"{table} 没有探针结果")
    return report


# table3 一组里 recompute 与 hybrid_swap 各建一次引擎；主表臂 → 原始 harness 档。
_TABLE3_RAW_ARMS = {"no_preempt": ("recompute", "A"), "recompute": ("recompute", "B"),
                    "hybrid_swap": ("hybrid_swap", "D")}
# 探针不钉 KV，两次引擎构建的自然容量本来就不同，组校验必然报这一条；它正是要读的量。
_UNPINNED_TABLE3_ERROR = "的实际 KV blocks 不一致"


def _table3_raw_capacity(batch: Path, pilot_arms: dict[str, dict]) -> dict[str, dict]:
    """table3 的自然容量从 worker 原始结果读：组校验失败时落盘 cell 不带 resolved 容量。"""
    arms = {}
    for arm, (recovery, harness_arm) in _TABLE3_RAW_ARMS.items():
        raw_path = batch / "workdir" / "pilot" / "table3" / "g0" / recovery / "result.json"
        if not raw_path.is_file():
            continue
        raw = next((cell for cell in _load(raw_path).get("cells", ()) if cell.get("arm") == harness_arm), None)
        if raw is None:
            continue
        pilot_error = (pilot_arms.get(arm) or {}).get("error") or ""
        error = None if _UNPINNED_TABLE3_ERROR in pilot_error else (pilot_error or None)
        status = raw.get("status") if error is None else "error"
        arms[arm] = {"status": status, "num_kvcache_blocks": raw.get("kv_blocks"), "error": error}
    return arms


def _pin(capacity: dict, key: str) -> int:
    entry = capacity["tables"].get(key)
    if not entry or not isinstance(entry.get("pin"), int):
        raise SystemExit(f"容量报告里没有 {key} 的钉值；先完成容量探针")
    return entry["pin"]


def make_stretch(base: dict, capacity: dict, stretches: list[float], window_s: float) -> dict:
    """表 2 拉伸 pilot：只跑 no_prefix（最慢的一臂），钉到三臂共同容量。"""
    doc = _base(base, "readme-27b-calib-stretch", "表 2 no_prefix 拉伸系数 pilot")
    t2 = _table(base, "table2", drop_blocks=False)
    t2["engine_overrides"]["num_kvcache_blocks"] = _pin(capacity, "table2/probe")
    t2["workload"]["trace_window_s"] = window_s
    t2["scenarios"] = {f"stretch_{s:g}": {"trace_time_stretch": float(s), "arms": ["no_prefix"]}
                       for s in stretches}
    doc["matrix"]["table2"] = t2
    return doc


def pressure_oversubscription(max_num_seqs: int, prompt_tokens: int, output_tokens: int,
                              num_kvcache_blocks: int, block_size: int) -> float:
    """全部并发请求跑满时的 KV 需求与容量之比；只有 >1 才可能出现 KV 抢占。"""
    return max_num_seqs * (prompt_tokens + output_tokens) / (num_kvcache_blocks * block_size)


def make_servegen_pilot(base: dict, rate_scales: list[float], max_num_seqs: int,
                        warmup_s: float, measurement_s: float) -> dict:
    """ServeGen 基线 pilot：只跑 recompute 一臂，按候选 rate_scale 各跑一次，用自然容量。

    选点看队列是否持续增长、完成是否跟得上、延迟是否可接受；抢占只报告，不作为条件。
    """
    doc = _base(base, "readme-27b-calib-servegen", f"ServeGen 基线 pilot（S={max_num_seqs}）")
    t3p = _table(base, "table3_pressure")
    t3p["arms"] = ["recompute"]
    t3p.pop("engine_overrides_by_arm", None)
    t3p["workload"].update({"max_num_seqs": max_num_seqs, "warmup_duration_s": warmup_s,
                            "measurement_duration_s": measurement_s})
    t3p["scenarios"] = {f"scale_{r:g}": {"servegen_rate_scale": float(r)} for r in rate_scales}
    doc["matrix"]["table3_pressure"] = t3p
    return doc


def make_pressure(base: dict, capacity: dict, batched: int, rates: list[float],
                  prompt_tokens: int | None, output_tokens: int | None,
                  warmup_s: float, measurement_s: float) -> dict:
    """压力 pilot：recompute、水位关闭单臂，按候选到达率各跑一次，钉到压力表共同容量。"""
    if _is_servegen(base):
        raise SystemExit("ServeGen 负载用 make-servegen-pilot，不钉共同容量")
    doc = _base(base, "readme-27b-calib-pressure", f"压力档 pilot（步预算 {batched}）")
    t3p = _table(base, "table3_pressure", drop_blocks=False)
    t3p["arms"] = ["recompute"]
    t3p.pop("engine_overrides_by_arm", None)
    t3p["engine_overrides"]["num_kvcache_blocks"] = _pin(capacity, f"table3_pressure/batched_{batched}")
    workload = t3p["workload"]
    workload.update({"max_num_batched_tokens": batched, "warmup_duration_s": warmup_s,
                     "measurement_duration_s": measurement_s})
    if prompt_tokens is not None:
        workload["prompt_tokens"] = prompt_tokens
    if output_tokens is not None:
        workload["output_tokens"] = output_tokens
    if workload["prompt_tokens"] + workload["output_tokens"] > workload["max_model_len"]:
        raise SystemExit("prompt+output 超过 max_model_len；改输入长度时要同步 max_model_len 并重测容量")
    ratio = pressure_oversubscription(
        workload["max_num_seqs"], workload["prompt_tokens"], workload["output_tokens"],
        t3p["engine_overrides"]["num_kvcache_blocks"],
        base["metadata"]["execution_stack"]["kvcache_block_size"])
    if ratio < MIN_PRESSURE_OVERSUBSCRIPTION:
        raise SystemExit(
            f"S×(输入+输出) 只有 KV 容量的 {ratio:.2f} 倍（下限 {MIN_PRESSURE_OVERSUBSCRIPTION}），"
            "任何到达率都压不出持续抢占；改模板的 max_num_seqs 或负载长度并重测容量，"
            "不通过降低 util 或缩小 KV 制造压力")
    t3p["scenarios"] = {f"rate_{r:g}": {"offered_rate_req_s": float(r)} for r in rates}
    doc["matrix"]["table3_pressure"] = t3p
    return doc


def _results(batch: Path, table: str) -> list[dict]:
    return [_load(p) for p in sorted((batch / "pilot" / table).glob("*/result.json"))]


def stretch_report(batch: Path) -> list[dict]:
    rows = []
    for cell in _results(batch, "table2"):
        obs = cell.get("observation") or {}
        cohort = obs.get("cohort") or []
        rows.append({
            "scenario": cell.get("scenario"), "status": cell.get("status"),
            "stretch": (cell.get("workload") or {}).get("trace_time_stretch"),
            "cohort": len(cohort),
            "timed_out": sum(bool(r.get("timed_out")) for r in cohort),
            "incomplete": sum(not r.get("completed") for r in cohort),
            "ttft_p50_s": obs.get("ttft_p50_s"), "ttft_p95_s": obs.get("ttft_p95_s"),
            "measurement_duration_s": obs.get("measurement_duration_s"),
        })
    return sorted(rows, key=lambda r: r["stretch"] or 0)


def pressure_report(batch: Path) -> list[dict]:
    keys = ("output_throughput_tok_s", "completed_rate_req_s", "offered_rate_req_s",
            "servegen_rate_scale", "arrival_rate_req_s", "e2e_p95_s", "e2e_p99_s", "ttft_p50_s",
            "ttft_p95_s", "itl_p99_s",
            "max_itl_p99_s", "request_tpot_p50_s", "cohort_requests", "num_timed_out", "incomplete",
            "preemptions", "cohort_preempted_requests", "repeat_preemptions",
            "recomputed_prefill_tokens", "kv_utilization_peak", "running_requests_peak",
            "waiting_first_quarter_mean", "waiting_last_quarter_mean", "in_system_first_quarter_mean",
            "in_system_last_quarter_mean", "headroom_deferrals")
    rows = []
    for cell in _results(batch, "table3_pressure"):
        obs = cell.get("observation") or {}
        resolved = cell.get("resolved_config") or {}
        workload = cell.get("workload") or {}
        try:
            ratio = pressure_oversubscription(
                resolved["max_num_seqs"], workload["prompt_tokens"], workload["output_tokens"],
                resolved["num_kvcache_blocks"], resolved["kvcache_block_size"])
        except (KeyError, TypeError):
            ratio = None
        rows.append({"scenario": cell.get("scenario"), "status": cell.get("status"),
                     "max_num_batched_tokens": resolved.get("max_num_batched_tokens"),
                     "max_num_seqs": resolved.get("max_num_seqs"),
                     "num_kvcache_blocks": resolved.get("num_kvcache_blocks"),
                     "kv_oversubscription": ratio,
                     **{key: obs.get(key) for key in keys}})
    return sorted(rows, key=lambda r: r.get("offered_rate_req_s") or r.get("servegen_rate_scale") or 0)


# ServeGen 基线 pilot 的可持续判据：完成跟得上到达、系统内请求数不持续增长、无超时/未完成。
SUSTAINABLE_COMPLETION_RATIO = 0.9
SUSTAINABLE_IN_SYSTEM_GROWTH = 1.25


def _servegen_sustainable(row: dict) -> bool:
    arrival, completed = row.get("arrival_rate_req_s"), row.get("completed_rate_req_s")
    first, last = row.get("in_system_first_quarter_mean"), row.get("in_system_last_quarter_mean")
    if row.get("status") != "ok" or row.get("num_timed_out") or row.get("incomplete"):
        return False
    if not arrival or completed is None or first is None or last is None:
        return False
    # 系统内请求数允许一个小的绝对余量：低负载下首段接近 0，纯比例会误判正常波动。
    return (completed / arrival >= SUSTAINABLE_COMPLETION_RATIO
            and last <= SUSTAINABLE_IN_SYSTEM_GROWTH * first + 2)


def report(capacity: dict | None, stretch_batch: Path | None, pressure_batch: Path | None,
           natural_pressure: bool = False) -> dict:
    """汇总建议值。只给依据，不代替判断：阈值见 docs/benchmark-27b.md 的标定步骤。"""
    out: dict[str, Any] = {"suggested": {}, "evidence": {}}
    if capacity:
        out["evidence"]["capacity"] = capacity
        pins = {key: entry["pin"] for key, entry in capacity["tables"].items()}
        out["suggested"].update({
            "matrix.table1.engine_overrides.num_kvcache_blocks": pins.get("table1"),
            "matrix.table2.engine_overrides.num_kvcache_blocks": pins.get("table2/probe"),
            "matrix.table3.engine_overrides.num_kvcache_blocks": pins.get("table3"),
        })
        # 自然容量协议下压力表不钉共同容量；各 S 候选的自然容量只作为证据留在 evidence 里。
        if not natural_pressure:
            out["suggested"]["matrix.table3_pressure.engine_overrides.num_kvcache_blocks（按所选步预算）"] = {
                key.split("/", 1)[1]: pin for key, pin in pins.items()
                if key.startswith("table3_pressure/")}
    if stretch_batch:
        rows = stretch_report(stretch_batch)
        out["evidence"]["stretch"] = rows
        ok = [r["stretch"] for r in rows if r["status"] == "ok" and r["cohort"]
              and r["timed_out"] == 0 and r["incomplete"] == 0]
        # 最小的能完整 drain 的拉伸：更小会让 no_prefix 排队超时，更大会稀释前缀缓存要解决的排队压力。
        out["suggested"]["matrix.table2.scenarios.*.trace_time_stretch"] = min(ok) if ok else None
    if pressure_batch:
        rows = pressure_report(pressure_batch)
        out["evidence"]["pressure"] = rows
        if any(r.get("servegen_rate_scale") is not None for r in rows):
            # ServeGen 档：只筛掉明显不可持续的点，是否抢占不参与；TTFT/TPOT 是否可接受由人判断，
            # 所以候选连同这些指标一起列出，不是自动选点。
            out["suggested"]["matrix.table3_pressure ServeGen 可持续候选（需人工确认延迟）"] = [
                {key: r.get(key) for key in (
                    "servegen_rate_scale", "max_num_seqs", "arrival_rate_req_s", "completed_rate_req_s",
                    "in_system_first_quarter_mean", "in_system_last_quarter_mean", "ttft_p95_s",
                    "request_tpot_p50_s", "e2e_p99_s", "cohort_preempted_requests")}
                for r in rows if _servegen_sustainable(r)]
            return out
        # 测量窗内零完成说明单请求寿命长于窗口，pilot 还没进入稳态，其抢占计数不能当压力证据。
        established = [r for r in rows if r["status"] == "ok" and (r["preemptions"] or 0) > 0
                       and (r["completed_rate_req_s"] or 0) > 0
                       and not r["num_timed_out"] and not r["incomplete"]]
        out["suggested"]["matrix.table3_pressure 候选（已出现抢占、窗内有完成且全部完成）"] = [
            {"offered_rate_req_s": r["offered_rate_req_s"],
             "max_num_batched_tokens": r["max_num_batched_tokens"]} for r in established]
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="benchmark/readme-27b.json", help="冻结模板（含 TBD）")
    sub = parser.add_subparsers(dest="command", required=True)

    probe = sub.add_parser("make-probe", help="生成容量探针配置")
    probe.add_argument("--pressure-batched", type=int, nargs="+", default=[1024, 2048])
    probe.add_argument("--pressure-seqs", type=int, nargs="+", default=[128, 256],
                       help="ServeGen 压力档的 S 候选")
    probe.add_argument("--out", required=True)

    cap = sub.add_parser("capacity", help="从探针批次提取自然容量与共同钉值")
    cap.add_argument("--batch", required=True)
    cap.add_argument("--out", required=True)

    stretch = sub.add_parser("make-stretch", help="生成表 2 拉伸 pilot 配置")
    stretch.add_argument("--capacity", required=True)
    stretch.add_argument("--stretch", type=float, nargs="+", default=[6.0, 9.0])
    stretch.add_argument("--window-s", type=float, default=60.0)
    stretch.add_argument("--out", required=True)

    pressure = sub.add_parser("make-pressure", help="生成压力档 pilot 配置")
    pressure.add_argument("--capacity", required=True)
    pressure.add_argument("--batched", type=int, required=True)
    pressure.add_argument("--rates", type=float, nargs="+", required=True)
    pressure.add_argument("--prompt-tokens", type=int)
    pressure.add_argument("--output-tokens", type=int)
    pressure.add_argument("--warmup-s", type=float, default=60.0)
    pressure.add_argument("--measurement-s", type=float, default=180.0)
    pressure.add_argument("--out", required=True)

    sgp = sub.add_parser("make-servegen-pilot", help="生成 ServeGen 基线 pilot 配置")
    sgp.add_argument("--rate-scales", type=float, nargs="+", required=True)
    sgp.add_argument("--max-num-seqs", type=int, default=128)
    sgp.add_argument("--warmup-s", type=float, default=300.0)
    sgp.add_argument("--measurement-s", type=float, default=600.0)
    sgp.add_argument("--out", required=True)

    rep = sub.add_parser("report", help="汇总各 TBD 的建议值（不回填）")
    rep.add_argument("--capacity")
    rep.add_argument("--stretch-batch")
    rep.add_argument("--pressure-batch")
    rep.add_argument("--out")

    args = parser.parse_args(argv)
    base = _load(args.base)
    if args.command == "make-probe":
        _write(make_probe(base, args.pressure_batched, tuple(args.pressure_seqs)), args.out)
    elif args.command == "capacity":
        result = extract_capacity(Path(args.batch), base)
        _write(result, args.out)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 1 if result["errors"] else 0
    elif args.command == "make-stretch":
        _write(make_stretch(base, _load(args.capacity), args.stretch, args.window_s), args.out)
    elif args.command == "make-servegen-pilot":
        _write(make_servegen_pilot(base, args.rate_scales, args.max_num_seqs, args.warmup_s,
                                   args.measurement_s), args.out)
    elif args.command == "make-pressure":
        _write(make_pressure(base, _load(args.capacity), args.batched, args.rates,
                             args.prompt_tokens, args.output_tokens, args.warmup_s,
                             args.measurement_s), args.out)
    else:
        result = report(_load(args.capacity) if args.capacity else None,
                        Path(args.stretch_batch) if args.stretch_batch else None,
                        Path(args.pressure_batch) if args.pressure_batch else None,
                        natural_pressure=base["matrix"]["table3_pressure"].get("capacity_policy") == "natural")
        text = json.dumps(result, ensure_ascii=False, indent=2)
        if args.out:
            Path(args.out).write_text(text + "\n", encoding="utf-8")
        print(text)
        print("\n以上仅为建议值：确认后手动写入 benchmark/readme-27b-frozen.json，"
              "同时填写 metadata.calibration_note；本工具不回填、不启动正式批次。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
