"""编排层：把臂定义翻译成显式 engine kwargs，跑一格，按协议落盘。

两条纪律写死在这里：

1. 执行配置只来自臂定义与冻结配置，绝不从模型目录名推断。本仓库出现过按路径名
   决定 producer fusion 的写法，换一次产物路径就会静默改变被测配置。
2. 落盘记录的是 worker 回填的**真实** Config，且与请求值不一致时直接报错——
   把请求值当结果记下来，等于让一张表声称自己测了从未执行过的配置。
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from benchmark.config import (
    ARM_TABLES,
    MTP_FIELDS,
    PATHS,
    QWEN35_PRODUCER_FIELDS,
    RESOLVED_CONFIG_FIELDS,
    SYNTHETIC_PROMPT_TABLES,
    TABLES,
    arm_definitions,
    engine_config_kwargs,
    fixed_backend_fields,
    synthetic_prompt_tokens,
    table_spec,
)
from benchmark.summary import CELL_SCHEMA, record_in_index

_REPO_ROOT = Path(__file__).resolve().parents[1]


class OrchestratorError(RuntimeError):
    """臂定义、配置传递或真实回填不自洽。一律中止，不降级继续跑。"""


Worker = Callable[[dict], dict]


def arm_engine_kwargs(table: str, arm: str, *, models: dict[str, str],
                      overrides: dict[str, Any] | None = None,
                      arm_set: str | None = None) -> tuple[str, dict[str, Any]]:
    """返回该臂的 (模型路径, engine kwargs)。

    合并顺序是「路径 → 表级 overrides → 臂字段」：表级 overrides 给的是本轮冻结的
    预算类参数（例如 host 层字节数），臂字段是消融轴本身，必须能压过表级默认，
    否则 `gpu_only` 这种「显式取 0」的档会被表级预算悄悄打开。
    """
    try:
        arms = arm_definitions(table, arm_set)
    except ValueError as exc:
        raise OrchestratorError(str(exc)) from exc
    if arms is None:
        raise OrchestratorError(f"未知表 {table!r}；可用：{sorted(ARM_TABLES)}")
    if arm not in arms:
        raise OrchestratorError(f"未知臂 {arm!r}（表 {table}）；可用：{sorted(arms)}")

    spec = dict(arms[arm])
    path_name = spec.pop("path")
    path = PATHS[path_name]
    kwargs: dict[str, Any] = {**path["kwargs"], **(overrides or {}), **spec}

    # 原精度路径不能带 W8A8 专属开关：Config 会显式拒绝，而在这里漏掉边界的表现是
    # 「某一档根本建不起来」，比在臂定义里少写一个字段更难查。
    if "quantization" not in kwargs:
        leaked = sorted(k for k in kwargs if k.startswith("w8a8_"))
        if leaked:
            raise OrchestratorError(f"原精度路径 {path_name} 不能携带 W8A8 专属开关：{leaked}")
    try:
        kwargs = engine_config_kwargs(kwargs)
    except ValueError as exc:
        raise OrchestratorError(str(exc)) from exc
    return models[path["model_key"]], kwargs


@dataclass(frozen=True, slots=True)
class FrozenBatch:
    """一次冻结批次的执行意图。矩阵与预算都在这里，跑的时候不再有隐含默认值。"""

    batch_id: str
    models: dict[str, str]
    workload: dict[str, Any]
    matrix: dict[str, dict[str, Any]]
    metadata: dict[str, Any] = field(default_factory=dict)

    def table_matrix(self, table: str) -> dict[str, Any]:
        if table not in self.matrix:
            raise OrchestratorError(f"冻结矩阵缺少表 {table!r}")
        return self.matrix[table]


@dataclass(frozen=True, slots=True)
class CellRequest:
    batch_id: str
    table: str
    arm: str
    group: int
    concurrency: int
    seed: int
    model_path: str
    engine_kwargs: dict[str, Any]
    # Table 2 的场景轴；其它表保持空串，避免为无关表引入另一套 request 类型。
    scenario: str = ""
    workload: dict[str, Any] = field(default_factory=dict)

    @property
    def cell_dirname(self) -> str:
        """目录名带上该表的配对键，保证同表内一格一目录、不同格不相撞。"""
        parts = [self.arm]
        for key in TABLES[self.table].pair_keys:
            parts.append(f"{key[0]}{getattr(self, key)}")
        return "-".join(parts)

    def to_payload(self) -> dict:
        return {
            "batch_id": self.batch_id, "table": self.table, "arm": self.arm,
            "group": self.group, "concurrency": self.concurrency, "seed": self.seed,
            "scenario": self.scenario, "model_path": self.model_path,
            "engine_kwargs": dict(self.engine_kwargs),
            "workload": dict(self.workload),
        }


def _arm_order_for_group(matrix: dict[str, Any], arms: tuple[str, ...], group: int) -> list[str]:
    """读取预存组次顺序；pilot 未提供时仍按既有交替规则生成。"""
    saved = matrix.get("arm_order_by_group")
    if saved is None:
        return list(arms) if group % 2 == 0 else list(reversed(arms))
    if len(saved) <= group:
        raise OrchestratorError(f"arm_order_by_group 缺少 group={group} 的顺序")
    order = list(saved[group])
    if len(order) != len(arms) or set(order) != set(arms):
        raise OrchestratorError(
            f"group={group} 的臂顺序必须恰好是 {list(arms)} 的一个排列，实际 {order}"
        )
    return order


def build_cell_requests(frozen: FrozenBatch, tables: tuple[str, ...] | None = None) -> list[CellRequest]:
    """展开冻结矩阵。正式批次读取预存顺序，pilot 缺省时按组交替。"""
    tables = tuple(frozen.matrix) if tables is None else tables
    requests: list[CellRequest] = []
    for table in tables:
        matrix = frozen.table_matrix(table)
        spec = table_spec(table, matrix)
        overrides = matrix.get("engine_overrides", {})
        by_arm = matrix.get("engine_overrides_by_arm", {})
        # 每张表可以覆盖 workload：容量与 PPL 的预算本来就与 TPOT 不同，
        # 强行共用一份 workload 会让某个子协议悄悄跑在别人的预算上。
        workload = {**frozen.workload, **matrix.get("workload", {})}
        scenarios = matrix.get("scenarios")
        # 场景对象里除 workload 覆盖外还可以带两个保留键：`engine_overrides`（场景级预算，
        # 例如 GPU checkpoint 槽位数）与 `arms`（该场景展开的臂白名单，例如与槽位无关的
        # no_prefix 只跑一个场景）。两者从 workload 里剥掉，否则同一配对单元的 workload
        # 身份会带上引擎参数。
        scenario_workloads: list[tuple[str, dict[str, Any], dict[str, Any], tuple[str, ...]]]
        if scenarios is None:
            scenario_workloads = [("", {}, {}, spec.arms)]
        elif isinstance(scenarios, dict) and scenarios:
            scenario_workloads = []
            for scenario, scenario_spec in scenarios.items():
                if not isinstance(scenario, str) or not scenario:
                    raise OrchestratorError(f"{table}.scenarios 含非法场景名 {scenario!r}")
                if not isinstance(scenario_spec, dict):
                    raise OrchestratorError(f"{table}.scenarios[{scenario!r}] 必须是 workload 对象")
                scenario_spec = dict(scenario_spec)
                scenario_engine = scenario_spec.pop("engine_overrides", {})
                scenario_arms = tuple(scenario_spec.pop("arms", spec.arms))
                unknown = sorted(set(scenario_arms) - set(spec.arms))
                if unknown or not scenario_arms:
                    raise OrchestratorError(
                        f"{table}.scenarios[{scenario!r}].arms 非法：{list(scenario_arms)}")
                scenario_workloads.append((scenario, scenario_spec, scenario_engine, scenario_arms))
        else:
            raise OrchestratorError(f"{table}.scenarios 必须是非空对象")
        concurrencies = [int(c) for c in matrix.get("concurrency", [1])]
        seeds = [int(s) for s in matrix.get("seeds", [0])]
        groups = int(matrix.get("groups", len(seeds)))
        for group in range(groups):
            arms = _arm_order_for_group(matrix, spec.arms, group)
            seed = seeds[group % len(seeds)]
            for scenario, scenario_overrides, scenario_engine, scenario_arms in scenario_workloads:
                scenario_workload = {**workload, **scenario_overrides}
                for arm in arms:
                    if arm not in scenario_arms:
                        continue
                    model_path, kwargs = arm_engine_kwargs(
                        table, arm, models=frozen.models,
                        overrides={**overrides, **scenario_engine, **by_arm.get(arm, {})},
                        arm_set=matrix.get("arm_set"),
                    )
                    for concurrency in concurrencies:
                        requests.append(CellRequest(
                            batch_id=frozen.batch_id, table=table, arm=arm, group=group,
                            concurrency=concurrency, seed=seed, model_path=model_path,
                            scenario=scenario, engine_kwargs=kwargs,
                            workload=dict(scenario_workload),
                        ))
    return requests


def check_resolved(label: str, requested: dict, resolved: dict) -> None:
    """逐项核对请求值与真实 Config；任何一项对不上都说明这格测的不是它声称的配置。

    `label` 只进错误信息。性能格必须以真实 Config 为准，不能把请求值当作执行事实。
    """
    drift = {}
    for key, value in requested.items():
        if key not in resolved:
            continue
        actual = resolved[key]
        if key == "kvcache_dtype" and actual != value:
            from myvllm.engine.kv.quant import normalize_kvcache_dtype

            if normalize_kvcache_dtype(actual) == normalize_kvcache_dtype(value):
                continue
        if actual != value:
            drift[key] = {"requested": value, "actual": actual}
    missing = [f for f in RESOLVED_CONFIG_FIELDS if f not in resolved]
    fixed = fixed_backend_fields(resolved.get("quantization"), resolved.get("kvcache_dtype", "bf16"))
    missing.extend(key for key in fixed if key not in resolved)
    for key, expected in fixed.items():
        if key in resolved and resolved[key] != expected:
            drift[key] = {"expected": expected, "actual": resolved[key]}
    if drift:
        raise OrchestratorError(f"{label} 的请求配置与真实 Config 漂移：{drift}")
    if requested.get("speculative_method") == "mtp":
        missing.extend(name for name in MTP_FIELDS if name not in resolved)
    if missing:
        raise OrchestratorError(
            f"{label} 的回填配置缺字段 {missing}；无法回答这次运行跑的是什么"
        )


def _check_resolved(request: CellRequest, resolved: dict) -> None:
    scenario = f" scenario={request.scenario}" if request.scenario else ""
    check_resolved(f"{request.table}/{request.arm} g{request.group}{scenario}",
                   request.engine_kwargs, resolved)


def check_fusion_wiring(label: str, resolved: dict, observation: dict) -> None:
    """Table 1 的 decode core 轴必须真的改变 GDN decode Gated RMSNorm 的位置。

    core=cuda 时 Gated RMSNorm 在 core epilogue 内完成，其后恒为独立 per-token 量化，
    producer 开关不改变这一段。`gdn_decode_norm_in_core` 由各层 `decode_core_backend`
    推出，只证明接线配置一致，不证明 GatedNorm 变体 kernel 已执行。
    """
    capability = observation.get("producer_fusion_capability")
    if not isinstance(capability, dict) or "gdn_decode_norm_in_core" not in capability:
        raise OrchestratorError(f"{label} 没有回报 gdn_decode_norm_in_core，无法判断 decode core 是否接上")
    core = resolved.get("gdn_decode_core_backend")
    in_core = bool(capability["gdn_decode_norm_in_core"])
    if in_core != (core == "cuda"):
        raise OrchestratorError(
            f"{label} 的 GDN decode Gated RMSNorm 位置与臂定义不符："
            f"core={core!r}，gdn_decode_norm_in_core={in_core}"
        )


def run_cell(request: CellRequest, *, batch_dir: Path | str, phase: str,
             frozen_fingerprint: str, worker: Worker,
             artifact_path: Path | str | None = None,
             dataset_fingerprint: str = "") -> dict:
    """跑一格并原子落盘（结果 + protocol manifest + 批次索引）。

    失败格照样落盘且**不截断** stdout/stderr：只留成功臂的结果表答不出「哪些配置
    根本跑不起来」，而那恰恰是最该出现在报告里的信息。
    """
    from benchmark.protocol import fingerprint_dataset

    if not dataset_fingerprint and request.table in SYNTHETIC_PROMPT_TABLES:
        # 合成 prompt 也是"实际喂进模型的样本"：没有指纹的运行按 protocol 的判定
        # 只能算探索性结果，不能进正式表。
        prompts = synthetic_prompt_tokens(request.concurrency,
                                          int(request.workload["prompt_tokens"]))
        dataset_fingerprint = fingerprint_dataset({"tokens": p} for p in prompts)
    elif not dataset_fingerprint and request.table == "tableA_capacity":
        # 容量子协议只构建引擎，没有请求数据。仍给这份“空 workload”一个稳定身份，
        # 让 protocol 能区分“这里本来没有数据”和“调用方忘了记录数据指纹”。
        dataset_fingerprint = fingerprint_dataset(({"protocol": "engine_capacity_only"},))

    result = worker(request.to_payload())
    # PPL 这类要读完真实语料才算得出指纹的表，由 worker 回报；合成 prompt 的表在上面预先算好。
    dataset_fingerprint = result.get("dataset_fingerprint") or dataset_fingerprint
    status = result.get("status", "error")
    resolved = dict(result.get("resolved_config", {}))
    if status == "ok":
        _check_resolved(request, resolved)
        if request.table == "table1":
            check_fusion_wiring(f"{request.table}/{request.arm} g{request.group}", resolved,
                                dict(result.get("observation", {})))

    cell = {
        "schema": CELL_SCHEMA,
        "batch_id": request.batch_id,
        "phase": phase,
        "table": request.table,
        "arm": request.arm,
        "group": request.group,
        "concurrency": request.concurrency,
        "seed": request.seed,
        "scenario": request.scenario,
        "dataset_seed": _dataset_seed(request),
        "status": status,
        "observation": dict(result.get("observation", {})),
        "resolved_config": resolved,
        # compile 模式由 worker 进程回报：入口不经 pytest 运行，进程环境与 pytest
        # 路径的默认取值并不相同，落盘的必须是实际生效的那个。
        "compile_mode": dict(result.get("compile_mode", {})),
        "requested_engine_kwargs": dict(request.engine_kwargs),
        "workload": dict(request.workload),
        "stdout": result.get("stdout", ""),
        "stderr": result.get("stderr", ""),
        "error": result.get("error", ""),
        "frozen_fingerprint": frozen_fingerprint,
    }

    write_cell_document(cell, request, batch_dir=batch_dir, phase=phase,
                        frozen_fingerprint=frozen_fingerprint, artifact_path=artifact_path,
                        dataset_fingerprint=dataset_fingerprint)
    return cell


def _dataset_seed(request: CellRequest) -> int:
    """返回实际生成数据的 seed；group seed 只用于配对，不能冒充数据 seed。"""
    if request.table in SYNTHETIC_PROMPT_TABLES or request.table == "tableA_capacity":
        return 0
    return request.seed


def _manifest_warmup(request: CellRequest) -> int:
    if request.table in ("table1", "tableA_tpot", "table2", "table3_pressure"):
        return 1
    return 0


def write_cell_document(cell: dict, request: CellRequest, *, batch_dir: Path | str, phase: str,
                        frozen_fingerprint: str, artifact_path: Path | str | None = None,
                        dataset_fingerprint: str = "") -> Path:
    """原子写一格：结果 + protocol manifest + 批次索引条目。"""
    from benchmark.protocol import write_result_document

    root = Path(batch_dir) / phase
    cell_dir = root / request.table / request.cell_dirname
    cell_dir.mkdir(parents=True, exist_ok=True)
    result_path = cell_dir / "result.json"
    write_result_document(
        result_path, cell,
        config={"batch_id": request.batch_id, "phase": phase,
                "frozen_fingerprint": frozen_fingerprint, **request.to_payload(),
                "group_seed": request.seed, "seed": _dataset_seed(request)},
        artifact_path=artifact_path,
        dataset_fingerprint=dataset_fingerprint,
        warmup=_manifest_warmup(request),
        repeats=int(request.workload.get("repeats", 1)),
    )
    record_in_index(batch_dir, result_path, phase=phase,
                    frozen_fingerprint=frozen_fingerprint)
    return result_path


def _decode_worker(payload: dict, workdir: Path | str) -> dict:
    from benchmark.subprocess_quant import WorkerRequest, run_worker

    engine_kwargs = payload["engine_kwargs"]
    request = WorkerRequest(
        operation="readme_fp8_cell",
        model_path=payload["model_path"],
        quantization=engine_kwargs.get("quantization"),
        kvcache_dtype=engine_kwargs.get("kvcache_dtype", "bf16"),
        config=payload,
    )
    return run_worker(request, str(workdir))


def _ppl_worker(payload: dict, workdir: Path | str) -> dict:
    """Table A 的 PPL 子协议：复用既有 `ppl_eval`，但把 fusion/backend 显式钉死。

    PPL 与 TPOT、容量各有自己的显存预算（2048 上下文的输出 logits 在 Qwen3.5 的
    248,320 词表上就要约 970 MiB），因此它是独立子协议，不共用 TPOT 的 workload。
    """
    from benchmark.subprocess_quant import WorkerRequest, run_worker

    engine_kwargs = dict(payload["engine_kwargs"])
    workload = payload["workload"]
    config = {
        "mode": workload.get("ppl_mode", "cache_aware"),
        "context_length": int(workload["context_length"]),
        "stride": int(workload["stride"]),
        "cache_chunk_size": int(workload["cache_chunk_size"]),
        "seed": int(payload["seed"]),
        "corpus": workload["corpus"],
        "max_corpus_tokens": workload.get("max_corpus_tokens"),
        "gpu_memory_utilization": engine_kwargs["gpu_memory_utilization"],
        "enable_prefix_cache": engine_kwargs["enable_prefix_cache"],
        "kvcache_block_size": engine_kwargs["kvcache_block_size"],
        "engine_kwargs": engine_kwargs,
    }
    request = WorkerRequest(
        operation="ppl_eval",
        model_path=payload["model_path"],
        quantization=engine_kwargs.get("quantization"),
        kvcache_dtype=engine_kwargs.get("kvcache_dtype", "bf16"),
        config=config,
    )
    result = run_worker(request, str(workdir))
    cell = result["cell"]
    return {
        "status": "ok",
        "compile_mode": result.get("compile_mode", {}),
        "observation": {
            "ppl": cell["ppl"], "mean_nll": cell["mean_nll"],
            "num_scored_tokens": cell["num_scored_tokens"],
            "num_windows": cell["num_windows"],
            "actual_corpus_tokens": cell["actual_corpus_tokens"],
            "hybrid_state_allocation": cell.get("hybrid_state_allocation", {}),
        },
        "resolved_config": result["resolved_config"],
        "dataset_fingerprint": result["dataset_fingerprint"],
        "stdout": result.get("stdout", ""), "stderr": result.get("stderr", ""), "error": "",
    }


_TABLE_WORKERS = {
    "table1": _decode_worker,
    "tableA_tpot": _decode_worker,
    "tableA_capacity": _decode_worker,
    "tableA_ppl": _ppl_worker,
}


def subprocess_worker(payload: dict, *, workdir: Path | str) -> dict:
    """真实 worker：每格一个刚启动的子进程，按表分派到对应的既有测量入口。

    子进程崩溃时 `run_worker` 会把完整 stdout/stderr 放进异常——原样保留，不截断：
    截断后的错误经常正好丢掉真正的首行异常。
    """
    table = payload["table"]
    runner = _TABLE_WORKERS.get(table)
    if runner is None:
        raise OrchestratorError(f"表 {table!r} 还没有接入真实 worker")
    try:
        return runner(payload, workdir)
    except (RuntimeError, OSError, KeyError) as exc:
        return {"status": "error", "observation": {}, "resolved_config": {},
                "stdout": "", "stderr": str(exc), "error": f"worker_failed: {exc!r}"}


_PLACEHOLDER_TOKENS = ("TBD", "待测", "TODO", "XXX")


def _reject_placeholders(node, path: str = "$") -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            _reject_placeholders(value, f"{path}.{key}")
    elif isinstance(node, list):
        for index, value in enumerate(node):
            _reject_placeholders(value, f"{path}[{index}]")
    elif isinstance(node, str):
        for token in _PLACEHOLDER_TOKENS:
            if token in node:
                raise OrchestratorError(f"冻结配置 {path} 仍是占位符 {token!r}：{node!r}")


def load_frozen(path: Path | str) -> tuple[FrozenBatch, str]:
    """读入冻结配置并返回 (批次, 指纹)。

    指纹是文件内容的 sha256：改一个数就换指纹，落盘的每一格都带着它，
    因此「两格是不是同一份冻结配置跑的」是可校验的，而不靠人记。
    """
    import json
    from hashlib import sha256

    path = Path(path)
    raw = path.read_bytes()
    payload = json.loads(raw.decode("utf-8"))
    missing = [k for k in ("batch_id", "models", "workload", "matrix") if k not in payload]
    if missing:
        raise OrchestratorError(f"冻结配置缺字段 {missing}：{path}")
    _reject_placeholders(payload)
    for key, model_path in payload["models"].items():
        if not Path(model_path).expanduser().is_dir():
            raise OrchestratorError(f"冻结配置的模型路径不存在：{key}={model_path}")
    frozen = FrozenBatch(
        batch_id=payload["batch_id"],
        models={k: str(Path(v).expanduser()) for k, v in payload["models"].items()},
        workload=payload["workload"],
        matrix=payload["matrix"],
        metadata=dict(payload.get("metadata", {})),
    )
    return frozen, sha256(raw).hexdigest()


# --- Table 2：serving 前缀复用 -----------------------------------------------------


def _span(rows: list[dict], key: str) -> int | None:
    """measurement 段内某个累计量的净增量；缺列时返回 None 而不是 0。"""
    values = [row[key] for row in rows if row.get(key) is not None]
    return values[-1] - values[0] if values else None


def _table2_resolved_config(payload: dict, cell: dict) -> dict:
    engine_kwargs = payload["engine_kwargs"]
    workload = payload["workload"]
    fixed = fixed_backend_fields(cell.get("resolved_quantization"), cell["kvcache_dtype"])
    return {
        **{key: cell[key] for key in fixed},
        "model": payload["model_path"],
        "quantization": cell.get("resolved_quantization"),
        "kvcache_dtype": cell["kvcache_dtype"],
        "kvcache_block_size": cell.get("kvcache_block_size", engine_kwargs.get("kvcache_block_size")),
        "num_kvcache_blocks": cell["kv_blocks"],
        "max_model_len": cell["max_model_len"],
        "max_num_batched_tokens": cell["max_num_batched_tokens"],
        "max_num_seqs": cell["max_num_seqs"],
        "gpu_memory_utilization": float(workload.get(
            "gpu_memory_utilization", engine_kwargs.get("gpu_memory_utilization"))),
        "enforce_eager": bool(engine_kwargs.get("enforce_eager", True)),
        "gdn_decode_core_backend": cell["gdn_decode_core_backend"],
        "gdn_state_dtype": cell["gdn_state_dtype"],
        "w8a8_producer_fusion": cell["w8a8_producer_fusion"],
        "preemption_recovery": cell["preemption_recovery"],
        "preemption_watermark": cell["preemption_watermark"],
        "enable_prefix_cache": cell["enable_prefix_cache"],
        **{name: cell[name] for name in QWEN35_PRODUCER_FIELDS},
        **{name: cell[name] for name in MTP_FIELDS if name in cell},
        **{key: cell[key] for key in cell
           if key.startswith("hybrid_state_") and key != "hybrid_state_allocation"},
    }


def _table2_request_observations(cell: dict, workload: dict) -> list[dict]:
    from benchmark.serving_metrics import meets_joint_slo, request_tpot_s, ttft_s

    cohort = [record for record in cell.get("records", ()) if record.get("phase") == "measurement"]
    prompt_tokens = cell.get("request_prompt_tokens") or []
    oracle = cell.get("request_oracle_reuse_tokens") or []
    return [{
        "request_id": record["request_id"],
        "prompt_tokens": prompt_tokens[record["request_id"]] if prompt_tokens else None,
        "oracle_reuse_tokens": oracle[record["request_id"]] if oracle else None,
        "executed_prefill_tokens": record.get("executed_prefill_tokens"),
        "num_output_tokens": record.get("num_output_tokens"),
        "ttft_s": ttft_s(record),
        "request_tpot_s": request_tpot_s(record),
        "slo_ok": meets_joint_slo(
            record, ttft_ms=float(workload["slo_ttft_ms"]),
            tpot_ms=float(workload["slo_tpot_ms"]),
        ),
        "timed_out": bool(record.get("timed_out")),
        "completed": record.get("completed_at_s") is not None,
    } for record in cohort]


def _servegen_config(workload: dict) -> dict:
    """ServeGen 推理负载的 worker 配置：到达与长度由 client × 时段参数生成，强度只由 rate_scale 调。"""
    from benchmark.servegen_trace import directory_sha256

    directory = _REPO_ROOT / workload["servegen_dir"]
    if not directory.is_dir():
        raise OrchestratorError(f"缺少 ServeGen 数据目录 {directory}")
    digest = directory_sha256(directory)
    if digest != workload["servegen_sha256"]:
        raise OrchestratorError(f"ServeGen 数据指纹不符：期望 {workload['servegen_sha256']}，实际 {digest}")
    input_cap = workload.get("servegen_input_cap")
    output_cap = workload.get("servegen_output_cap")
    # 上限必须显式：要保留完整长尾就填数据最大值。否则超长请求会在引擎入口失败，
    # 等于静默改变了负载。
    if type(input_cap) is not int or type(output_cap) is not int \
            or input_cap < 1 or output_cap < 1:
        raise OrchestratorError("ServeGen 负载必须显式给出正整数 servegen_input_cap / servegen_output_cap")
    if input_cap + output_cap > int(workload["max_model_len"]):
        raise OrchestratorError(
            f"servegen_input_cap + servegen_output_cap = {input_cap + output_cap} "
            f"超过 max_model_len={workload['max_model_len']}")
    # 分段速率（平稳 → 洪峰 → 回落）与单一 rate_scale 二选一。段首尾相接铺满整个会话，
    # 所以总时长必须等于 warmup + measurement，否则有一段到达会落在会话之外或留出空白。
    start_s = workload.get("servegen_start_s")
    if (not isinstance(start_s, (int, float)) or isinstance(start_s, bool)
            or not math.isfinite(start_s) or start_s < 0):
        raise OrchestratorError("servegen_start_s 必须是有限非负数")
    for key in ("warmup_duration_s", "measurement_duration_s"):
        value = workload.get(key)
        if (not isinstance(value, (int, float)) or isinstance(value, bool)
                or not math.isfinite(value) or value < 0
                or (key == "measurement_duration_s" and value == 0)):
            raise OrchestratorError(f"ServeGen {key} 必须是有限数，预热非负、测量为正")
    segments = workload.get("servegen_rate_segments")
    if segments is not None:
        if "servegen_rate_scale" in workload:
            raise OrchestratorError("servegen_rate_segments 与 servegen_rate_scale 只能给一个")
        if (not isinstance(segments, list) or not segments
                or any(not isinstance(seg, list) or len(seg) != 2
                       or any(not isinstance(v, (int, float)) or isinstance(v, bool)
                              or not math.isfinite(v) or v <= 0 for v in seg)
                       for seg in segments)):
            raise OrchestratorError("servegen_rate_segments 必须是非空的 [时长 s, rate_scale] 正数对列表")
        total = sum(float(seg[0]) for seg in segments)
        expected = float(workload["warmup_duration_s"]) + float(workload["measurement_duration_s"])
        if abs(total - expected) > 1e-6:
            raise OrchestratorError(
                f"servegen_rate_segments 总时长 {total} s 必须等于 warmup + measurement = {expected} s")
    else:
        scale = workload.get("servegen_rate_scale")
        if (not isinstance(scale, (int, float)) or isinstance(scale, bool)
                or not math.isfinite(scale) or scale <= 0):
            raise OrchestratorError("servegen_rate_scale 必须是有限正数")
    return {
        "traffic_pattern": "servegen",
        "servegen_dir": str(directory),
        "servegen_sha256": digest,
        "servegen_start_s": float(workload["servegen_start_s"]),
        "servegen_rate_scale": (None if segments is not None else float(workload["servegen_rate_scale"])),
        "servegen_rate_segments": (None if segments is None else [[float(d), float(s)] for d, s in segments]),
        "servegen_input_cap": int(input_cap),
        "servegen_output_cap": int(output_cap),
        # 只用于引擎预热的形状；实际长度逐请求来自生成器。
        "prompt_tokens": int(input_cap),
        "output_tokens": 0,
        "offered_rate_req_s": 0.0,
        "warmup_duration_s": float(workload["warmup_duration_s"]),
        "measurement_duration_s": float(workload["measurement_duration_s"]),
    }


def _rollout_config(workload: dict, seed: int | None = None) -> dict:
    """校验 rollout 输入文件并构造 worker 配置。

    缺省全部在 t=0 提交，测量窗口只覆盖提交时刻；分组错开到达时窗口覆盖到最后一组到达，
    用与 worker 相同的 `group_arrivals` 和同一个 cell seed 计算。耗时、吞吐及机制计数
    必须读取完整 run_* 指标。
    """
    stage = workload["rollout_stage"]
    if stage not in ("natural", "replay"):
        raise OrchestratorError(f"rollout_stage 只能是 natural 或 replay，实际 {stage!r}")
    files = {"rollout_file": "rollout_sha256"}
    if stage == "replay":
        files["rollout_lengths_file"] = "rollout_lengths_sha256"
    resolved_files = {}
    for key, sha_key in files.items():
        path = _REPO_ROOT / workload[key]
        if not path.is_file():
            raise OrchestratorError(f"缺少 rollout 文件 {path}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != workload[sha_key]:
            raise OrchestratorError(f"{path} sha256 不符：期望 {workload[sha_key]}，实际 {digest}")
        resolved_files[key] = str(path)
        resolved_files[sha_key] = workload[sha_key]
    config = {
        "traffic_pattern": "rollout", "rollout_stage": stage, **resolved_files,
        "prompt_tokens": 512, "output_tokens": 0, "offered_rate_req_s": 0.0,
        "warmup_duration_s": 0.0, "measurement_duration_s": 1.0,
    }
    if "rollout_group_interarrival_s" in workload:
        import json

        from benchmark.rollout_workload import group_arrivals

        interarrival = workload["rollout_group_interarrival_s"]
        groups = len(json.loads(Path(resolved_files["rollout_file"]).read_text(encoding="utf-8"))["prompts"])
        try:
            last_arrival_s = group_arrivals(groups, interarrival, int(seed))[-1]
        except (TypeError, ValueError) as error:
            raise OrchestratorError(f"rollout_group_interarrival_s 非法：{error}") from error
        config.update(rollout_group_interarrival_s=float(interarrival),
                      measurement_duration_s=last_arrival_s + 1.0)
    return config


def _table2_worker_request(payload: dict):
    from benchmark.subprocess_quant import WorkerRequest

    engine_kwargs = dict(payload["engine_kwargs"])
    workload = payload["workload"]
    # 旧 trace 配置靠 trace_path 选择 Mooncake；无 trace 的旧配置默认 revisit。
    # 仅缺省时沿用这些约定，显式给出的未知类型不能被替换成另一种负载。
    traffic_pattern = workload.get("traffic_pattern", "mooncake" if "trace_path" in workload else "revisit")
    if traffic_pattern not in ("mooncake", "servegen", "unique", "revisit", "rollout"):
        raise OrchestratorError(f"不支持 traffic_pattern={traffic_pattern!r}")
    if "trace_path" in workload and traffic_pattern != "mooncake":
        raise OrchestratorError(f"trace_path 与 traffic_pattern={traffic_pattern!r} 冲突；trace 只能使用 mooncake")
    if traffic_pattern == "mooncake" and "trace_path" not in workload:
        raise OrchestratorError("traffic_pattern='mooncake' 必须提供 trace_path")
    # kvcache_block_size 与 quantization/kvcache_dtype 由 op_serving_cell 单独取，
    # 不能同时留在 engine_kwargs 里，否则 LLM(...) 会收到重复关键字。
    block_size = engine_kwargs.pop("kvcache_block_size")
    quantization = engine_kwargs.pop("quantization", None)
    kvcache_dtype = engine_kwargs.pop("kvcache_dtype", "bf16")
    gpu_utilization = engine_kwargs.pop("gpu_memory_utilization")
    enforce_eager = engine_kwargs.pop("enforce_eager")
    config = {
        "seed": int(payload["seed"]),
        "max_model_len": int(workload["max_model_len"]),
        "max_num_batched_tokens": int(workload["max_num_batched_tokens"]),
        "max_num_seqs": int(workload["max_num_seqs"]),
        "kvcache_block_size": block_size,
        "gpu_memory_utilization": gpu_utilization,
        "enforce_eager": enforce_eager,
        "drain_timeout_s": float(workload["drain_timeout_s"]),
        "timeline_bin_s": float(workload.get("timeline_bin_s", 1.0)),
        "slo_ttft_ms": float(workload["slo_ttft_ms"]),
        "slo_tpot_ms": float(workload["slo_tpot_ms"]),
        "engine_kwargs": engine_kwargs,
        # 长会话的观察与收尾：进度快照间隔与会话时长上限（probe 用）；缺省时行为不变。
        "progress_interval_s": float(workload.get("progress_interval_s", 60.0)),
        "session_time_limit_s": workload.get("session_time_limit_s"),
        "collect_diagnostics": bool(workload.get("collect_diagnostics", False)),
    }
    if "trace_path" in workload:
        # trace 回放：到达表由 trace 窗口 × 拉伸系数决定，warmup 段即 trace 开头的缓存预热。
        stretch = float(workload["trace_time_stretch"])
        window_s = float(workload["trace_window_s"])
        warmup_trace_s = float(workload["trace_warmup_s"])
        trace_path = _REPO_ROOT / workload["trace_path"]
        # trace 由 prepare_9b 下载：文件缺失或内容与冻结的 sha256 不符时中止。
        if not trace_path.is_file():
            raise OrchestratorError(f"缺少 trace 文件 {trace_path}；下载地址见当前配置的 trace_url")
        digest = hashlib.sha256(trace_path.read_bytes()).hexdigest()
        if digest != workload["trace_sha256"]:
            raise OrchestratorError(f"trace sha256 不符：期望 {workload['trace_sha256']}，实际 {digest}")
        config.update({
            "traffic_pattern": "mooncake",
            "trace_path": str(trace_path),
            "trace_window_s": window_s,
            "trace_window_offset_s": float(workload.get("trace_window_offset_s", 0.0)),
            "trace_input_cap": int(workload["trace_input_cap"]),
            "trace_time_stretch": stretch,
            "prompt_tokens": int(workload["trace_input_cap"]),
            "output_tokens": 0,
            "offered_rate_req_s": 0.0,
            "warmup_duration_s": warmup_trace_s * stretch,
            "measurement_duration_s": (window_s - warmup_trace_s) * stretch,
        })
    elif traffic_pattern == "rollout":
        config.update(_rollout_config(workload, seed=int(payload["seed"])))
    elif traffic_pattern == "servegen":
        config.update(_servegen_config(workload))
    elif traffic_pattern == "unique":
        # 自然压力：互不共享前缀的固定长度请求，泊松到达；压力只来自钉小的 KV 块数。
        config.update({
            "traffic_pattern": "unique",
            "offered_rate_req_s": float(workload["offered_rate_req_s"]),
            "prompt_tokens": int(workload["prompt_tokens"]),
            "output_tokens": int(workload["output_tokens"]),
            "warmup_duration_s": float(workload["warmup_duration_s"]),
            "measurement_duration_s": float(workload["measurement_duration_s"]),
        })
    elif traffic_pattern == "revisit":
        config.update({
            "traffic_pattern": "revisit",
            "offered_rate_req_s": float(workload["offered_rate_req_s"]),
            "prompt_tokens": int(workload["prompt_tokens"]),
            "output_tokens": int(workload["output_tokens"]),
            "revisit_pattern": str(workload.get("revisit_pattern", "round_robin")),
            "revisit_docs": int(workload["revisit_docs"]),
            "revisit_prefix_tokens": int(workload["revisit_prefix_tokens"]),
            "warmup_duration_s": float(workload["warmup_duration_s"]),
            "measurement_duration_s": float(workload["measurement_duration_s"]),
        })
    return WorkerRequest(
        operation="serving_cell", model_path=payload["model_path"],
        quantization=quantization, kvcache_dtype=kvcache_dtype, config=config,
    )


def _table2_observation(cell: dict, workload: dict) -> dict:
    measurement = [row for row in cell.get("timeline", ()) if row.get("phase") == "measurement"]
    queue = [row["waiting_requests_mean"] for row in measurement]
    return {
        "prefill_tokens_executed": cell["prefill_tokens_per_request"],
        "hybrid_state_allocation": cell.get("hybrid_state_allocation", {}),
        "queue_start": queue[0] if queue else None,
        "queue_end": queue[-1] if queue else None,
        "queue_max": max(queue) if queue else None,
        "kv_utilization_peak": max(
            (row["kv_utilization_max"] for row in measurement
             if row.get("kv_utilization_max") is not None), default=None),
        "max_step_s": max((row["max_step_s"] for row in measurement
                           if row.get("max_step_s") is not None), default=None),
        "preemptions": _span(measurement, "preemptions_cumulative"),
        "swap_preemptions": _span(measurement, "swap_preemptions_cumulative"),
        "recomputed_prefill_tokens": _span(
            measurement, "recomputed_prefill_tokens_cumulative"),
        # 目录计数器严格区分 seed、三段 traffic 窗口与整段 delta；后者不能作为
        # measurement 命中率的分子。窗口内 published 包含 miss 补种，不可单独表述为
        # decode 收尾的“污染发布”。
        "gpu_checkpoint_seed_delta": cell.get("revisit_seed_gpu"),
        "host_checkpoint_seed_delta": cell.get("revisit_seed"),
        "gpu_checkpoint_windows": cell.get("revisit_window_gpu_delta"),
        "host_checkpoint_windows": cell.get("revisit_window_host_delta"),
        "gpu_checkpoint_traffic_total": cell.get("revisit_traffic_gpu_delta"),
        "host_checkpoint_traffic_total": cell.get("revisit_traffic_host_delta"),
        "cohort_requests": cell["cohort_requests"],
        "executed_prefill_tokens_total": cell["executed_prefill_tokens"],
        "ttft_p50_s": cell["ttft_p50_s"], "ttft_p95_s": cell["ttft_p95_s"],
        "ttft_p99_s": cell["ttft_p99_s"],
        "request_tpot_p50_s": cell["request_tpot_p50_s"],
        "request_tpot_p99_s": cell["request_tpot_p99_s"],
        "slo_attainment": cell["slo_attainment"],
        "slo_ok": cell["slo_ok"], "slo_total": cell["slo_total"],
        "prefill_accounting_mismatches": len(cell["prefill_accounting_mismatches"]),
        "cohort": _table2_request_observations(cell, workload),
        # trace 回放的测量时长由窗口 × 拉伸推出，不在冻结 workload 里；以 worker 实报为准。
        "measurement_duration_s": cell.get("measurement_duration_s"),
        "trace_stats": cell.get("trace_stats"),
    }


def _window_delta(rows: list[dict], key: str) -> int | None:
    """measurement 段内累计量的增量：以 warmup 最后一行为起点，不漏掉跨段第一个 bin 的事件。"""
    warmup = [row[key] for row in rows if row.get("phase") == "warmup" and row.get(key) is not None]
    measurement = [row[key] for row in rows
                   if row.get("phase") == "measurement" and row.get(key) is not None]
    if not measurement:
        return None
    return measurement[-1] - (warmup[-1] if warmup else 0)


_PRESSURE_DELTAS = (
    "preemptions", "swap_preemptions", "swap_overflow_recompute", "recomputed_prefill_tokens",
    "repeat_preemptions", "repeat_preemptions_no_progress", "proactive_swap_preemptions",
    "headroom_deferrals", "swap_out_bytes", "swap_in_bytes",
)


def _percentile(values: list[float], q: float) -> float | None:
    """线性插值分位数（与 numpy 默认一致）；空列表返回 None。"""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _cohort_request_stats(cohort: list[dict]) -> list[dict]:
    """逐请求明细：跨臂比较受影响请求时按同一 request_id 对齐，不各自挑被抢占的请求。

    `max_itl_s` 是相邻两次 token 交付的最大间隔，包含调度与批内干扰，不等于纯抢占损失。
    抢占次数覆盖请求整个生命周期（含 drain 段），不是 measurement 窗口增量。
    """
    stats = []
    for record in cohort:
        offsets = record.get("token_delivery_offsets_s") or []
        completed, arrival = record.get("completed_at_s"), record.get("planned_arrival_s")
        stats.append({
            "request_id": record.get("request_id"),
            "num_preemptions": record.get("num_preemptions"),
            "e2e_s": None if completed is None or arrival is None else completed - arrival,
            "max_itl_s": max((b - a for a, b in zip(offsets, offsets[1:])), default=None),
            "num_output_tokens": record.get("num_output_tokens"),
            "finish_reason": record.get("finish_reason"),
        })
    return stats


def _surge_metrics(rows: list[dict], cohort: list[dict], per_request: list[dict],
                   workload: dict) -> dict:
    """分段速率负载的洪峰口径：整段窗口的 p95 / p99 把平稳、洪峰、回落混在一起，会稀释洪峰损失。

    洪峰取 rate_scale 最大的一段（并列取最早）；洪峰请求按计划到达时刻落在该段内划分，
    只含 measurement 段到达的请求。队列清空时间从洪峰段结束起算，到首个等待队列为 0 的采样 bin；
    直到运行结束都没清空时为 None，不能当 0 读。未完成请求不进分位数，但单独计数。
    """
    segments = workload.get("servegen_rate_segments")
    if not segments or len(segments) < 2:
        return {}
    lo = 0.0
    surge_lo = surge_hi = None
    peak = -math.inf
    for duration, scale in segments:
        if scale > peak:
            peak, surge_lo, surge_hi = scale, lo, lo + float(duration)
        lo += float(duration)
    surge = [(record, row) for record, row in zip(cohort, per_request)
             if record.get("planned_arrival_s") is not None
             and surge_lo <= record["planned_arrival_s"] < surge_hi]
    clear = None
    if surge_hi < lo:
        clear = next((row["bin_start_s"] - surge_hi for row in rows
                      if row["bin_start_s"] >= surge_hi and row.get("waiting_requests_max") == 0), None)
    return {
        "surge_rate_scale": float(peak),
        "surge_window_s": [surge_lo, surge_hi],
        "surge_requests": len(surge),
        "surge_incomplete": sum(record.get("completed_at_s") is None for record, _ in surge),
        "surge_e2e_p95_s": _percentile([r["e2e_s"] for _, r in surge if r["e2e_s"] is not None], 0.95),
        "surge_stall_p95_s": _percentile(
            [r["max_itl_s"] for _, r in surge if r["max_itl_s"] is not None], 0.95),
        "recovery_clear_s": clear,
    }


def _whole_run_metrics(rows: list[dict], cohort: list[dict]) -> dict:
    """整段运行（含 drain）的累计量：批处理负载的测量窗接近 0，窗口增量没有意义。"""
    last = rows[-1] if rows else {}
    completed = [r["completed_at_s"] for r in cohort if r.get("completed_at_s") is not None]
    makespan = max(completed) if completed else None
    output_tokens = sum(int(r.get("num_output_tokens") or 0) for r in cohort)
    return {
        "run_makespan_s": makespan,
        "run_output_tokens": output_tokens,
        "run_output_throughput_tok_s": (output_tokens / makespan) if makespan else None,
        "run_kv_utilization_peak": max((row["kv_utilization_max"] for row in rows
                                        if row.get("kv_utilization_max") is not None), default=None),
        "run_running_requests_peak": max((row["running_requests_max"] for row in rows
                                          if row.get("running_requests_max") is not None), default=None),
        **{f"run_{name}": last.get(f"{name}_cumulative") for name in _PRESSURE_DELTAS},
    }


def _pressure_observation(cell: dict, workload: dict) -> dict:
    """Table 3 主表一格：服务指标 + measurement 段的抢占诊断增量。

    未完成 / 超时请求不从统计里消失：它们仍在 cohort 分母里，并单独计数。
    """
    rows = list(cell.get("timeline", ()))
    cohort = [record for record in cell.get("records", ()) if record.get("phase") == "measurement"]
    per_request = _cohort_request_stats(cohort)
    counted = [row["num_preemptions"] for row in per_request if row["num_preemptions"] is not None]
    # 选工作点用：测量段首末四分之一的平均等待数与系统内请求数（等待 + 运行）。只看等待队列
    # 不够：请求可能大量积在 running 里而等待队列不涨。
    measurement = [row for row in rows if row.get("phase") == "measurement"
                   and row.get("waiting_requests_mean") is not None
                   and row.get("running_requests_mean") is not None]
    waiting = [row["waiting_requests_mean"] for row in measurement]
    in_system = [row["waiting_requests_mean"] + row["running_requests_mean"] for row in measurement]
    quarter = max(1, len(measurement) // 4)
    duration = cell.get("measurement_duration_s")
    rollout = {}
    if workload.get("traffic_pattern") == "rollout":
        from benchmark.rollout_metrics import observe

        rollout["rollout_metrics"] = observe(
            cohort, cell["trace_stats"]["rollouts_per_prompt"], expected=cell["trace_stats"]["sequences"])
    return {
        **rollout,
        **_whole_run_metrics(rows, cohort),
        **_surge_metrics(rows, cohort, per_request, workload),
        "waiting_first_quarter_mean": (sum(waiting[:quarter]) / quarter) if waiting else None,
        "waiting_last_quarter_mean": (sum(waiting[-quarter:]) / quarter) if waiting else None,
        "in_system_first_quarter_mean": (sum(in_system[:quarter]) / quarter) if in_system else None,
        "in_system_last_quarter_mean": (sum(in_system[-quarter:]) / quarter) if in_system else None,
        # 实际到达率：ServeGen 负载没有预设速率，与完成率对比判断服务是否跟得上。
        "arrival_rate_req_s": (len(cohort) / duration) if duration else None,
        "running_requests_peak": max(
            (row["running_requests_max"] for row in rows
             if row.get("phase") == "measurement" and row.get("running_requests_max") is not None),
            default=None),
        "e2e_p99_s": _percentile([row["e2e_s"] for row in per_request if row["e2e_s"] is not None], 0.99),
        "max_itl_p99_s": _percentile(
            [row["max_itl_s"] for row in per_request if row["max_itl_s"] is not None], 0.99),
        # 旧 worker 没有逐请求抢占计数时为 None，不能当 0 读。
        "cohort_preempted_requests": (sum(n > 0 for n in counted)
                                      if len(counted) == len(per_request) else None),
        "cohort_request_stats": per_request,
        "output_throughput_tok_s": cell["output_throughput_tok_s"],
        "completed_rate_req_s": cell["completed_rate_req_s"],
        "e2e_p50_s": cell["e2e_p50_s"], "e2e_p95_s": cell["e2e_p95_s"],
        "ttft_p50_s": cell["ttft_p50_s"], "ttft_p95_s": cell["ttft_p95_s"],
        "itl_p50_s": cell["itl_p50_s"], "itl_p99_s": cell["itl_p99_s"],
        "request_tpot_p50_s": cell["request_tpot_p50_s"],
        "cohort_requests": len(cohort),
        "num_timed_out": cell["num_timed_out"], "num_failed": cell["num_failed"],
        "incomplete": sum(record.get("completed_at_s") is None for record in cohort),
        "kv_utilization_peak": max(
            (row["kv_utilization_max"] for row in rows
             if row.get("phase") == "measurement" and row.get("kv_utilization_max") is not None),
            default=None),
        "swapped_requests_peak": max(
            (row.get("swapped_requests_max", 0) for row in rows if row.get("phase") == "measurement"),
            default=0),
        **{name: _window_delta(rows, f"{name}_cumulative") for name in _PRESSURE_DELTAS},
        "hybrid_state_allocation": cell.get("hybrid_state_allocation", {}),
        "measurement_duration_s": cell.get("measurement_duration_s"),
        # ServeGen 负载没有固定到达率，负载强度由 servegen_rate_scale 表达。
        "offered_rate_req_s": (float(workload["offered_rate_req_s"])
                               if "offered_rate_req_s" in workload else None),
        "servegen_rate_scale": workload.get("servegen_rate_scale"),
        "trace_stats": cell.get("trace_stats"),
    }


def _serving_worker(payload: dict, workdir: Path | str) -> dict:
    """Table 2 的一格：一次连续 warmup→measurement→drain 的 open-loop 会话。

    prefill 主列来自 `serving_runner.PrefillAccountant` 的逐请求实测（含抢占重算），
    不是引擎生命周期的命中计数除以 measurement 请求数——后者分子分母口径不一致。
    """
    from benchmark.subprocess_quant import run_worker

    workload = payload["workload"]
    request = _table2_worker_request(payload)
    worker_result = run_worker(request, str(workdir))
    cell = worker_result["cell"]
    if cell.get("status") != "ok":
        return {"status": "error", "observation": {}, "resolved_config": {},
                "stdout": worker_result.get("stdout", ""),
                "stderr": worker_result.get("stderr", ""), "error": str(cell.get("status"))}

    resolved = _table2_resolved_config(payload, cell)
    # 队列、抢占和 SLO 都从 raw timeline/records 派生，并与 compact observation 一起落盘。
    observation = (_pressure_observation(cell, workload) if payload.get("table") == "table3_pressure"
                   else _table2_observation(cell, workload))
    return {"status": "ok", "observation": observation, "resolved_config": resolved,
            "compile_mode": cell.get("compile_mode", {}),
            "dataset_fingerprint": cell.get("dataset_fingerprint", ""),
            "raw_cell": cell, "stdout": worker_result.get("stdout", ""),
            "stderr": worker_result.get("stderr", ""), "error": ""}


_TABLE_WORKERS["table2"] = _serving_worker
_TABLE_WORKERS["table3_pressure"] = _serving_worker
