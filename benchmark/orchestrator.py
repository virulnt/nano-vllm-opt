"""编排层：把臂定义翻译成显式 engine kwargs，跑一格，按协议落盘。

两条纪律写死在这里：

1. 执行配置只来自臂定义与冻结配置，绝不从模型目录名推断。本仓库出现过按路径名
   决定 producer fusion 的写法，换一次产物路径就会静默改变被测配置。
2. 落盘记录的是 worker 回填的**真实** Config，且与请求值不一致时直接报错——
   把请求值当结果记下来，等于让一张表声称自己测了从未执行过的配置。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from benchmark.config import (
    ARM_TABLES,
    PATHS,
    RESOLVED_CONFIG_FIELDS,
    SYNTHETIC_PROMPT_TABLES,
    TABLES,
    synthetic_prompt_tokens,
)
from benchmark.summary import CELL_SCHEMA, record_in_index


class OrchestratorError(RuntimeError):
    """臂定义、配置传递或真实回填不自洽。一律中止，不降级继续跑。"""


Worker = Callable[[dict], dict]


def arm_engine_kwargs(table: str, arm: str, *, models: dict[str, str],
                      overrides: dict[str, Any] | None = None) -> tuple[str, dict[str, Any]]:
    """返回该臂的 (模型路径, engine kwargs)。

    合并顺序是「路径 → 表级 overrides → 臂字段」：表级 overrides 给的是本轮冻结的
    预算类参数（例如 host 层字节数），臂字段是消融轴本身，必须能压过表级默认，
    否则 `gpu_only` 这种「显式取 0」的档会被表级预算悄悄打开。
    """
    arms = ARM_TABLES.get(table)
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
    tables = tables or tuple(frozen.matrix)
    requests: list[CellRequest] = []
    for table in tables:
        spec = TABLES[table]
        matrix = frozen.table_matrix(table)
        overrides = matrix.get("engine_overrides", {})
        by_arm = matrix.get("engine_overrides_by_arm", {})
        # 每张表可以覆盖 workload：容量与 PPL 的预算本来就与 TPOT 不同，
        # 强行共用一份 workload 会让某个子协议悄悄跑在别人的预算上。
        workload = {**frozen.workload, **matrix.get("workload", {})}
        scenarios = matrix.get("scenarios")
        if scenarios is None:
            scenario_workloads: list[tuple[str, dict[str, Any]]] = [("", {})]
        elif isinstance(scenarios, dict) and scenarios:
            scenario_workloads = []
            for scenario, overrides_for_scenario in scenarios.items():
                if not isinstance(scenario, str) or not scenario:
                    raise OrchestratorError(f"{table}.scenarios 含非法场景名 {scenario!r}")
                if not isinstance(overrides_for_scenario, dict):
                    raise OrchestratorError(f"{table}.scenarios[{scenario!r}] 必须是 workload 对象")
                scenario_workloads.append((scenario, overrides_for_scenario))
        else:
            raise OrchestratorError(f"{table}.scenarios 必须是非空对象")
        concurrencies = [int(c) for c in matrix.get("concurrency", [1])]
        seeds = [int(s) for s in matrix.get("seeds", [0])]
        groups = int(matrix.get("groups", len(seeds)))
        for group in range(groups):
            arms = _arm_order_for_group(matrix, spec.arms, group)
            seed = seeds[group % len(seeds)]
            for scenario, scenario_overrides in scenario_workloads:
                scenario_workload = {**workload, **scenario_overrides}
                for arm in arms:
                    model_path, kwargs = arm_engine_kwargs(
                        table, arm, models=frozen.models,
                        overrides={**overrides, **by_arm.get(arm, {})},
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

    `label` 只进错误信息。correctness 门禁与性能格共用这一份检查：两边都必须以真实
    Config 为准，否则「门禁过了」和「表里那格」可能根本不是同一条执行路径。
    """
    drift = {}
    for key, value in requested.items():
        if key not in resolved:
            continue
        actual = resolved[key]
        if actual != value:
            drift[key] = {"requested": value, "actual": actual}
    if drift:
        raise OrchestratorError(f"{label} 的请求配置与真实 Config 漂移：{drift}")
    missing = [f for f in RESOLVED_CONFIG_FIELDS if f not in resolved]
    if missing:
        raise OrchestratorError(
            f"{label} 的回填配置缺字段 {missing}；无法回答这次运行跑的是什么"
        )


def _check_resolved(request: CellRequest, resolved: dict) -> None:
    scenario = f" scenario={request.scenario}" if request.scenario else ""
    check_resolved(f"{request.table}/{request.arm} g{request.group}{scenario}",
                   request.engine_kwargs, resolved)


def run_cell(request: CellRequest, *, batch_dir: Path | str, phase: str,
             frozen_fingerprint: str, worker: Worker,
             artifact_path: Path | str | None = None,
             dataset_fingerprint: str = "") -> dict:
    """跑一格并原子落盘（结果 + protocol manifest + 批次索引）。

    失败格照样落盘且**不截断** stdout/stderr：只留成功臂的结果表答不出「哪些配置
    根本跑不起来」，而那恰恰是最该出现在报告里的信息。
    """
    from tests.benchmarks.protocol import fingerprint_dataset, write_result_document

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
        # compile 模式由 worker 进程回报：入口不经 pytest 运行，进程环境与
        # `tests/conftest.py` 的 setdefault 取值并不相同，落盘的必须是实际生效的那个。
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
    if request.table == "table3":
        from tests.benchmarks.hybrid_swap_bench import PROMPT_SEED

        return PROMPT_SEED
    if request.table in SYNTHETIC_PROMPT_TABLES or request.table == "tableA_capacity":
        return 0
    return request.seed


def _manifest_warmup(request: CellRequest) -> int:
    if request.table == "table3":
        return int(request.workload.get("warmup_passes", 0))
    if request.table in ("table1", "tableA_tpot", "table2"):
        return 1
    return 0


def write_cell_document(cell: dict, request: CellRequest, *, batch_dir: Path | str, phase: str,
                        frozen_fingerprint: str, artifact_path: Path | str | None = None,
                        dataset_fingerprint: str = "", subdir: str | None = None) -> Path:
    """原子写一格：结果 + protocol manifest + 批次索引条目。

    `subdir` 用于把非主表观测（例如 Table 3 的 blocking 档）写进 diagnostics，
    它们同样要有 manifest 与索引，只是不参与主表统计。
    """
    from tests.benchmarks.protocol import write_result_document

    root = Path(batch_dir) / (subdir or phase)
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
    record_in_index(batch_dir, result_path, phase=(subdir or phase),
                    frozen_fingerprint=frozen_fingerprint)
    return result_path


def _decode_worker(payload: dict, workdir: Path | str) -> dict:
    from tests.benchmarks.subprocess_quant import WorkerRequest, run_worker

    engine_kwargs = payload["engine_kwargs"]
    request = WorkerRequest(
        operation="readme_fp8_cell",
        model_path=payload["model_path"],
        quantization=engine_kwargs.get("quantization"),
        kvcache_dtype=engine_kwargs.get("kvcache_dtype", "fp16"),
        config=payload,
    )
    return run_worker(request, str(workdir))


def _ppl_worker(payload: dict, workdir: Path | str) -> dict:
    """Table A 的 PPL 子协议：复用既有 `ppl_eval`，但把 fusion/backend 显式钉死。

    PPL 与 TPOT、容量各有自己的显存预算（2048 上下文的输出 logits 在 Qwen3.5 的
    248,320 词表上就要约 970 MiB），因此它是独立子协议，不共用 TPOT 的 workload。
    """
    from tests.benchmarks.subprocess_quant import WorkerRequest, run_worker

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
        "attention_backend": engine_kwargs["attention_backend"],
        "kvcache_block_size": engine_kwargs["kvcache_block_size"],
        "engine_kwargs": engine_kwargs,
    }
    request = WorkerRequest(
        operation="ppl_eval",
        model_path=payload["model_path"],
        quantization=engine_kwargs.get("quantization"),
        kvcache_dtype=engine_kwargs.get("kvcache_dtype", "fp16"),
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


def subprocess_worker(payload: dict, *, workdir: Path | str, timeout_s: float = 3600.0) -> dict:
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


def table2_arrival_identity(*, rate: float, warmup_s: float, measurement_s: float,
                            seed: int) -> dict[str, Any]:
    """冻结 Table 2 的确定性泊松请求表身份，不启动引擎。"""
    import json
    from hashlib import sha256

    from tests.benchmarks.serving_runner import plan_open_loop_arrivals

    arrivals = plan_open_loop_arrivals(rate, warmup_s + measurement_s, seed)
    measurement = [offset for offset in arrivals if offset >= warmup_s]
    encoded = json.dumps(arrivals, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return {
        "seed": seed,
        "planned_requests": len(arrivals),
        "measurement_requests": len(measurement),
        "arrival_sha256": sha256(encoded).hexdigest(),
    }


def verify_source_snapshot(relative: str, expected_manifest_sha: str, *,
                           repo_root: Path | str) -> None:
    """逐文件核对一份 source snapshot；用于 freeze 与 correctness 执行时绑定。"""
    import json
    from hashlib import sha256

    root = Path(repo_root)
    if not isinstance(relative, str) or not relative or not isinstance(expected_manifest_sha, str):
        raise OrchestratorError("配置缺 source_manifest / source_manifest_sha256")
    path = root / relative
    if not path.is_file():
        raise OrchestratorError(f"源码快照清单不存在：{path}")
    actual_manifest_sha = sha256(path.read_bytes()).hexdigest()
    if actual_manifest_sha != expected_manifest_sha:
        raise OrchestratorError(
            f"源码快照清单本身被修改：期望 {expected_manifest_sha}，实际 {actual_manifest_sha}"
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != "readme-fp8-source-snapshot/1":
        raise OrchestratorError(f"未知源码快照 schema：{payload.get('schema')!r}")
    drift = []
    for name, expected in payload.get("files", {}).items():
        source = root / name
        actual = sha256(source.read_bytes()).hexdigest() if source.is_file() else None
        if actual != expected:
            drift.append({"path": name, "expected": expected, "actual": actual})
    if drift:
        raise OrchestratorError(f"冻结后源码发生变化，必须新建 batch：{drift[:20]}")


def verify_frozen_sources(frozen: FrozenBatch, *, repo_root: Path | str) -> None:
    """逐文件核对 T4 源码快照；冻结后改过任一执行依赖就必须新建批次。"""
    verify_source_snapshot(
        frozen.metadata.get("source_manifest"),
        frozen.metadata.get("source_manifest_sha256"), repo_root=repo_root,
    )


def verify_frozen_assets(frozen: FrozenBatch, *, repo_root: Path | str) -> None:
    """核对 frozen 引用的模型、artifact、corpus、pilot 与 correctness bytes。"""
    from hashlib import sha256

    root = Path(repo_root)
    metadata = frozen.metadata
    identities = metadata.get("model_identity", {})
    role_to_model = {"fp8": "fp8_model", "bf16": "bf16_model"}
    drift = []
    for role, model_key in role_to_model.items():
        model_root = Path(frozen.models[model_key])
        for name, expected in identities.get(role, {}).items():
            path = model_root / name
            actual = sha256(path.read_bytes()).hexdigest() if path.is_file() else None
            if actual != expected:
                drift.append({"path": str(path), "expected": expected, "actual": actual})
    artifact_path = Path(frozen.models["fp8_model"]) / "artifact_manifest.json"
    expected_artifact = identities.get("artifact_manifest_sha256")
    actual_artifact = sha256(artifact_path.read_bytes()).hexdigest() \
        if artifact_path.is_file() else None
    if actual_artifact != expected_artifact:
        drift.append({"path": str(artifact_path), "expected": expected_artifact,
                      "actual": actual_artifact})
    for path_key, sha_key in (("pilot_index", "pilot_index_sha256"),
                              ("correctness_verdict", "correctness_verdict_sha256")):
        path = root / str(metadata.get(path_key, ""))
        actual = sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        if actual != metadata.get(sha_key):
            drift.append({"path": str(path), "expected": metadata.get(sha_key),
                          "actual": actual})
    corpus = metadata.get("corpus", {})
    corpus_path = root / str(corpus.get("path", ""))
    actual_corpus = sha256(corpus_path.read_bytes()).hexdigest() if corpus_path.is_file() else None
    actual_size = corpus_path.stat().st_size if corpus_path.is_file() else None
    if actual_corpus != corpus.get("sha256") or actual_size != corpus.get("bytes"):
        drift.append({"path": str(corpus_path), "expected": corpus,
                      "actual": {"sha256": actual_corpus, "bytes": actual_size}})
    if drift:
        raise OrchestratorError(f"冻结 asset 发生漂移：{drift[:20]}")


def verify_frozen_correctness(frozen: FrozenBatch, *, repo_root: Path | str,
                              verify_sources: bool = True) -> None:
    """从 correctness 原始 cells 重算门禁，并可选核对它执行时的源码身份。"""
    import json
    from hashlib import sha256

    from benchmark import correctness as rfcorrect
    from benchmark.summary import load_cells

    root = Path(repo_root)
    metadata = frozen.metadata
    verdict_path = root / metadata["correctness_verdict"]
    config_path = verdict_path.parent / "correctness-config.json"
    config_raw = config_path.read_bytes()
    if sha256(config_raw).hexdigest() != metadata.get("correctness_config_sha256"):
        raise OrchestratorError("correctness config hash 与 frozen 不一致")
    config_payload = json.loads(config_raw)
    source_identity = config_payload.get("source_identity", {})
    if source_identity != {
        "manifest": metadata.get("source_manifest"),
        "manifest_sha256": metadata.get("source_manifest_sha256"),
    }:
        raise OrchestratorError("correctness 执行时 source identity 与 frozen 不一致")
    if verify_sources:
        verify_source_snapshot(
            source_identity.get("manifest"), source_identity.get("manifest_sha256"), repo_root=root,
        )
    spec, config_fingerprint = rfcorrect.load_config(config_path)
    if spec.models != frozen.models:
        raise OrchestratorError("correctness 模型路径与 frozen 不一致")
    if set(spec.cases) != set(rfcorrect.CASES) or len(spec.cases) != len(rfcorrect.CASES):
        raise OrchestratorError(f"correctness cases 不完整：{spec.cases}")
    persisted = json.loads(verdict_path.read_text(encoding="utf-8"))
    recomputed = rfcorrect.evaluate_gate_directory(
        spec, out_dir=verdict_path.parent, fingerprint=config_fingerprint,
    )
    if persisted != recomputed or recomputed.get("passed") is not True:
        raise OrchestratorError("correctness verdict 无法从完整原始 cells 重算")
    for cell in load_cells(verdict_path.parent, phase=rfcorrect.CORRECTNESS_PHASE):
        if cell.get("compile_mode", {}).get("torch_compile_disable") != metadata.get(
                "torch_compile_disable"):
            raise OrchestratorError(
                f"correctness {cell.get('table')}/{cell.get('arm')} compile 模式漂移"
            )


def validate_confirmation_frozen(frozen: FrozenBatch) -> None:
    """校验 T4 冻结门槛；任一占位、缺格或样本不足都禁止启动 confirmation。"""
    expected_tables = set(TABLES)
    actual_tables = set(frozen.matrix)
    if actual_tables != expected_tables:
        raise OrchestratorError(
            f"confirmation 矩阵必须恰好覆盖 {sorted(expected_tables)}，实际 {sorted(actual_tables)}"
        )
    if frozen.metadata.get("status") != "ready_for_confirmation":
        raise OrchestratorError("冻结配置 metadata.status 必须是 'ready_for_confirmation'")
    if frozen.metadata.get("torch_compile_disable") != "0":
        raise OrchestratorError("正式批次必须显式冻结 TORCH_COMPILE_DISABLE=0")
    artifact_triple = frozen.metadata.get("artifact_triple")
    if not isinstance(artifact_triple, list) or len(artifact_triple) != 3 \
            or not all(isinstance(item, str) and item for item in artifact_triple):
        raise OrchestratorError("冻结配置必须记录三项 FP8 artifact_triple")

    # 并发档以 TableSpec 为唯一来源：Table 1 已改为 1/8/16，summary 也按同一份校验。
    group_contracts = {
        "table1": (5, list(TABLES["table1"].concurrencies)),
        "table3": (5, None),
        "tableA_tpot": (5, list(TABLES["tableA_tpot"].concurrencies)),
        "tableA_capacity": (3, [1]),
        "tableA_ppl": (1, [1]),
    }
    for table, (groups, concurrency) in group_contracts.items():
        matrix = frozen.matrix[table]
        if int(matrix.get("groups", 0)) != groups:
            raise OrchestratorError(f"{table} 必须冻结 {groups} 组")
        if concurrency is not None and list(matrix.get("concurrency", [])) != concurrency:
            raise OrchestratorError(f"{table} 的 concurrency 必须冻结为 {concurrency}")
        seeds = matrix.get("seeds")
        if not isinstance(seeds, list) or len(seeds) != groups or len(set(seeds)) != groups:
            raise OrchestratorError(f"{table} 必须预存 {groups} 个互异 seed")

    for table in ("table1", "tableA_tpot", "tableA_capacity", "tableA_ppl"):
        matrix = frozen.matrix[table]
        orders = matrix.get("arm_order_by_group")
        if not isinstance(orders, list) or len(orders) != int(matrix["groups"]):
            raise OrchestratorError(f"{table} 必须预存每组 arm_order_by_group")
        for group in range(int(matrix["groups"])):
            _arm_order_for_group(matrix, TABLES[table].arms, group)

    table3 = frozen.matrix["table3"]
    recovery_orders = table3.get("recovery_order_by_group")
    if not isinstance(recovery_orders, list) or len(recovery_orders) != 5:
        raise OrchestratorError("table3 必须预存 5 组 recovery_order_by_group")
    for order in recovery_orders:
        if len(order) != 2 or set(order) != {"recompute", "hybrid_swap"}:
            raise OrchestratorError(f"table3 recovery 顺序非法：{order}")

    table2 = frozen.matrix["table2"]
    seeds = table2.get("seeds")
    if not isinstance(seeds, list) or len(seeds) < 3 or len(set(seeds)) != len(seeds):
        raise OrchestratorError("table2 至少需要 3 个互异的非 pilot seed")
    if int(table2.get("groups", 0)) != len(seeds):
        raise OrchestratorError("table2 groups 必须与 seeds 一一对应")
    scenarios = table2.get("scenarios")
    if not isinstance(scenarios, dict) or not scenarios:
        raise OrchestratorError("table2 必须冻结至少一个 scenario workload")
    for name, scenario in scenarios.items():
        if not isinstance(name, str) or not name or not isinstance(scenario, dict) \
                or set(scenario) != {"revisit_docs"} \
                or not isinstance(scenario["revisit_docs"], int) \
                or scenario["revisit_docs"] < 1:
            raise OrchestratorError(
                "table2.scenarios 只允许以非空名称声明正整数 revisit_docs："
                f"{name!r}={scenario!r}"
            )
    pinned_blocks = table2.get("engine_overrides", {}).get("num_kvcache_blocks")
    if not isinstance(pinned_blocks, int) or isinstance(pinned_blocks, bool) or pinned_blocks <= 0:
        raise OrchestratorError(
            "table2 必须在 engine_overrides 显式钉正数 num_kvcache_blocks；"
            "confirmation 会再逐 cell 核验 resolved 实际值"
        )
    workload = {**frozen.workload, **table2.get("workload", {})}
    if workload.get("revisit_pattern") != "random":
        raise OrchestratorError("table2 confirmation 的主模式必须冻结为 revisit_pattern='random'")
    interval = table2.get("engine_overrides", {}).get("hybrid_state_cache_interval")
    if not isinstance(interval, int) or interval <= 0:
        raise OrchestratorError("table2 必须冻结正数 hybrid_state_cache_interval")
    prompt_tokens = int(workload.get("prompt_tokens", 0))
    output_tokens = int(workload.get("output_tokens", 0))
    if prompt_tokens <= 0 or output_tokens <= 0 \
            or (prompt_tokens + output_tokens) // interval != prompt_tokens // interval:
        raise OrchestratorError(
            "table2 的 prompt/output 不得在 decode 收尾跨 checkpoint interval 边界；"
            "否则 unique-tail 发布会污染 measurement"
        )
    measurement_s = float(workload.get("measurement_duration_s", 0))
    if measurement_s < 120:
        raise OrchestratorError("table2 每 seed 的 measurement_duration_s 必须至少 120")
    identities = [
        table2_arrival_identity(
            rate=float(workload["offered_rate_req_s"]),
            warmup_s=float(workload["warmup_duration_s"]),
            measurement_s=measurement_s,
            seed=int(seed),
        )
        for seed in seeds
    ]
    if any(item["measurement_requests"] < 100 for item in identities):
        raise OrchestratorError(f"table2 有 seed 的计划 measurement 请求不足 100：{identities}")
    if sum(item["measurement_requests"] for item in identities) < 1000:
        raise OrchestratorError(f"table2 每臂计划请求总数不足 1000：{identities}")
    if table2.get("arrival_plan") != identities:
        raise OrchestratorError("table2.arrival_plan 与 seed/rate/duration 重新生成的请求表不一致")

    ppl_workload = {**frozen.workload, **frozen.matrix["tableA_ppl"].get("workload", {})}
    if ppl_workload.get("max_corpus_tokens") is not None:
        raise OrchestratorError("Table A confirmation 必须计分完整语料，max_corpus_tokens 应为 null")


# --- Table 2：serving 前缀复用 -----------------------------------------------------


def _span(rows: list[dict], key: str) -> int | None:
    """measurement 段内某个累计量的净增量；缺列时返回 None 而不是 0。"""
    values = [row[key] for row in rows if row.get(key) is not None]
    return values[-1] - values[0] if values else None


def _table2_resolved_config(payload: dict, cell: dict) -> dict:
    engine_kwargs = payload["engine_kwargs"]
    workload = payload["workload"]
    return {
        "model": payload["model_path"],
        "quantization": cell.get("resolved_quantization"),
        "kvcache_dtype": engine_kwargs["kvcache_dtype"],
        "kvcache_block_size": cell.get("kvcache_block_size", engine_kwargs.get("kvcache_block_size")),
        "num_kvcache_blocks": cell["kv_blocks"],
        "max_model_len": cell["max_model_len"],
        "max_num_batched_tokens": cell["max_num_batched_tokens"],
        "max_num_seqs": cell["max_num_seqs"],
        "gpu_memory_utilization": float(workload.get(
            "gpu_memory_utilization", engine_kwargs.get("gpu_memory_utilization"))),
        "enforce_eager": bool(engine_kwargs.get("enforce_eager", True)),
        "attention_backend": cell["attention_backend"],
        "operator_backend": cell["operator_backend"],
        "gdn_decode_frontend_backend": cell["gdn_decode_frontend_backend"],
        "gdn_decode_core_backend": cell["gdn_decode_core_backend"],
        "w8a8_producer_fusion": cell["w8a8_producer_fusion"],
        "w8a8_fp8_producer_backend": cell.get("w8a8_fp8_producer_backend"),
        "w8a8_fp8_gemm_backend": cell.get("w8a8_fp8_gemm_backend"),
        "preemption_recovery": cell["preemption_recovery"],
        "enable_prefix_cache": cell["enable_prefix_cache"],
        **{key: cell[key] for key in cell
           if key.startswith("hybrid_state_") and key != "hybrid_state_allocation"},
    }


def _table2_request_observations(cell: dict, workload: dict) -> list[dict]:
    from tests.benchmarks.serving_metrics import meets_joint_slo, request_tpot_s, ttft_s

    cohort = [record for record in cell.get("records", ()) if record.get("phase") == "measurement"]
    return [{
        "request_id": record["request_id"],
        "executed_prefill_tokens": record.get("executed_prefill_tokens"),
        "ttft_s": ttft_s(record),
        "request_tpot_s": request_tpot_s(record),
        "slo_ok": meets_joint_slo(
            record, ttft_ms=float(workload["slo_ttft_ms"]),
            tpot_ms=float(workload["slo_tpot_ms"]),
        ),
        "timed_out": bool(record.get("timed_out")),
        "completed": record.get("completed_at_s") is not None,
    } for record in cohort]


def _table2_worker_request(payload: dict):
    from tests.benchmarks.subprocess_quant import WorkerRequest

    engine_kwargs = dict(payload["engine_kwargs"])
    workload = payload["workload"]
    # kvcache_block_size 与 quantization/kvcache_dtype 由 op_serving_cell 单独取，
    # 不能同时留在 engine_kwargs 里，否则 LLM(...) 会收到重复关键字。
    block_size = engine_kwargs.pop("kvcache_block_size")
    quantization = engine_kwargs.pop("quantization", None)
    kvcache_dtype = engine_kwargs.pop("kvcache_dtype", "fp16")
    gpu_utilization = engine_kwargs.pop("gpu_memory_utilization")
    enforce_eager = engine_kwargs.pop("enforce_eager")
    # op_serving_cell 用 attention/operator backend 做请求-实际漂移检查，两者都必须在。
    if "operator_backend" not in engine_kwargs:
        raise OrchestratorError("Table 2 的 engine kwargs 必须显式给出 operator_backend")

    config = {
        "offered_rate_req_s": float(workload["offered_rate_req_s"]),
        "seed": int(payload["seed"]),
        "prompt_tokens": int(workload["prompt_tokens"]),
        "output_tokens": int(workload["output_tokens"]),
        "max_model_len": int(workload["max_model_len"]),
        "max_num_batched_tokens": int(workload["max_num_batched_tokens"]),
        "max_num_seqs": int(workload["max_num_seqs"]),
        "kvcache_block_size": block_size,
        "gpu_memory_utilization": gpu_utilization,
        "enforce_eager": enforce_eager,
        "traffic_pattern": "revisit",
        "revisit_pattern": str(workload.get("revisit_pattern", "round_robin")),
        "revisit_docs": int(workload["revisit_docs"]),
        "revisit_prefix_tokens": int(workload["revisit_prefix_tokens"]),
        "warmup_duration_s": float(workload["warmup_duration_s"]),
        "measurement_duration_s": float(workload["measurement_duration_s"]),
        "drain_timeout_s": float(workload["drain_timeout_s"]),
        "timeline_bin_s": float(workload.get("timeline_bin_s", 1.0)),
        "slo_ttft_ms": float(workload["slo_ttft_ms"]),
        "slo_tpot_ms": float(workload["slo_tpot_ms"]),
        "engine_kwargs": engine_kwargs,
    }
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
    }


def _serving_worker(payload: dict, workdir: Path | str) -> dict:
    """Table 2 的一格：一次连续 warmup→measurement→drain 的 open-loop 会话。

    prefill 主列来自 `serving_runner.PrefillAccountant` 的逐请求实测（含抢占重算），
    不是引擎生命周期的命中计数除以 measurement 请求数——后者分子分母口径不一致。
    """
    from tests.benchmarks.subprocess_quant import run_worker

    workload = payload["workload"]
    request = _table2_worker_request(payload)
    worker_result = run_worker(request, str(workdir))
    cell = worker_result["cell"]
    if cell.get("status") != "ok":
        return {"status": "error", "observation": {}, "resolved_config": {},
                "stdout": worker_result.get("stdout", ""),
                "stderr": worker_result.get("stderr", ""), "error": str(cell.get("status"))}

    resolved = _table2_resolved_config(payload, cell)
    # 队列、抢占和 SLO 都从 raw timeline/records 派生；最终 strict render 会再次调用
    # 同一纯函数并与 compact observation 逐字段对账。
    observation = _table2_observation(cell, workload)
    from benchmark.evidence import split_worker_result

    raw_result = Path(workdir) / "result.json"
    if raw_result.is_file():
        split_worker_result(raw_result)
    return {"status": "ok", "observation": observation, "resolved_config": resolved,
            "compile_mode": cell.get("compile_mode", {}),
            "dataset_fingerprint": cell.get("dataset_fingerprint", ""),
            "raw_cell": cell, "stdout": worker_result.get("stdout", ""),
            "stderr": worker_result.get("stderr", ""), "error": ""}


_TABLE_WORKERS["table2"] = _serving_worker


# --- Table 3：抢占恢复（一次引擎跑同一 recovery 下的多档） ---------------------------

# 主表三行 → 既有 harness 的档位。C 档是同步（blocking）swap：它继续采集，但只进
# diagnostics，不作主表行——主表要回答的是"生产异步 swap 比 recompute 少等多久"，
# 多一行 blocking 会把这个问题变成两个。
TABLE3_ARM_TO_HARNESS = {"no_preempt": "A", "recompute": "B", "hybrid_swap": "D"}
TABLE3_DIAGNOSTIC_ARMS = {"C": "sync_swap"}
# 同一个 recovery 配置下的档共用一次引擎构建，这是既有 harness 的结构，也是同组
# 容量与 trace 指纹能严格相同的前提。
TABLE3_RECOVERY_ARMS = {"recompute": ("A", "B"), "hybrid_swap": ("C", "D")}

# 按组编排（一次引擎多档）的表；其余表按格编排。
GROUP_TABLES = ("table3",)


@dataclass(frozen=True, slots=True)
class GroupRequest:
    """Table 3 的一组：同一 group 下按 recovery 分两次 worker 调用。"""

    batch_id: str
    table: str
    group: int
    seed: int
    model_path: str
    workload: dict[str, Any]
    engine_kwargs_by_recovery: dict[str, dict[str, Any]]
    recovery_order: tuple[str, ...]

    def payload_for(self, recovery: str) -> dict:
        return {
            "batch_id": self.batch_id, "table": self.table, "group": self.group,
            "seed": self.seed, "model_path": self.model_path,
            "recovery": recovery,
            "harness_arms": list(TABLE3_RECOVERY_ARMS[recovery]),
            "engine_kwargs": dict(self.engine_kwargs_by_recovery[recovery]),
            "workload": dict(self.workload),
        }


def build_table3_groups(frozen: FrozenBatch) -> list[GroupRequest]:
    matrix = frozen.table_matrix("table3")
    overrides = matrix.get("engine_overrides", {})
    workload = {**frozen.workload, **matrix.get("workload", {})}
    seeds = [int(s) for s in matrix.get("seeds", [0])]
    groups = int(matrix.get("groups", len(seeds)))

    by_arm = matrix.get("engine_overrides_by_arm", {})
    kwargs_by_recovery: dict[str, dict[str, Any]] = {}
    for arm, recovery in (("recompute", "recompute"), ("hybrid_swap", "hybrid_swap")):
        # 只有 swap 档拿 host 预算：把它挂在表级 overrides 上会让 recompute 档也带着
        # 一个它用不到的字段，两档之间就多出一个未声明的非目标差异。
        model_path, kwargs = arm_engine_kwargs(
            "table3", arm, models=frozen.models,
            overrides={**overrides, **by_arm.get(arm, {})},
        )
        kwargs_by_recovery[recovery] = kwargs
    saved_orders = matrix.get("recovery_order_by_group")
    requests = []
    for group in range(groups):
        order = (("recompute", "hybrid_swap") if group % 2 == 0
                 else ("hybrid_swap", "recompute"))
        if saved_orders is not None:
            if len(saved_orders) <= group:
                raise OrchestratorError(f"recovery_order_by_group 缺少 group={group} 的顺序")
            order = tuple(saved_orders[group])
            if len(order) != 2 or set(order) != {"recompute", "hybrid_swap"}:
                raise OrchestratorError(
                    f"Table 3 group={group} 的 recovery 顺序非法：{list(order)}"
                )
        requests.append(GroupRequest(
            batch_id=frozen.batch_id, table="table3", group=group,
            seed=seeds[group % len(seeds)], model_path=model_path,
            workload=workload, engine_kwargs_by_recovery=kwargs_by_recovery,
            recovery_order=order,
        ))
    return requests


def _stall_from_events(harness_cell: dict, kind: str) -> float | None:
    """取指定语义事件的「抢占→下一 token」。

    起点是注入抢占的 host 时刻，终点是目标请求下一 token 可见的时刻，中间包含提交、
    恢复与恢复后的调度/forward。不用 `resume_observed_s`：状态发布不等于 token 恢复。
    """
    for event in harness_cell.get("events", ()):
        if event.get("kind") == kind:
            return event.get("next_token_s")
    return None


def _output_fingerprints(harness_cell: dict) -> list[str]:
    return [request["output_sha256"] for request in harness_cell.get("requests", ())]


def _validate_table3_harness_group(group: GroupRequest, harness_cells: dict[str, dict]) -> dict:
    """按冻结 trace 校验原始 A/B/C/D；不能只信 worker 预计算的 hash 或状态。"""
    expected_arms = set("ABCD")
    if set(harness_cells) != expected_arms:
        raise OrchestratorError(
            f"Table 3 g{group.group} 缺失或重复原始档：{sorted(harness_cells)}"
        )
    workload = group.workload
    context = int(workload["context"])
    decode_tokens = int(workload["decode_tokens"])
    max_batched = int(workload["max_num_batched_tokens"])
    warmup_passes = int(workload.get("warmup_passes", 1))
    trace_events = workload.get("trace_events")
    if not isinstance(trace_events, list) or len(trace_events) != 2 \
            or {event.get("kind") for event in trace_events} != {"prefill_mid", "decode_mid"}:
        raise OrchestratorError(f"Table 3 g{group.group}: frozen trace_events 不完整")
    prefill_spec = next(event for event in trace_events if event["kind"] == "prefill_mid")
    decode_spec = next(event for event in trace_events if event["kind"] == "decode_mid")
    if prefill_spec.get("boundary") != "after_first_prefill_chunk":
        raise OrchestratorError(f"Table 3 g{group.group}: 未知 prefill boundary")
    decode_at_fire = int(decode_spec["after_output_tokens"])
    expected_events = {
        "prefill_mid": (int(prefill_spec["target"]), max_batched - 1, 0),
        "decode_mid": (int(decode_spec["target"]), context + decode_at_fire - 1,
                       decode_at_fire),
    }
    from tests.benchmarks.hybrid_swap_bench import (
        make_prompts, output_fingerprint, prompt_fingerprint,
    )
    expected_prompt_fingerprint = prompt_fingerprint(make_prompts(context, 2))
    baseline_outputs = None
    kv_blocks = set()
    for arm in "ABCD":
        cell = harness_cells[arm]
        if cell.get("status") != "ok":
            raise OrchestratorError(f"Table 3 g{group.group} arm {arm}: {cell.get('status')}")
        if cell.get("prompt_seed") != _table3_prompt_seed() \
                or cell.get("prompt_fingerprint") != expected_prompt_fingerprint:
            raise OrchestratorError(f"Table 3 g{group.group} arm {arm}: prompt 身份不符")
        expected_recovery = "hybrid_swap" if arm in "CD" else "recompute"
        expected_host = group.engine_kwargs_by_recovery[expected_recovery].get(
            "hybrid_swap_host_bytes"
        )
        expected_config = {
            "weights": workload["weights"],
            "kvcache_dtype": group.engine_kwargs_by_recovery[expected_recovery]["kvcache_dtype"],
            "kvcache_block_size": group.engine_kwargs_by_recovery[expected_recovery]["kvcache_block_size"],
            "context": context, "decode_tokens": decode_tokens,
            "warmup_passes": warmup_passes,
            "hybrid_swap_host_bytes": expected_host,
            "gpu_memory_utilization": group.engine_kwargs_by_recovery[expected_recovery][
                "gpu_memory_utilization"
            ],
            "max_num_batched_tokens": max_batched,
            "preemption_recovery": expected_recovery,
        }
        drift = {key: {"expected": expected, "actual": cell.get(key)}
                 for key, expected in expected_config.items() if cell.get(key) != expected}
        if drift:
            raise OrchestratorError(f"Table 3 g{group.group} arm {arm} 配置漂移：{drift}")
        steps = cell.get("steps")
        idle = cell.get("idle_poll_steps")
        if not isinstance(steps, int) or steps <= 0 or not isinstance(idle, int) \
                or idle < 0 or idle / steps >= 0.5:
            raise OrchestratorError(f"Table 3 g{group.group} arm {arm}: idle spin")
        kv_blocks.add(cell.get("kv_blocks"))
        requests = cell.get("requests")
        if not isinstance(requests, list) or len(requests) != 2:
            raise OrchestratorError(f"Table 3 g{group.group} arm {arm}: 请求不完整")
        outputs = []
        for index, request in enumerate(requests):
            token_ids = request.get("output_token_ids", ())
            if request.get("index") != index or request.get("prompt_tokens") != context \
                    or len(token_ids) != decode_tokens \
                    or request.get("output_sha256") != output_fingerprint(token_ids):
                raise OrchestratorError(f"Table 3 g{group.group} arm {arm}: 请求长度/hash/顺序不符")
            outputs.append((index, token_ids))
        if arm == "A":
            baseline_outputs = outputs
        elif arm in "CD" and outputs != baseline_outputs:
            raise OrchestratorError(f"Table 3 g{group.group} arm {arm}: output mismatch")
        # arm B (recompute) 不参与逐 token 相等性检查：重新 prefill 走 chunk kernel，
        # 且另一条请求被抢占后本请求的 decode 批结构随之改变（split-K 按 batch 路由），
        # 与 no_preempt 逐位等价从不是它的设计保证——`benchmark/correctness.py` 的
        # swap 门禁（6ebfb56c）已把这条比较改成只记录不否决，这里补齐同一政策。

        stats = cell.get("stats", {})
        if stats.get("swap_failures") or stats.get("swap_overflow_recompute"):
            raise OrchestratorError(f"Table 3 g{group.group} arm {arm}: swap failure/overflow")
        expected_preemptions = 2 if arm == "B" else 0
        expected_swap_preemptions = 2 if arm in "CD" else 0
        if stats.get("preemptions", 0) != expected_preemptions \
                or stats.get("swap_preemptions", 0) != expected_swap_preemptions:
            raise OrchestratorError(f"Table 3 g{group.group} arm {arm}: 额外或缺失抢占")
        recomputed = stats.get("recomputed_prefill_tokens")
        expected_recomputed = sum(boundary for _, boundary, _ in expected_events.values())
        if arm == "B" and recomputed != expected_recomputed:
            raise OrchestratorError(
                f"Table 3 g{group.group} arm B: recompute 记账应为 {expected_recomputed}，"
                f"实际 {recomputed}"
            )
        if arm in "ACD" and recomputed != 0:
            raise OrchestratorError(f"Table 3 g{group.group} arm {arm}: unexpected recompute")

        events = cell.get("events")
        if arm == "A":
            if events:
                raise OrchestratorError(f"Table 3 g{group.group} arm A 不应有抢占事件")
            continue
        if not isinstance(events, list) or len(events) != 2 \
                or {event.get("kind") for event in events} != set(expected_events):
            raise OrchestratorError(f"Table 3 g{group.group} arm {arm}: 语义事件不完整")
        for event in events:
            observed = (event.get("target"), event.get("boundary_tokens"),
                        event.get("tokens_at_fire"))
            if observed != expected_events[event["kind"]]:
                raise OrchestratorError(
                    f"Table 3 g{group.group} arm {arm}: preemption boundary mismatch {observed}"
                )
            target = int(event["target"])
            if event.get("seq_id") != requests[target].get("seq_id"):
                raise OrchestratorError(f"Table 3 g{group.group} arm {arm}: 抢占请求不符")
            next_token = event.get("next_token_s")
            if not isinstance(next_token, (int, float)) or not 0 < float(next_token) < math.inf:
                raise OrchestratorError(f"Table 3 g{group.group} arm {arm}: token stall 无效")
            if arm in "CD":
                ready = event.get("restore_ready_s")
                if not isinstance(ready, (int, float)) or not 0 <= float(ready) <= float(next_token):
                    raise OrchestratorError(f"Table 3 g{group.group} arm {arm}: restore 时序无效")
                parts = event.get("checkpoint_bytes")
                required_parts = ("kv_payload", "kv_scale", "gdn_conv", "gdn_recurrent")
                if not isinstance(parts, dict) or any(
                        not isinstance(parts.get(name), int) or parts[name] <= 0
                        for name in required_parts):
                    raise OrchestratorError(
                        f"Table 3 g{group.group} arm {arm}: checkpoint 分项不完整"
                    )
                if parts.get("total") != sum(parts[name] for name in required_parts):
                    raise OrchestratorError(
                        f"Table 3 g{group.group} arm {arm}: checkpoint total 不一致"
                    )
                host_pool = event.get("host_pool")
                expected_budget = group.engine_kwargs_by_recovery["hybrid_swap"][
                    "hybrid_swap_host_bytes"
                ]
                if not isinstance(host_pool, dict) or host_pool.get("budget_bytes") != expected_budget \
                        or not 0 < host_pool.get("allocated_bytes", 0) <= expected_budget \
                        or not 0 < host_pool.get("leased_bytes", 0) <= host_pool["allocated_bytes"]:
                    raise OrchestratorError(f"Table 3 g{group.group} arm {arm}: host pool 记账无效")
                blocking = event.get("blocking_wait_s")
                if (arm == "C" and (not isinstance(blocking, (int, float)) or blocking <= 0)) \
                        or (arm == "D" and blocking is not None):
                    raise OrchestratorError(f"Table 3 g{group.group} arm {arm}: blocking 模式不符")
    if len(kv_blocks) != 1 or None in kv_blocks:
        raise OrchestratorError(f"Table 3 g{group.group} 的实际 KV blocks 不一致：{kv_blocks}")
    return {
        "passed": True,
        "warmup_passes": warmup_passes,
        "prompt_seed": _table3_prompt_seed(),
        "event_contract": {kind: list(values) for kind, values in expected_events.items()},
    }


def _table3_prompt_seed() -> int:
    from tests.benchmarks.hybrid_swap_bench import PROMPT_SEED

    return PROMPT_SEED


def _table3_observation(harness_cell: dict, reference: list[str] | None,
                        validation: dict) -> dict:
    fingerprints = _output_fingerprints(harness_cell)
    return {
        "stall_s": _stall_from_events(harness_cell, "decode_mid"),
        "prefill_stall_s": _stall_from_events(harness_cell, "prefill_mid"),
        "recomputed_prefill_tokens": harness_cell["stats"]["recomputed_prefill_tokens"],
        "wall_s": harness_cell["wall_s"],
        "steps": harness_cell["steps"],
        "idle_poll_steps": harness_cell["idle_poll_steps"],
        "swap_failures": harness_cell["stats"].get("swap_failures", 0),
        "swap_overflow_recompute": harness_cell["stats"].get("swap_overflow_recompute", 0),
        "kv_blocks": harness_cell["kv_blocks"],
        "hybrid_state_allocation": harness_cell.get("hybrid_state_allocation", {}),
        "events": harness_cell.get("events", []),
        "token_identical": (fingerprints == reference) if reference is not None else False,
        "output_sha256": fingerprints,
        "trace_validated": validation.get("passed") is True,
        "trace_validation": validation,
    }


def run_table3_group(group: GroupRequest, *, batch_dir: Path | str, phase: str,
                     frozen_fingerprint: str, worker: Worker,
                     artifact_path: Path | str | None = None,
                     dataset_fingerprint: str = "") -> list[dict]:
    """跑完一组：两次 worker 调用（两个 recovery），落盘三个主表格 + 一个 diagnostics 格。

    逐 token 一致性在**计时全部结束之后**比对：原始 token 序列先落盘，再与同组的
    no-preempt 参考比较。比对失败不过滤样本，而是把该格标成不一致，由汇总层的门禁
    拒绝发布 headline。
    """
    harness_cells: dict[str, dict] = {}
    resolved_by_recovery: dict[str, dict] = {}
    compile_by_recovery: dict[str, dict] = {}
    fingerprints_by_recovery: dict[str, str] = {}
    stdout_by_recovery: dict[str, str] = {}
    stderr_by_recovery: dict[str, str] = {}
    errors: dict[str, str] = {}
    duplicate_arms: set[str] = set()

    for recovery in group.recovery_order:
        result = worker(group.payload_for(recovery))
        compile_by_recovery[recovery] = dict(result.get("compile_mode", {}))
        stdout_by_recovery[recovery] = result.get("stdout", "")
        stderr_by_recovery[recovery] = result.get("stderr", "")
        if result.get("status") != "ok":
            errors[recovery] = result.get("error", "unknown")
            continue
        resolved_by_recovery[recovery] = dict(result.get("resolved_config", {}))
        fingerprints_by_recovery[recovery] = str(result.get("dataset_fingerprint", ""))
        for cell in result.get("cells", ()):
            if cell["arm"] in harness_cells:
                duplicate_arms.add(cell["arm"])
            harness_cells[cell["arm"]] = cell

    reference = _output_fingerprints(harness_cells["A"]) if "A" in harness_cells else None
    actual_fingerprints = {value for value in fingerprints_by_recovery.values() if value}
    validation_error = ""
    validation = {}
    if duplicate_arms:
        validation_error = f"Table 3 g{group.group} 出现重复原始档：{sorted(duplicate_arms)}"
    elif len(actual_fingerprints) > 1:
        validation_error = (
            f"Table 3 g{group.group} 的两次引擎调用拿到不同 trace 指纹："
            f"{fingerprints_by_recovery}"
        )
    else:
        try:
            validation = _validate_table3_harness_group(group, harness_cells)
        except OrchestratorError as exc:
            validation_error = str(exc)
    actual_dataset_fingerprint = next(iter(actual_fingerprints), dataset_fingerprint)

    written: list[dict] = []
    everything = {**TABLE3_ARM_TO_HARNESS,
                  **{name: code for code, name in TABLE3_DIAGNOSTIC_ARMS.items()}}
    for arm, harness_arm in everything.items():
        subdir = None if arm in TABLE3_ARM_TO_HARNESS else "diagnostics"
        recovery = "recompute" if harness_arm in TABLE3_RECOVERY_ARMS["recompute"] else "hybrid_swap"
        harness_cell = harness_cells.get(harness_arm)
        request = CellRequest(
            batch_id=group.batch_id, table="table3", arm=arm, group=group.group,
            concurrency=0, seed=group.seed, model_path=group.model_path,
            engine_kwargs=group.engine_kwargs_by_recovery[recovery], workload=group.workload,
        )
        if validation_error or harness_cell is None or harness_cell.get("status") != "ok":
            cell = _table3_cell(
                request, phase, frozen_fingerprint, status="error", observation={}, resolved={},
                compile_mode=compile_by_recovery.get(recovery, {}),
                error=validation_error or (harness_cell or {}).get("status")
                or errors.get(recovery, "missing_arm"),
                stdout=stdout_by_recovery.get(recovery, ""),
                stderr=stderr_by_recovery.get(recovery, ""),
            )
        else:
            observation = _table3_observation(harness_cell, reference, validation)
            resolved = dict(resolved_by_recovery.get(recovery, {}))
            resolved["num_kvcache_blocks"] = harness_cell["kv_blocks"]
            cell = _table3_cell(
                request, phase, frozen_fingerprint, status="ok",
                observation=observation, resolved=resolved,
                compile_mode=compile_by_recovery.get(recovery, {}),
                stdout=stdout_by_recovery.get(recovery, ""),
                stderr=stderr_by_recovery.get(recovery, ""),
            )
            if arm in TABLE3_ARM_TO_HARNESS:
                _check_resolved(request, resolved)

        write_cell_document(cell, request, batch_dir=batch_dir, phase=phase,
                            frozen_fingerprint=frozen_fingerprint,
                            artifact_path=artifact_path,
                            dataset_fingerprint=actual_dataset_fingerprint, subdir=subdir)
        written.append(cell)
    return written


def _table3_cell(request: CellRequest, phase: str, frozen_fingerprint: str, *, status: str,
                 observation: dict, resolved: dict, error: str = "",
                 compile_mode: dict | None = None, stdout: str = "", stderr: str = "") -> dict:
    return {
        "schema": CELL_SCHEMA, "batch_id": request.batch_id, "phase": phase,
        "table": request.table, "arm": request.arm, "group": request.group,
        "concurrency": request.concurrency, "seed": request.seed,
        "dataset_seed": _dataset_seed(request), "status": status,
        "observation": observation, "resolved_config": resolved,
        "compile_mode": dict(compile_mode or {}),
        "requested_engine_kwargs": dict(request.engine_kwargs),
        "workload": dict(request.workload), "stdout": stdout, "stderr": stderr, "error": error,
        "frozen_fingerprint": frozen_fingerprint,
    }


def _swap_worker(payload: dict, workdir: Path | str) -> dict:
    """Table 3 的一次调用：一个 recovery 配置下的两档，共用一次引擎构建。"""
    from tests.benchmarks.subprocess_quant import WorkerRequest, run_worker

    engine_kwargs = dict(payload["engine_kwargs"])
    workload = payload["workload"]
    config = {
        "weights": workload["weights"],
        "kvcache_dtype": engine_kwargs["kvcache_dtype"],
        "context": int(workload["context"]),
        "decode_tokens": int(workload["decode_tokens"]),
        "arms": list(payload["harness_arms"]),
        "preemption_recovery": payload["recovery"],
        "hybrid_swap_host_bytes": engine_kwargs.get("hybrid_swap_host_bytes"),
        "hybrid_swap_max_checkpoints": engine_kwargs.get("hybrid_swap_max_checkpoints", 2),
        "gpu_memory_utilization": engine_kwargs["gpu_memory_utilization"],
        "max_num_batched_tokens": int(workload["max_num_batched_tokens"]),
        "warmup_passes": int(workload.get("warmup_passes", 1)),
        "engine_kwargs": engine_kwargs,
    }
    request = WorkerRequest(
        operation="hybrid_swap_cell", model_path=payload["model_path"],
        quantization=None, kvcache_dtype=engine_kwargs["kvcache_dtype"], config=config,
    )
    result = run_worker(request, str(workdir))
    return {"status": "ok", "cells": result["cells"],
            "resolved_config": result.get("resolved_config", {}),
            "compile_mode": result.get("compile_mode", {}),
            "dataset_fingerprint": result.get("prompt_fingerprint", ""),
            "stdout": result.get("stdout", ""), "stderr": result.get("stderr", ""), "error": ""}


_TABLE_WORKERS["table3"] = _swap_worker
