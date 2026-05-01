"""Dependency-aware operator attribution 的独立子进程 CLI。"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from benchmarks.operator_replay import (
    FAMILY_ORDER,
    Qwen3ReplayAdapter,
    ReplayCase,
    run_dependency_replay,
)
from benchmarks.protocol import (
    OPERATOR_ATTRIBUTION_CONFIG_PATH,
    OperatorAttributionConfig,
    build_run_manifest,
    fingerprint_dataset,
    load_operator_attribution_config,
    write_attribution_rows,
    write_json_atomic,
)
from benchmarks.timing import AttributionRow

OPERATOR_RESULT_PREFIX = "RESULT_JSON:"
_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_OUTPUT = _REPO_ROOT / "data" / "operator-attribution.jsonl"
_DEFAULT_TIMEOUT_S = 60 * 60


class ChildProtocolError(RuntimeError):
    """子进程没有遵守单行结果协议。"""


@dataclass(frozen=True)
class ChildRunResult:
    """一个 baseline 子进程返回的全部 case rows 与路径身份。"""

    schema_version: int
    baseline_label: str
    rows: tuple[AttributionRow, ...]
    path_identity: dict[str, int | str]

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("schema_version must be 1")
        if (
            not isinstance(self.baseline_label, str)
            or not self.baseline_label.strip()
        ):
            raise ValueError("baseline_label must be a non-empty string")
        rows = tuple(self.rows)
        if not rows:
            raise ValueError("rows must not be empty")
        if any(not isinstance(row, AttributionRow) for row in rows):
            raise ValueError("rows must contain AttributionRow values")
        if any(row.baseline_label != self.baseline_label for row in rows):
            raise ValueError("row baseline_label must match child baseline_label")
        object.__setattr__(self, "rows", rows)
        if not isinstance(self.path_identity, dict):
            raise ValueError("path_identity must be an object")
        for key, value in self.path_identity.items():
            if (
                not isinstance(key, str)
                or not key
                or isinstance(value, bool)
                or not isinstance(value, (int, str))
            ):
                raise ValueError("path_identity must map strings to int or str values")

    def to_json(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "baseline_label": self.baseline_label,
            "rows": [asdict(row) for row in self.rows],
            "path_identity": dict(self.path_identity),
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> "ChildRunResult":
        expected = {"schema_version", "baseline_label", "rows", "path_identity"}
        actual = set(payload)
        if actual != expected:
            raise ValueError(
                f"child result fields mismatch: missing={sorted(expected - actual)}, "
                f"unknown={sorted(actual - expected)}"
            )
        raw_rows = payload["rows"]
        if not isinstance(raw_rows, list) or not raw_rows:
            raise ValueError("rows must be a non-empty array")
        row_fields = {field.name for field in fields(AttributionRow)}
        rows = []
        for index, raw_row in enumerate(raw_rows):
            if not isinstance(raw_row, Mapping):
                raise ValueError(f"rows[{index}] must be an object")
            actual_row_fields = set(raw_row)
            if actual_row_fields != row_fields:
                raise ValueError(
                    f"rows[{index}] fields mismatch: "
                    f"missing={sorted(row_fields - actual_row_fields)}, "
                    f"unknown={sorted(actual_row_fields - row_fields)}"
                )
            kwargs = dict(raw_row)
            if not isinstance(kwargs["samples_us"], (list, tuple)):
                raise ValueError(f"rows[{index}].samples_us must be an array")
            kwargs["samples_us"] = tuple(kwargs["samples_us"])
            rows.append(AttributionRow(**kwargs))
        return cls(
            schema_version=payload["schema_version"],
            baseline_label=payload["baseline_label"],
            rows=tuple(rows),
            path_identity=dict(payload["path_identity"]),
        )


def parse_child_process(
    process: subprocess.CompletedProcess[str],
    *,
    label: str,
) -> ChildRunResult:
    """严格解析一个已结束子进程；非零退出和协议歧义都拒绝。"""
    if process.returncode != 0:
        raise ChildProtocolError(
            f"baseline {label} 子进程退出码 {process.returncode}\n"
            f"--- stdout ---\n{process.stdout[-2000:]}\n"
            f"--- stderr ---\n{process.stderr[-2000:]}"
        )
    lines = process.stdout.splitlines()
    result_lines = [line for line in lines if line.startswith(OPERATOR_RESULT_PREFIX)]
    if not result_lines:
        raise ChildProtocolError(
            f"baseline {label} 未产出 {OPERATOR_RESULT_PREFIX!r} 结果\n"
            f"--- stdout ---\n{process.stdout[-2000:]}\n"
            f"--- stderr ---\n{process.stderr[-2000:]}"
        )
    if len(result_lines) != 1:
        raise ChildProtocolError(
            f"baseline {label} 产出多行结果，协议要求正好一行"
        )
    extra = [
        line
        for line in lines
        if line.strip() and not line.startswith(OPERATOR_RESULT_PREFIX)
    ]
    if extra:
        raise ChildProtocolError(
            f"baseline {label} stdout 含结果行之外的输出: {extra[-3:]}"
        )
    try:
        payload = json.loads(result_lines[0][len(OPERATOR_RESULT_PREFIX) :])
    except json.JSONDecodeError as exc:
        raise ChildProtocolError(f"baseline {label} 结果 JSON 非法: {exc}") from exc
    try:
        result = ChildRunResult.from_json(payload)
    except (TypeError, ValueError) as exc:
        raise ChildProtocolError(f"baseline {label} 结果 schema 非法: {exc}") from exc
    if result.baseline_label != label:
        raise ChildProtocolError(
            f"baseline identity mismatch: expected {label!r}, "
            f"actual {result.baseline_label!r}"
        )
    return result


def run_child_command(
    command: Sequence[str],
    *,
    env: Mapping[str, str],
    timeout_s: int,
    label: str,
) -> ChildRunResult:
    """运行一个 baseline child，并把 timeout 转成带诊断的协议错误。"""
    try:
        process = subprocess.run(
            list(command),
            cwd=_REPO_ROOT,
            env=dict(env),
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired as exc:
        stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else exc.stderr
        raise ChildProtocolError(
            f"baseline {label} 子进程超时（{timeout_s}s）"
            + (f"\n--- stderr ---\n{stderr[-2000:]}" if stderr else "")
        ) from exc
    return parse_child_process(process, label=label)


def build_replay_cases(
    config: OperatorAttributionConfig,
    baseline_label: str,
) -> tuple[ReplayCase, ...]:
    """从显式配置展开矩阵；prefill 固定 eager，decode 才允许 graph。"""
    if baseline_label not in config.baseline_labels:
        raise ValueError(f"label {baseline_label!r} is not configured")
    cases = []
    if "eager" in config.execution_modes:
        cases.extend(
            ReplayCase(
                case_id=f"prefill-m{tokens}",
                phase="prefill",
                batch_size=1,
                query_tokens=tokens,
                context_tokens=0,
                baseline_label=baseline_label,
                execution_mode="eager",
            )
            for tokens in config.prefill_tokens
        )
    for batch in config.decode_batches:
        for context in config.decode_contexts:
            case_id = f"decode-b{batch}-c{context}"
            cases.extend(
                ReplayCase(
                    case_id=case_id,
                    phase="decode",
                    batch_size=batch,
                    query_tokens=1,
                    context_tokens=context,
                    baseline_label=baseline_label,
                    execution_mode=mode,
                )
                for mode in config.execution_modes
            )
    return tuple(cases)


def filter_replay_cases(
    cases: Sequence[ReplayCase],
    case_id: str | None,
) -> tuple[ReplayCase, ...]:
    if case_id is None:
        return tuple(cases)
    selected = tuple(case for case in cases if case.case_id == case_id)
    if not selected:
        available = sorted({case.case_id for case in cases})
        raise ValueError(f"case {case_id!r} is not configured; available={available}")
    return selected


def select_labels(
    config: OperatorAttributionConfig,
    labels_csv: str | None,
) -> tuple[str, ...]:
    if labels_csv is None:
        return config.baseline_labels
    requested = tuple(part.strip() for part in labels_csv.split(",") if part.strip())
    if not requested or len(set(requested)) != len(requested):
        raise ValueError("labels must be a non-empty unique comma-separated list")
    unknown = [label for label in requested if label not in config.baseline_labels]
    if unknown:
        raise ValueError(
            f"label values {unknown!r} are not configured; "
            f"available={list(config.baseline_labels)!r}"
        )
    return tuple(label for label in config.baseline_labels if label in requested)


def _failure_rows(
    cases: Sequence[ReplayCase],
    *,
    warmup: int,
    repeats: int,
    error: str,
) -> tuple[AttributionRow, ...]:
    rows = []
    for case in cases:
        for family in FAMILY_ORDER:
            rows.append(
                AttributionRow(
                    schema_version=1,
                    case_id=case.case_id,
                    phase=case.phase,
                    workload_path=(
                        "fresh_prefill"
                        if case.phase == "prefill"
                        else "paged_decode"
                    ),
                    execution_mode=case.execution_mode,
                    baseline_label=case.baseline_label,
                    family=family,
                    subfamily=None,
                    layer_count=0,
                    dispatch_count=0,
                    shape_signature={"coverage": "failed_before_replay"},
                    input_dtype="unknown",
                    weight_dtype="unknown",
                    kv_dtype=(
                        "uint8"
                        if case.baseline_label == "w8a8_int8kv"
                        else "float16"
                    ),
                    backend="unknown",
                    warmup=warmup,
                    repeats=repeats,
                    samples_us=(),
                    median_us=None,
                    p90_us=None,
                    share=None,
                    attributed_total_us=None,
                    status="failed",
                    error=error,
                )
            )
    return tuple(rows)


def _override_model(
    config: OperatorAttributionConfig,
    model_override: str | None,
) -> OperatorAttributionConfig:
    if model_override is None:
        return config
    model = Path(os.path.expanduser(model_override)).resolve()
    if not model.is_dir():
        raise ValueError(f"model path does not exist: {model}")
    return replace(config, model=model)


def _run_child(args: argparse.Namespace, config: OperatorAttributionConfig) -> int:
    label = select_labels(config, args.labels)
    if len(label) != 1:
        raise ValueError("child requires exactly one baseline label")
    baseline_label = label[0]
    cases = filter_replay_cases(
        build_replay_cases(config, baseline_label),
        args.case,
    )
    llm = None
    try:
        with contextlib.redirect_stdout(sys.stderr):
            import torch

            from myvllm import LLM

            torch.manual_seed(config.seed)
            kvcache_dtype = (
                "int8" if baseline_label == "w8a8_int8kv" else "fp16"
            )
            llm = LLM(
                str(config.model),
                enforce_eager="cuda_graph" not in config.execution_modes,
                tensor_parallel_size=1,
                quantization="w8a8",
                kvcache_dtype=kvcache_dtype,
                max_model_len=max(config.decode_contexts),
                max_num_batched_tokens=max(config.prefill_tokens),
                max_num_seqs=max(config.decode_batches),
            )
            adapter = Qwen3ReplayAdapter.from_engine(llm, seed=config.seed)
            rows = []
            for case in cases:
                try:
                    rows.extend(
                        run_dependency_replay(
                            adapter,
                            case,
                            warmup=config.warmup,
                            repeats=config.repeats,
                        )
                    )
                except Exception as exc:
                    rows.extend(
                        _failure_rows(
                            (case,),
                            warmup=config.warmup,
                            repeats=config.repeats,
                            error=str(exc) or repr(exc),
                        )
                    )
            try:
                path_identity = adapter.path_identity()
            except Exception as exc:
                path_identity = {
                    "quantization": "w8a8",
                    "kv_dtype": kvcache_dtype,
                    "producer_fusion": int(
                        bool(getattr(adapter.runner, "w8a8_producer_fusion", False))
                    ),
                    "error": str(exc) or repr(exc),
                }
    except Exception as exc:
        rows = list(
            _failure_rows(
                cases,
                warmup=config.warmup,
                repeats=config.repeats,
                error=str(exc) or repr(exc),
            )
        )
        path_identity = {
            "quantization": "w8a8",
            "kv_dtype": (
                "int8" if baseline_label == "w8a8_int8kv" else "fp16"
            ),
            "producer_fusion": 0,
            "error": str(exc) or repr(exc),
        }
    finally:
        if llm is not None:
            with contextlib.redirect_stdout(sys.stderr):
                try:
                    llm.exit()
                except Exception as exc:
                    print(f"child cleanup failed: {exc!r}", file=sys.stderr)
    result = ChildRunResult(
        schema_version=1,
        baseline_label=baseline_label,
        rows=tuple(rows),
        path_identity=path_identity,
    )
    print(
        OPERATOR_RESULT_PREFIX
        + json.dumps(
            result.to_json(),
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )
    return 0


def _child_command(
    args: argparse.Namespace,
    *,
    label: str,
) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "benchmarks.operator_attribution",
        "--config",
        str(args.config),
        "--labels",
        label,
        "--_child",
    ]
    if args.model is not None:
        command.extend(["--model", args.model])
    if args.case is not None:
        command.extend(["--case", args.case])
    return command


def _run_parent(args: argparse.Namespace, config: OperatorAttributionConfig) -> int:
    labels = select_labels(config, args.labels)
    selected_cases = tuple(
        case
        for label in labels
        for case in filter_replay_cases(build_replay_cases(config, label), args.case)
    )
    effective_config = config.to_json()
    effective_config["selection"] = {
        "labels": list(labels),
        "case": args.case,
    }
    # 先验证 artifact triple 与 manifest，避免 GPU 跑完才发现不能形成可追溯结果。
    manifest = build_run_manifest(
        effective_config,
        artifact_path=config.model,
        dataset_fingerprint=fingerprint_dataset(
            asdict(case) for case in selected_cases
        ),
        warmup=config.warmup,
        repeats=config.repeats,
    )
    results = []
    for label in labels:
        cases = filter_replay_cases(build_replay_cases(config, label), args.case)
        try:
            result = run_child_command(
                _child_command(args, label=label),
                env=os.environ,
                timeout_s=_DEFAULT_TIMEOUT_S,
                label=label,
            )
        except ChildProtocolError as exc:
            print(str(exc), file=sys.stderr)
            result = ChildRunResult(
                schema_version=1,
                baseline_label=label,
                rows=_failure_rows(
                    cases,
                    warmup=config.warmup,
                    repeats=config.repeats,
                    error=str(exc),
                ),
                path_identity={
                    "quantization": "w8a8",
                    "kv_dtype": (
                        "int8" if label == "w8a8_int8kv" else "fp16"
                    ),
                    "producer_fusion": 0,
                    "error": str(exc),
                },
            )
        results.append(result)

    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = tuple(row for result in results for row in result.rows)
    write_attribution_rows(output, rows)
    identity_path = output.with_suffix(".identity.json")
    write_json_atomic(
        identity_path,
        {
            result.baseline_label: result.path_identity
            for result in results
        },
    )
    manifest_path = output.with_suffix(".manifest.json")
    write_json_atomic(manifest_path, manifest.to_json())
    print(f"wrote {len(rows)} rows to {output}")
    print(f"wrote manifest to {manifest_path}")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run dependency-aware Qwen3 operator attribution."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=OPERATOR_ATTRIBUTION_CONFIG_PATH,
    )
    parser.add_argument("--labels")
    parser.add_argument("--model")
    parser.add_argument("--case")
    parser.add_argument("--output", type=Path, default=_DEFAULT_OUTPUT)
    parser.add_argument("--_child", action="store_true", help=argparse.SUPPRESS)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    # --model 会整体替换配置里的 checkpoint，此时不必再要求配置默认路径存在；
    # _override_model 对覆盖值做同样的存在性校验，不存在放宽的路径。
    config = _override_model(
        load_operator_attribution_config(
            args.config,
            require_model=args.model is None,
        ),
        args.model,
    )
    if args._child:
        return _run_child(args, config)
    return _run_parent(args, config)


if __name__ == "__main__":
    raise SystemExit(main())
