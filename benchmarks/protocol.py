"""Benchmark 公共协议：run manifest、结构化结果落盘与数据指纹。

一条规则：任何一份正式 benchmark 数字都必须能回答"在哪个 revision、哪块卡、哪个 seed、
哪份数据、用什么命令跑出来的"。答不上来的运行不允许被标记为正式结果（`is_official`
为 False），只能当探索性数字看。

分工：规范化 JSON / 原子写 / 哈希这些原语只在 `myvllm.quant.artifact` 里实现一份，
本模块只做 benchmark 侧的组装。JSONL/CSV 是结果事实源，Markdown 一律由脚本从中生成。

多进程写文件的约定由本模块定义：子进程只往 stdout 打一行带固定前缀的 JSON，父进程
收齐后一次性原子写完整 JSONL。不实现跨进程"原子 append"——多写者同时 append 无法
保证行不交错，而 benchmark 每格都要单起子进程（引擎用全局进程组与固定 shm 名，
一个进程只能建一个 LLM）。
"""

import json
import math
import os
import subprocess
import sys
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any, Iterable, Mapping

from myvllm.quant.artifact import (
    ARTIFACT_MANIFEST_FILENAME,
    FORMAT_VERSION,
    QuantArtifactError,
    QuantConfigError,
    canonical_json_text,
    check_exact_keys,
    check_integer,
    check_iso8601_timestamp,
    check_nonempty_string,
    check_sha256_hex,
    dump_canonical_json,
    dump_canonical_jsonl,
    load_artifact_manifest,
    load_json_object,
)

from benchmarks.timing import AttributionRow

_REPO_ROOT = Path(__file__).resolve().parent.parent
STAGE3_CONFIG_PATH = _REPO_ROOT / "configs" / "benchmarks" / "w8a8.json"
OPERATOR_ATTRIBUTION_CONFIG_PATH = (
    _REPO_ROOT / "configs" / "benchmarks" / "operator-attribution-qwen3-4b.json"
)
MIXED_BATCH_TRACE_CONFIG_PATH = (
    _REPO_ROOT / "configs" / "benchmarks" / "mixed-batch-trace-qwen3-4b.json"
)

# 子进程结果协议：前缀式单行 JSON。带前缀而非裸 JSON，是为了让子进程的 stderr 诊断
# 与库的启动噪声可以自由输出而不污染结果解析。
RESULT_PREFIX = "RESULT_JSON "

# benchmark 配置的顶层必填字段。多一个少一个都拒绝：拼错的键静默生效比缺字段更难查。
_CONFIG_KEYS = frozenset(
    {
        "schema_version",
        "seed",
        "defaults",
        "models",
        "dtypes",
        "kernel_matrix",
        "engine_matrix",
        "serving_matrix",
        "calibration",
        "attribution",
        "precision_gate",
    }
)

_SECTION_KEYS = {
    "defaults": {"warmup", "repeats"},
    "models": {"fp", "smoke", "w4a16", "w8a8"},
    "kernel_matrix": {"m_values", "shapes", "warmup", "repeats"},
    "engine_matrix": {
        "m_values",
        "prompt_lens",
        "output_lens",
        "graph_batch_sizes",
        "max_num_seqs",
        "warmup",
        "repeats",
    },
    "serving_matrix": {
        "concurrency",
        "prompt_lens",
        "output_lens",
        "warmup_requests",
        "repeats",
    },
    "calibration": {
        "dataset_name",
        "num_samples",
        "seq_len",
        "alphas",
        "smoke_num_samples",
        "smoke_seq_len",
    },
    "attribution": {"cases", "num_samples", "seq_len", "heavy_tail_sigma"},
    "precision_gate": {
        "baseline_fp_ppl",
        "baseline_naive_w8a8_ppl",
        "green_delta_ppl",
        "yellow_delta_ppl",
        "min_recovered_fraction",
    },
}

_SUPPORTED_DTYPES = frozenset({"float16", "bfloat16"})
_ATTRIBUTION_CASES = frozenset({"fp16", "w8a16_fake", "w16a8_fake", "w8a8_fake"})
_OPERATOR_ATTRIBUTION_KEYS = frozenset(
    {
        "schema_version",
        "model",
        "seed",
        "warmup",
        "repeats",
        "prefill_tokens",
        "decode_batches",
        "decode_contexts",
        "baseline_labels",
        "execution_modes",
    }
)
_OPERATOR_BASELINE_LABELS = frozenset({"w8a8_fp16kv", "w8a8_int8kv"})
_OPERATOR_EXECUTION_MODES = frozenset({"eager", "cuda_graph"})
_MIXED_BATCH_TRACE_KEYS = frozenset(
    {
        "schema_version",
        "model",
        "seed",
        "max_num_seqs",
        "kvcache_block_size",
        "gpu_memory_utilization",
        "warmup_runs",
        "repeats",
        "budgets",
        "kv_variants",
        "execution_modes",
        "decode_stream",
        "injections",
    }
)
_MIXED_BATCH_STREAM_KEYS = frozenset(
    {
        "concurrency",
        "prompt_tokens",
        "output_tokens",
        "total_requests",
        "arrival_period_steps",
    }
)
_MIXED_BATCH_INJECTION_KEYS = frozenset({"at_step", "prompt_tokens", "output_tokens"})
# 两个 P0 benchmark 共用同一套 KV 对照词汇：同一份 W8A8 产物、只换 KV payload 精度。
# 拆成两份常量迟早会漂移，读者也说不清「这两张表的 w8a8_int8kv 是不是同一档」。
_MIXED_BATCH_KV_VARIANTS = _OPERATOR_BASELINE_LABELS

# 缺任一项就不算正式结果：环境三件套 + 复现三件套
_OFFICIAL_REQUIRED = (
    "git_revision",
    "gpu_name",
    "driver_version",
    "torch_version",
    "triton_version",
    "cuda_version",
    "seed",
    "dataset_fingerprint",
    "command",
)


# --- 结果落盘 -----------------------------------------------------------------


def write_json_atomic(path: Path | str, value: Mapping[str, Any]) -> None:
    """规范化 + 原子写单个 JSON。实现在 artifact 层，这里只是 benchmark 侧的调用序。"""
    dump_canonical_json(dict(value), path)


def write_jsonl_atomic(path: Path | str, rows: Iterable[Mapping[str, Any]]) -> None:
    """一次性原子写整份 JSONL：每行一条规范化紧凑 JSON。

    先在内存里把所有行序列化完再落盘，任一行含 NaN/Inf 都会在写文件之前中止——
    结果事实源要么完整正确，要么根本不存在，不留半份。
    """
    dump_canonical_jsonl(rows, path)


def manifest_path_for(result_path: Path | str) -> Path:
    """结果文件对应的 manifest 路径：同目录、同主名、`.manifest.json` 后缀。

    约定成对而非塞进结果文件本身，是因为结果的 schema 由各 benchmark 自己定
    （有的是 rows 数组、有的是嵌套矩阵），而运行身份的字段必须跨 benchmark 一致，
    才能事后横向比对「这两张表是不是同一次环境跑的」。
    """
    result_path = Path(result_path)
    return result_path.with_suffix(".manifest.json")


def write_result_document(
    result_path: Path | str,
    payload: Any,
    *,
    config: Mapping[str, Any],
    artifact_path: Path | str | None = None,
    dataset_fingerprint: str = "",
    warmup: int | None = None,
    repeats: int | None = None,
) -> tuple[Path, Path]:
    """原子写「结果 + manifest」这一对文件，返回两者的路径。

    `payload` 的结构完全由调用方决定，本函数不校验也不改写——各 benchmark 的表
    形状不同，强行统一只会逼出一层无意义的包装。本函数保证的是另外两件事：

    1. 落盘是原子的（先写临时文件再 rename），中断不会留下半份结果；
    2. 每份结果旁边必有 manifest，记下 commit、脏文件、GPU、驱动、
       Torch/Triton/CUDA 版本、seed、warmup/repeats、完整命令行与配置指纹。

    没有第 2 条，一张性能表事后答不出「哪个 revision、哪块卡、哪个 seed」，
    就只能当探索性数字看（见 `.claude/rules/benchmarks.md` 的测量纪律）。
    """
    result_path = Path(result_path)
    manifest_path = manifest_path_for(result_path)
    manifest = build_run_manifest(
        config,
        artifact_path,
        dataset_fingerprint=dataset_fingerprint,
        warmup=warmup,
        repeats=repeats,
    )
    # 先写 manifest 再写结果：若中途失败，留下的是「有身份没数据」而不是
    # 「有数据没身份」——后者会被误当成可信结果引用。
    write_json_atomic(manifest_path, manifest.to_json())
    dump_canonical_json(payload, result_path)
    return result_path, manifest_path


def fingerprint_dataset(records: Iterable[Mapping[str, Any]]) -> str:
    """对一串记录求稳定指纹：逐条规范化 JSON 后按顺序喂进 sha256。

    顺序敏感是有意的：评测集的样本顺序会影响 PPL 与 sentinel 漂移，换了顺序就是
    换了一份数据。key 插入顺序不敏感，因为规范化 JSON 已经排过序。
    """
    digest = sha256()
    for record in records:
        digest.update(canonical_json_text(dict(record), indent=None).encode("utf-8"))
    return digest.hexdigest()


# --- benchmark 配置 -----------------------------------------------------------


def _config_section(
    config: Mapping[str, Any], name: str, source: str
) -> Mapping[str, Any]:
    value = config[name]
    if not isinstance(value, Mapping):
        raise QuantConfigError(
            f"{source}.{name} 必须是 object，实际是 {type(value).__name__}"
        )
    check_exact_keys(value, _SECTION_KEYS[name], QuantConfigError, f"{source}.{name}")
    return value


def _config_list(value: Any, name: str, source: str) -> list[Any]:
    if not isinstance(value, list) or not value:
        raise QuantConfigError(f"{source}.{name} 必须是非空数组，实际是 {value!r}")
    return value


def _check_unique(values: list[Any], name: str, source: str) -> None:
    if any(values.count(value) > 1 for value in values):
        raise QuantConfigError(f"{source}.{name} 不能包含重复值，实际是 {values!r}")


def _check_positive_int_list(value: Any, name: str, source: str) -> None:
    values = _config_list(value, name, source)
    for index, item in enumerate(values):
        check_integer(f"{source}.{name}[{index}]", item, QuantConfigError, minimum=1)
    _check_unique(values, name, source)


def _check_number(
    name: str,
    value: Any,
    source: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> None:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
    ):
        raise QuantConfigError(f"{source}.{name} 必须是有限数值，实际是 {value!r}")
    if minimum is not None and value < minimum:
        raise QuantConfigError(
            f"{source}.{name} 必须不小于 {minimum}，实际是 {value!r}"
        )
    if maximum is not None and value > maximum:
        raise QuantConfigError(
            f"{source}.{name} 必须不大于 {maximum}，实际是 {value!r}"
        )


def _validate_benchmark_config(config: Mapping[str, Any], source: str) -> None:
    if config["schema_version"] != FORMAT_VERSION:
        raise QuantConfigError(
            f"{source}.schema_version 期望 {FORMAT_VERSION!r}，实际是 {config['schema_version']!r}"
        )
    check_integer(f"{source}.seed", config["seed"], QuantConfigError)

    defaults = _config_section(config, "defaults", source)
    for name in ("warmup", "repeats"):
        check_integer(
            f"{source}.defaults.{name}",
            defaults[name],
            QuantConfigError,
            minimum=0 if name == "warmup" else 1,
        )

    models = _config_section(config, "models", source)
    for name, value in models.items():
        check_nonempty_string(f"{source}.models.{name}", value, QuantConfigError)

    dtypes = _config_list(config["dtypes"], "dtypes", source)
    _check_unique(dtypes, "dtypes", source)
    for index, dtype in enumerate(dtypes):
        check_nonempty_string(f"{source}.dtypes[{index}]", dtype, QuantConfigError)
    unknown_dtypes = [dtype for dtype in dtypes if dtype not in _SUPPORTED_DTYPES]
    if unknown_dtypes:
        raise QuantConfigError(
            f"{source}.dtypes 出现不支持的值 {unknown_dtypes!r}；支持集为 {sorted(_SUPPORTED_DTYPES)!r}"
        )

    kernel = _config_section(config, "kernel_matrix", source)
    _check_positive_int_list(kernel["m_values"], "kernel_matrix.m_values", source)
    for name in ("warmup", "repeats"):
        check_integer(
            f"{source}.kernel_matrix.{name}",
            kernel[name],
            QuantConfigError,
            minimum=0 if name == "warmup" else 1,
        )
    shapes = _config_list(kernel["shapes"], "kernel_matrix.shapes", source)
    shape_names = []
    for index, shape in enumerate(shapes):
        shape_source = f"{source}.kernel_matrix.shapes[{index}]"
        if not isinstance(shape, Mapping):
            raise QuantConfigError(f"{shape_source} 必须是 object，实际是 {shape!r}")
        check_exact_keys(shape, {"name", "k", "n"}, QuantConfigError, shape_source)
        check_nonempty_string(f"{shape_source}.name", shape["name"], QuantConfigError)
        check_integer(f"{shape_source}.k", shape["k"], QuantConfigError, minimum=1)
        check_integer(f"{shape_source}.n", shape["n"], QuantConfigError, minimum=1)
        shape_names.append(shape["name"])
    _check_unique(shape_names, "kernel_matrix.shapes.name", source)

    engine = _config_section(config, "engine_matrix", source)
    for name in ("m_values", "prompt_lens", "output_lens", "graph_batch_sizes"):
        _check_positive_int_list(engine[name], f"engine_matrix.{name}", source)
    check_integer(
        f"{source}.engine_matrix.max_num_seqs",
        engine["max_num_seqs"],
        QuantConfigError,
        minimum=1,
    )
    for name in ("warmup", "repeats"):
        check_integer(
            f"{source}.engine_matrix.{name}",
            engine[name],
            QuantConfigError,
            minimum=0 if name == "warmup" else 1,
        )

    serving = _config_section(config, "serving_matrix", source)
    for name in ("concurrency", "prompt_lens", "output_lens"):
        _check_positive_int_list(serving[name], f"serving_matrix.{name}", source)
    for name in ("warmup_requests", "repeats"):
        check_integer(
            f"{source}.serving_matrix.{name}",
            serving[name],
            QuantConfigError,
            minimum=0 if name == "warmup_requests" else 1,
        )

    calibration = _config_section(config, "calibration", source)
    check_nonempty_string(
        f"{source}.calibration.dataset_name",
        calibration["dataset_name"],
        QuantConfigError,
    )
    for name in ("num_samples", "seq_len", "smoke_num_samples", "smoke_seq_len"):
        check_integer(
            f"{source}.calibration.{name}",
            calibration[name],
            QuantConfigError,
            minimum=1,
        )
    alphas = _config_list(calibration["alphas"], "calibration.alphas", source)
    _check_unique(alphas, "calibration.alphas", source)
    for index, alpha in enumerate(alphas):
        _check_number(
            f"calibration.alphas[{index}]", alpha, source, minimum=0.0, maximum=1.0
        )

    attribution = _config_section(config, "attribution", source)
    cases = _config_list(attribution["cases"], "attribution.cases", source)
    _check_unique(cases, "attribution.cases", source)
    for index, case in enumerate(cases):
        check_nonempty_string(
            f"{source}.attribution.cases[{index}]", case, QuantConfigError
        )
    unknown_cases = [case for case in cases if case not in _ATTRIBUTION_CASES]
    if unknown_cases:
        raise QuantConfigError(
            f"{source}.attribution.cases 出现不支持的值 {unknown_cases!r}；"
            f"支持集为 {sorted(_ATTRIBUTION_CASES)!r}"
        )
    for name in ("num_samples", "seq_len"):
        check_integer(
            f"{source}.attribution.{name}",
            attribution[name],
            QuantConfigError,
            minimum=1,
        )
    _check_number(
        "attribution.heavy_tail_sigma",
        attribution["heavy_tail_sigma"],
        source,
        minimum=0.0,
    )

    gate = _config_section(config, "precision_gate", source)
    for name in ("baseline_fp_ppl", "baseline_naive_w8a8_ppl"):
        _check_number(f"precision_gate.{name}", gate[name], source, minimum=0.0)
    for name in ("green_delta_ppl", "yellow_delta_ppl"):
        _check_number(f"precision_gate.{name}", gate[name], source, minimum=0.0)
    if gate["yellow_delta_ppl"] < gate["green_delta_ppl"]:
        raise QuantConfigError(
            f"{source}.precision_gate.yellow_delta_ppl 不能小于 green_delta_ppl"
        )
    _check_number(
        "precision_gate.min_recovered_fraction",
        gate["min_recovered_fraction"],
        source,
        minimum=0.0,
        maximum=1.0,
    )


def load_benchmark_config(path: Path | str = STAGE3_CONFIG_PATH) -> dict:
    """读取 Stage 3 benchmark 配置并在启动任何昂贵工作前校验完整 schema。"""
    path = Path(path)
    payload = load_json_object(path, QuantConfigError)
    check_exact_keys(payload, _CONFIG_KEYS, QuantConfigError, str(path))
    _validate_benchmark_config(payload, str(path))
    return payload


@dataclass(frozen=True, slots=True)
class OperatorAttributionConfig:
    """Dependency-aware operator attribution 的完整运行矩阵。"""

    schema_version: int
    model: Path
    seed: int
    warmup: int
    repeats: int
    prefill_tokens: tuple[int, ...]
    decode_batches: tuple[int, ...]
    decode_contexts: tuple[int, ...]
    baseline_labels: tuple[str, ...]
    execution_modes: tuple[str, ...]

    def to_json(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "model": str(self.model),
            "seed": self.seed,
            "warmup": self.warmup,
            "repeats": self.repeats,
            "prefill_tokens": list(self.prefill_tokens),
            "decode_batches": list(self.decode_batches),
            "decode_contexts": list(self.decode_contexts),
            "baseline_labels": list(self.baseline_labels),
            "execution_modes": list(self.execution_modes),
        }


def load_operator_attribution_config(
    path: Path | str = OPERATOR_ATTRIBUTION_CONFIG_PATH,
    *,
    require_model: bool = True,
) -> OperatorAttributionConfig:
    """读取独立 P0 配置，未知字段与不存在的 checkpoint 均立即失败。

    Args:
        path: 配置文件路径。
        require_model: 是否要求 `model` 指向已存在的目录。真实运行路径必须保持
            True——缺 checkpoint 要在跑任何昂贵工作前就炸。只有两种场景可以传
            False：调用方随后会用 `--model` 覆盖掉这个字段；或调用方只校验
            schema 本身（无 GPU、无权重的 CPU-only CI）。传 False 不会放宽任何
            其他校验，也不会让缺失的 checkpoint 在后续加载时被静默跳过。
    """
    path = Path(path)
    source = str(path)
    payload = load_json_object(path, QuantConfigError)
    check_exact_keys(payload, _OPERATOR_ATTRIBUTION_KEYS, QuantConfigError, source)
    if payload["schema_version"] != 1:
        raise QuantConfigError(
            f"{source}.schema_version 期望 1，实际是 {payload['schema_version']!r}"
        )
    check_nonempty_string(f"{source}.model", payload["model"], QuantConfigError)
    model = Path(os.path.expanduser(payload["model"])).resolve()
    if require_model and not model.is_dir():
        raise QuantConfigError(f"{source}.model 路径不存在: {model}")
    check_integer(f"{source}.seed", payload["seed"], QuantConfigError)
    check_integer(f"{source}.warmup", payload["warmup"], QuantConfigError, minimum=0)
    check_integer(f"{source}.repeats", payload["repeats"], QuantConfigError, minimum=1)
    for name in ("prefill_tokens", "decode_batches", "decode_contexts"):
        _check_positive_int_list(payload[name], name, source)
    baseline_labels = _check_supported_string_list(
        payload["baseline_labels"],
        "baseline_labels",
        source,
        _OPERATOR_BASELINE_LABELS,
    )
    execution_modes = _check_supported_string_list(
        payload["execution_modes"],
        "execution_modes",
        source,
        _OPERATOR_EXECUTION_MODES,
    )
    return OperatorAttributionConfig(
        schema_version=payload["schema_version"],
        model=model,
        seed=payload["seed"],
        warmup=payload["warmup"],
        repeats=payload["repeats"],
        prefill_tokens=tuple(payload["prefill_tokens"]),
        decode_batches=tuple(payload["decode_batches"]),
        decode_contexts=tuple(payload["decode_contexts"]),
        baseline_labels=baseline_labels,
        execution_modes=execution_modes,
    )


def _check_supported_string_list(
    value: Any,
    name: str,
    source: str,
    supported: frozenset[str],
) -> tuple[str, ...]:
    values = _config_list(value, name, source)
    _check_unique(values, name, source)
    for index, item in enumerate(values):
        check_nonempty_string(f"{source}.{name}[{index}]", item, QuantConfigError)
    unknown = [item for item in values if item not in supported]
    if unknown:
        raise QuantConfigError(
            f"{source}.{name} 出现不支持的值 {unknown!r}；支持集为 {sorted(supported)!r}"
        )
    return tuple(values)


@dataclass(frozen=True, slots=True)
class MixedBatchTraceConfig:
    """Mixed-batch 公平性 trace 的完整扫描配置。

    `decode_stream` 与 `injections` 保持 mapping 形态原样透传给
    `benchmarks.mixed_batch_trace.build_workload`：字段全部在加载期校验过，再包一层
    dataclass 只是把同一组键抄第二遍。
    """

    schema_version: int
    model: Path
    seed: int
    max_num_seqs: int
    # 显式钉住而不是继承 Config 默认：块大小决定 chunked prefill 的对齐粒度和
    # 融合注意力核能否启用，跟着引擎默认漂移会让不同时期跑的两张表不可比。
    kvcache_block_size: int
    gpu_memory_utilization: float
    warmup_runs: int
    repeats: int
    budgets: tuple[int, ...]
    kv_variants: tuple[str, ...]
    execution_modes: tuple[str, ...]
    decode_stream: Mapping[str, int]
    injections: tuple[Mapping[str, int], ...]

    def to_json(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "model": str(self.model),
            "seed": self.seed,
            "max_num_seqs": self.max_num_seqs,
            "kvcache_block_size": self.kvcache_block_size,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "warmup_runs": self.warmup_runs,
            "repeats": self.repeats,
            "budgets": list(self.budgets),
            "kv_variants": list(self.kv_variants),
            "execution_modes": list(self.execution_modes),
            "decode_stream": dict(self.decode_stream),
            "injections": [dict(item) for item in self.injections],
        }


def load_mixed_batch_trace_config(
    path: Path | str = MIXED_BATCH_TRACE_CONFIG_PATH,
    *,
    require_model: bool = True,
) -> MixedBatchTraceConfig:
    """读取 mixed-batch trace 配置；未知字段与不存在的 checkpoint 立即失败。

    Args:
        path: 配置文件路径。
        require_model: 是否要求 `model` 指向已存在的目录。真实运行必须保持 True；
            只有调用方随后会用 `--model` 覆盖，或只校验 schema 本身（CPU-only CI）
            时才允许传 False。传 False 不放宽任何其他校验。
    """
    path = Path(path)
    source = str(path)
    payload = load_json_object(path, QuantConfigError)
    check_exact_keys(payload, _MIXED_BATCH_TRACE_KEYS, QuantConfigError, source)
    if payload["schema_version"] != 1:
        raise QuantConfigError(
            f"{source}.schema_version 期望 1，实际是 {payload['schema_version']!r}"
        )
    check_nonempty_string(f"{source}.model", payload["model"], QuantConfigError)
    model = Path(os.path.expanduser(payload["model"])).resolve()
    if require_model and not model.is_dir():
        raise QuantConfigError(f"{source}.model 路径不存在: {model}")
    check_integer(f"{source}.seed", payload["seed"], QuantConfigError)
    check_integer(
        f"{source}.max_num_seqs", payload["max_num_seqs"], QuantConfigError, minimum=1
    )
    block_size = payload["kvcache_block_size"]
    check_integer(
        f"{source}.kvcache_block_size", block_size, QuantConfigError, minimum=16
    )
    # 与 Config.__post_init__ 同一条约束：2 的幂。这里提前拒绝，省得跑到子进程
    # 起引擎时才炸，把一整格记成 engine_failed。
    if block_size & (block_size - 1):
        raise QuantConfigError(
            f"{source}.kvcache_block_size 必须是 2 的幂，实际是 {block_size!r}"
        )
    _check_number(
        "gpu_memory_utilization",
        payload["gpu_memory_utilization"],
        source,
        minimum=0.1,
        maximum=1.0,
    )
    check_integer(
        f"{source}.warmup_runs", payload["warmup_runs"], QuantConfigError, minimum=0
    )
    check_integer(f"{source}.repeats", payload["repeats"], QuantConfigError, minimum=1)
    _check_positive_int_list(payload["budgets"], "budgets", source)
    kv_variants = _check_supported_string_list(
        payload["kv_variants"], "kv_variants", source, _MIXED_BATCH_KV_VARIANTS
    )
    execution_modes = _check_supported_string_list(
        payload["execution_modes"],
        "execution_modes",
        source,
        _OPERATOR_EXECUTION_MODES,
    )

    stream = payload["decode_stream"]
    if not isinstance(stream, Mapping):
        raise QuantConfigError(f"{source}.decode_stream 必须是 object")
    check_exact_keys(
        stream, _MIXED_BATCH_STREAM_KEYS, QuantConfigError, f"{source}.decode_stream"
    )
    for name in _MIXED_BATCH_STREAM_KEYS:
        check_integer(
            f"{source}.decode_stream.{name}", stream[name], QuantConfigError, minimum=1
        )
    if stream["total_requests"] < stream["concurrency"]:
        raise QuantConfigError(
            f"{source}.decode_stream.total_requests 不能小于 concurrency"
            f"（{stream['total_requests']} < {stream['concurrency']}）"
        )

    # at_step 不要求互不相同：同一步同时插入两条长 prompt 恰好触发调度器
    # 「只允许本步首个 prefill seq 分块」那条规则，是要能表达的公平性场景。
    # 同步注入的先后由配置书写顺序定（build_workload 用稳定排序）。
    injections = _config_list(payload["injections"], "injections", source)
    for index, injection in enumerate(injections):
        item_source = f"{source}.injections[{index}]"
        if not isinstance(injection, Mapping):
            raise QuantConfigError(f"{item_source} 必须是 object")
        check_exact_keys(
            injection, _MIXED_BATCH_INJECTION_KEYS, QuantConfigError, item_source
        )
        # at_step 允许为 0：注入与背景流同步起跑是合法（也最严苛）的对照。
        check_integer(f"{item_source}.at_step", injection["at_step"], QuantConfigError,
                      minimum=0)
        for name in ("prompt_tokens", "output_tokens"):
            check_integer(
                f"{item_source}.{name}", injection[name], QuantConfigError, minimum=1
            )

    return MixedBatchTraceConfig(
        schema_version=payload["schema_version"],
        model=model,
        seed=payload["seed"],
        max_num_seqs=payload["max_num_seqs"],
        kvcache_block_size=block_size,
        gpu_memory_utilization=payload["gpu_memory_utilization"],
        warmup_runs=payload["warmup_runs"],
        repeats=payload["repeats"],
        budgets=tuple(payload["budgets"]),
        kv_variants=kv_variants,
        execution_modes=execution_modes,
        decode_stream=dict(stream),
        injections=tuple(dict(item) for item in injections),
    )


def write_attribution_rows(
    path: Path | str,
    rows: Iterable[AttributionRow],
) -> None:
    """校验 row 类型后复用公共原子 JSONL writer 一次性落盘。"""
    serialized = []
    for index, row in enumerate(rows):
        if not isinstance(row, AttributionRow):
            raise QuantConfigError(
                f"operator attribution rows[{index}] 必须是 AttributionRow，"
                f"实际是 {type(row).__name__}"
            )
        serialized.append(asdict(row))
    write_jsonl_atomic(path, serialized)


def config_fingerprint(config: Mapping[str, Any]) -> str:
    """配置本身的指纹：改了矩阵或 seed 就换指纹，结果表因此不会被悄悄混算。"""
    return sha256(
        canonical_json_text(dict(config), indent=None).encode("utf-8")
    ).hexdigest()


# --- 环境采集 -----------------------------------------------------------------


def _run_capture(args: list[str]) -> str:
    """跑一条只读命令并返回首行输出；失败一律返回空串（缺项由 is_official 处理）。"""
    try:
        proc = subprocess.run(
            args, capture_output=True, text=True, timeout=20, cwd=_REPO_ROOT
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    if proc.returncode != 0:
        return ""
    return proc.stdout.strip().splitlines()[0].strip() if proc.stdout.strip() else ""


def _git_state() -> tuple[str, tuple[str, ...]]:
    revision = _run_capture(["git", "rev-parse", "HEAD"])
    try:
        proc = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=20,
            cwd=_REPO_ROOT,
        )
        dirty = tuple(
            sorted(line[3:] for line in proc.stdout.splitlines() if line.strip())
        )
    except (OSError, subprocess.SubprocessError):
        dirty = ()
    return revision, dirty


def _torch_environment() -> dict[str, str]:
    """GPU/驱动/框架版本。没有 CUDA 时留空，让结果自动降级为非正式。"""
    try:
        import torch
    except ImportError:
        return {
            "gpu_name": "",
            "driver_version": "",
            "torch_version": "",
            "triton_version": "",
            "cuda_version": "",
        }
    try:
        import triton

        triton_version = getattr(triton, "__version__", "")
    except ImportError:
        triton_version = ""
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
    driver = (
        _run_capture(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
        )
        if gpu_name
        else ""
    )
    return {
        "gpu_name": gpu_name,
        "driver_version": driver,
        "torch_version": torch.__version__,
        "triton_version": triton_version,
        "cuda_version": torch.version.cuda or "",
    }


# --- RunManifest --------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RunManifest:
    """一次 benchmark 运行的可复现描述。

    `benchmark_config` 直接存整份配置字典：矩阵、warmup、门限都在里面，事后不必再
    去翻当时的配置文件版本。frozen 只保证字段不被重绑定，嵌套字典的可变性在这里
    不构成风险（manifest 构造后即写盘）。
    """

    git_revision: str
    git_dirty_files: tuple[str, ...]
    artifact_path: str | None
    artifact_triple: tuple[str, str, str] | None
    gpu_name: str
    driver_version: str
    torch_version: str
    triton_version: str
    cuda_version: str
    seed: int | None
    dataset_fingerprint: str
    warmup: int
    repeats: int
    command: tuple[str, ...]
    created_at: str
    benchmark_config: dict
    config_fingerprint: str

    def __post_init__(self) -> None:
        """把“缺失”和“格式错误”分开：前者可落为探索结果，后者直接拒绝。"""
        for name in (
            "git_revision",
            "gpu_name",
            "driver_version",
            "torch_version",
            "triton_version",
            "cuda_version",
            "dataset_fingerprint",
        ):
            value = getattr(self, name)
            if not isinstance(value, str):
                raise QuantConfigError(f"{name} 必须是字符串，实际是 {value!r}")
            if value:
                check_nonempty_string(name, value, QuantConfigError)

        if self.git_revision:
            if (
                len(self.git_revision) < 7
                or len(self.git_revision) > 64
                or self.git_revision != self.git_revision.lower()
                or any(c not in "0123456789abcdef" for c in self.git_revision)
            ):
                raise QuantConfigError(
                    f"git_revision 必须是 7~64 位小写 git object id，实际是 {self.git_revision!r}"
                )
        if self.dataset_fingerprint:
            check_sha256_hex(
                "dataset_fingerprint", self.dataset_fingerprint, QuantConfigError
            )
        check_sha256_hex(
            "config_fingerprint", self.config_fingerprint, QuantConfigError
        )

        if self.seed is not None:
            check_integer("seed", self.seed, QuantConfigError)
        check_integer("warmup", self.warmup, QuantConfigError, minimum=0)
        check_integer("repeats", self.repeats, QuantConfigError, minimum=0)
        check_iso8601_timestamp("created_at", self.created_at, QuantConfigError)

        if not isinstance(self.git_dirty_files, (list, tuple)):
            raise QuantConfigError(
                f"git_dirty_files 必须是字符串数组，实际是 {self.git_dirty_files!r}"
            )
        dirty_files = tuple(self.git_dirty_files)
        for index, name in enumerate(dirty_files):
            check_nonempty_string(f"git_dirty_files[{index}]", name, QuantConfigError)
        object.__setattr__(self, "git_dirty_files", dirty_files)

        if not isinstance(self.command, (list, tuple)):
            raise QuantConfigError(f"command 必须是字符串数组，实际是 {self.command!r}")
        command = tuple(self.command)
        for index, arg in enumerate(command):
            check_nonempty_string(f"command[{index}]", arg, QuantConfigError)
        object.__setattr__(self, "command", command)

        if self.artifact_path is not None:
            check_nonempty_string("artifact_path", self.artifact_path, QuantConfigError)
        if (self.artifact_path is None) != (self.artifact_triple is None):
            raise QuantConfigError(
                "artifact_path 与 artifact_triple 必须同时存在或同时为空"
            )
        if self.artifact_triple is not None:
            if not isinstance(self.artifact_triple, (list, tuple)):
                raise QuantConfigError(
                    f"artifact_triple 必须是三元素数组，实际是 {self.artifact_triple!r}"
                )
            triple = tuple(self.artifact_triple)
            if len(triple) != 3:
                raise QuantConfigError(
                    f"artifact_triple 必须正好包含三项，实际是 {triple!r}"
                )
            for index, value in enumerate(triple):
                check_nonempty_string(
                    f"artifact_triple[{index}]", value, QuantConfigError
                )
            object.__setattr__(self, "artifact_triple", triple)

        if not isinstance(self.benchmark_config, Mapping):
            raise QuantConfigError(
                f"benchmark_config 必须是 object，实际是 {type(self.benchmark_config).__name__}"
            )
        normalized_config = dict(self.benchmark_config)
        actual_fingerprint = config_fingerprint(normalized_config)
        if self.config_fingerprint != actual_fingerprint:
            raise QuantConfigError(
                "config_fingerprint 与 benchmark_config 内容不符："
                f"期望 {actual_fingerprint}，实际 {self.config_fingerprint}"
            )
        object.__setattr__(self, "benchmark_config", normalized_config)

    def missing_for_official(self) -> tuple[str, ...]:
        """列出缺失到足以让本次运行不能进正式结论表的字段。

        工作区脏不在其列：benchmark 开发与运行期间脏是常态而非异常。
        """
        missing = []
        for name in _OFFICIAL_REQUIRED:
            value = getattr(self, name)
            if value is None or value == "" or value == ():
                missing.append(name)
        return tuple(missing)

    @property
    def is_official(self) -> bool:
        return not self.missing_for_official()

    def to_json(self) -> dict:
        payload = {f.name: getattr(self, f.name) for f in fields(self)}
        payload["git_dirty_files"] = list(self.git_dirty_files)
        payload["command"] = list(self.command)
        payload["artifact_triple"] = (
            list(self.artifact_triple) if self.artifact_triple else None
        )
        # official 是派生值，写进 JSON 是为了让读结果的人不必重算判定规则
        payload["official"] = self.is_official
        payload["missing_for_official"] = list(self.missing_for_official())
        return payload

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> "RunManifest":
        expected = {f.name for f in fields(cls)} | {"official", "missing_for_official"}
        check_exact_keys(payload, expected, QuantConfigError, "run manifest")
        kwargs = {f.name: payload[f.name] for f in fields(cls)}
        kwargs["git_dirty_files"] = tuple(kwargs["git_dirty_files"])
        kwargs["command"] = tuple(kwargs["command"])
        triple = kwargs["artifact_triple"]
        kwargs["artifact_triple"] = tuple(triple) if triple else None
        manifest = cls(**kwargs)
        if (
            type(payload["official"]) is not bool
            or payload["official"] != manifest.is_official
        ):
            raise QuantConfigError(
                f"run manifest 的 official 与字段推导结果不符："
                f"期望 {manifest.is_official}，实际 {payload['official']!r}"
            )
        reported_missing = payload["missing_for_official"]
        if (
            not isinstance(reported_missing, list)
            or tuple(reported_missing) != manifest.missing_for_official()
        ):
            raise QuantConfigError(
                "run manifest 的 missing_for_official 与字段推导结果不符："
                f"期望 {list(manifest.missing_for_official())!r}，实际 {reported_missing!r}"
            )
        return manifest


def build_run_manifest(
    config: Mapping[str, Any],
    artifact_path: Path | str | None = None,
    *,
    dataset_fingerprint: str = "",
    warmup: int | None = None,
    repeats: int | None = None,
) -> RunManifest:
    """采集当前环境 + 配置，构造 RunManifest。

    `dataset_fingerprint` 由调用方在真正读完数据后传入——它描述的是实际喂进模型的
    样本，不能从配置里推断。缺它时 manifest 会自动判为非正式结果。
    """
    revision, dirty = _git_state()
    env = _torch_environment()
    defaults = config.get("defaults", {})
    triple = None
    resolved_artifact = None
    if artifact_path is not None:
        resolved_artifact = str(Path(artifact_path).expanduser())
        manifest_path = Path(resolved_artifact) / ARTIFACT_MANIFEST_FILENAME
        if not manifest_path.is_file():
            raise QuantArtifactError(
                f"artifact 缺少 {ARTIFACT_MANIFEST_FILENAME}: {manifest_path}"
            )
        triple = load_artifact_manifest(manifest_path).version_triple
    return RunManifest(
        git_revision=revision,
        git_dirty_files=dirty,
        artifact_path=resolved_artifact,
        artifact_triple=triple,
        seed=config.get("seed"),
        dataset_fingerprint=dataset_fingerprint,
        warmup=warmup if warmup is not None else defaults.get("warmup", 0),
        repeats=repeats if repeats is not None else defaults.get("repeats", 0),
        command=tuple(sys.argv),
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        benchmark_config=dict(config),
        config_fingerprint=config_fingerprint(config),
        **env,
    )


def artifact_lineage(model_path: Path | str) -> dict[str, str | None]:
    """读一份权重目录的量化血缘标识（`config.json` 的 `quantization_config`）。

    一次 benchmark 同时跑多份权重时 `write_result_document(artifact_path=...)` 只能
    记一份产物身份，此时把本函数的结果写进 `config`，让每一行都说得清自己是哪条
    血缘——INT8（`int-quantized`）与 FP8（`float-quantized`）是两份不同产物，混读
    会让「FP8 相对 INT8 差多少」这类结论失去意义。

    Returns:
        `quant_method` / `format` / `version` 三项；原精度权重没有
        `quantization_config`，三项均为 None（不是错误，是"这就是原精度"）。
        文件缺失或不是合法 JSON 同样返回全 None——本函数只用于记录运行身份，
        执行路径的判定在 `Config.__post_init__` 与 `inspect_quant_artifact`，
        那里才是该报错的地方。
    """
    config_path = Path(os.path.expanduser(str(model_path))) / "config.json"
    try:
        with open(config_path, encoding="utf-8") as handle:
            quant = json.load(handle).get("quantization_config")
    except (OSError, json.JSONDecodeError, AttributeError):
        quant = None
    if not isinstance(quant, dict):
        return {"quant_method": None, "format": None, "version": None}
    return {
        "quant_method": quant.get("quant_method"),
        "format": quant.get("format"),
        "version": quant.get("version"),
    }


def resolve_model_path(config: Mapping[str, Any], key: str) -> Path:
    """把配置里的 `~` 模型路径展开成绝对路径。不存在时立刻报错，别等到加载一半。"""
    models = config["models"]
    if key not in models:
        raise QuantConfigError(
            f"benchmark 配置的 models 里没有 {key!r}，可用: {sorted(models)}"
        )
    path = Path(os.path.expanduser(models[key]))
    if not path.is_dir():
        raise QuantConfigError(f"模型路径不存在: {path}（models.{key}）")
    return path
