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
import os
import subprocess
import sys
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any, Iterable, Mapping

from myvllm.quant.artifact import (
    ARTIFACT_MANIFEST_FILENAME,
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
)

_REPO_ROOT = Path(__file__).resolve().parent.parent

# 子进程结果协议：前缀式单行 JSON。带前缀而非裸 JSON，是为了让子进程的 stderr 诊断
# 与库的启动噪声可以自由输出而不污染结果解析。
RESULT_PREFIX = "RESULT_JSON "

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


# --- 配置指纹 -----------------------------------------------------------------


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

