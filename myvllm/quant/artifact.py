"""W8A8 量化产物的 schema、校验与规范化 JSON 写入。

只依赖标准库：不 import torch、不 import safetensors、不碰 CUDA。量化产物的协议层
必须能在没有显卡的机器上被完整验证，也必须能在 loader/导出脚本之外被独立复用。

设计取舍（与 `docs/superpowers/specs/2026-07-21-stage3-w8a8-activation-design.md` §5.3 一致）：

* v0.1 的每个枚举字段只有唯一合法取值。宁可拒绝也不猜测：未知取值、未知字段、
  未知 format_version 一律 fail-fast，异常里带上期望值与实际值。
* 权重 scale 是 fp16、激活 scale 是 fp32，两者用两个字段分别声明。合成一个含糊的
  `scale_dtype` 会让"改了 A scale 精度"这类变更在产物里无迹可寻。
* `artifact_manifest.json` 不把自己写进 `files`：那会构成自引用哈希，永远算不出稳定值。

版本号语义：`MAJOR.MINOR.PATCH`。MAJOR 不同 = 不兼容；MINOR 更高 = 存在本 loader
不认识的新能力（例如后续可能加入的 rotation），同样必须拒绝而不是忽略。
"""

import hashlib
import json
import math
import os
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, fields
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping

# --- 常量：v0.1 支持集 ---------------------------------------------------------

FORMAT_VERSION = "0.1.0"
# 本 loader 能理解的最高 (major, minor)。新增能力必须提升 minor 并同步这里。
SUPPORTED_FORMAT = (0, 1)

QUANT_METHOD = "int8_w8a8"
WEIGHT_GRANULARITY = "per_channel"
ACT_GRANULARITY = "per_token"
PACK_FORMAT = "row_major_int8"
WEIGHT_SCALE_DTYPE = "float16"
ACTIVATION_SCALE_DTYPE = "float32"

# producer fusion 能力白名单。artifact 只能声明 runtime 真的实现了的融合入口。
PRODUCER_FUSION_KINDS = ("rmsnorm_qkv", "rmsnorm_gate_up", "silu_mul_down")

QUANT_CONFIG_FILENAME = "quant_config.json"
ARTIFACT_MANIFEST_FILENAME = "artifact_manifest.json"
CALIBRATION_MANIFEST_FILENAME = "calibration_manifest.json"

_SHA256_HEX_LEN = 64


class QuantConfigError(ValueError):
    """量化配置/协议 JSON 不合法：字段缺失、取值超出支持集、非有限浮点等。"""


class QuantArtifactError(RuntimeError):
    """量化产物本身有问题：manifest 结构错、文件缺失、size/hash 对不上等。"""


# --- 规范化 JSON ---------------------------------------------------------------


def _ensure_finite(value: Any, pointer: str = "") -> None:
    """递归拒绝 NaN/Inf，并在异常里给出出错位置的路径。

    NaN/Inf 是 Python json 的扩展语法，写进结果文件后别的工具读不了；更重要的是它
    几乎总意味着上游的测量或数值计算已经坏了，静默落盘等于把故障埋进事实源。
    """
    if isinstance(value, bool):
        return
    if isinstance(value, float) and not math.isfinite(value):
        raise QuantConfigError(f"{pointer or '<root>'} 处出现非有限浮点数 {value!r}")
    if isinstance(value, Mapping):
        for key, item in value.items():
            _ensure_finite(item, f"{pointer}.{key}" if pointer else str(key))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _ensure_finite(item, f"{pointer}[{index}]")


def canonical_json_text(value: Any, *, indent: int | None = 2) -> str:
    """规范化 JSON 文本：UTF-8、key 排序、有限浮点、末尾换行。

    字节稳定是硬要求——manifest 的 hash、结果文件的 diff 都建立在"同一内容必然产出
    同一字节"之上。`indent=None` 用于 JSONL 的单行紧凑形式。
    """
    _ensure_finite(value)
    separators = (",", ": ") if indent is not None else (",", ":")
    text = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
        indent=indent,
        separators=separators,
    )
    return text + "\n"


def _write_bytes_atomic(path: Path, payload: bytes) -> None:
    """同目录临时文件 + fsync + rename：中途失败不留半个文件，也不留临时残渣。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def dump_canonical_json(value: Any, path: Path | str) -> None:
    """把 value 以规范化 JSON 原子写入 path。内容非法时不产生任何文件改动。"""
    payload = canonical_json_text(value).encode("utf-8")
    _write_bytes_atomic(Path(path), payload)


def dump_canonical_jsonl(rows: Iterable[Mapping[str, Any]], path: Path | str) -> None:
    """把若干条记录以每行一条紧凑规范化 JSON 原子写入 path。

    先在内存里序列化完整份内容再落盘：任何一行含 NaN/Inf 都在写文件之前中止，
    结果事实源要么完整正确、要么根本不存在，不留半份。
    """
    payload = "".join(canonical_json_text(dict(row), indent=None) for row in rows)
    _write_bytes_atomic(Path(path), payload.encode("utf-8"))


def sha256_file(path: Path | str, chunk_bytes: int = 8 << 20) -> str:
    """分块计算文件 sha256（小写 hex）。分块是为了不把 GB 级 safetensors 读进内存。"""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def _reporting_path(path: Path, error: type[Exception]):
    """把校验异常补上文件路径再抛出。

    dataclass 的 `__post_init__` 只看得见字段，看不见自己是从哪个文件读出来的；
    而多 artifact 并存时"哪份产物错了"恰恰是最先要回答的问题。
    """
    try:
        yield
    except error as exc:
        message = str(exc)
        if str(path) in message:
            raise
        raise error(f"{path}: {message}") from exc


def load_json_object(
    path: Path | str, error: type[Exception] = QuantConfigError
) -> dict:
    """读取一个顶层为 object 的 JSON 文件；读不了/不是 object 都抛指定错误类型。"""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise error(f"无法读取 {path}: {exc}") from exc
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise error(f"{path} 不是合法 JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise error(f"{path} 顶层必须是 object，实际是 {type(payload).__name__}")
    return payload


# --- 通用校验助手 --------------------------------------------------------------


def _parse_format_version(raw: Any, error: type[Exception]) -> tuple[int, int, int]:
    if not isinstance(raw, str):
        raise error(f"format_version 必须是字符串，实际是 {raw!r}")
    parts = raw.split(".")
    if len(parts) != 3 or not all(p.isdigit() for p in parts):
        raise error(f"format_version 必须形如 MAJOR.MINOR.PATCH，实际是 {raw!r}")
    major, minor, patch = (int(p) for p in parts)
    if (major, minor) > SUPPORTED_FORMAT or major != SUPPORTED_FORMAT[0]:
        raise error(
            f"不支持的 format_version {raw!r}：本实现只支持 "
            f"{SUPPORTED_FORMAT[0]}.{SUPPORTED_FORMAT[1]}.x 及更低 minor"
        )
    return major, minor, patch


def check_exact_keys(
    payload: Mapping[str, Any],
    expected: Iterable[str],
    error: type[Exception],
    source: str,
) -> None:
    """要求 payload 的键集与 expected 完全一致：缺字段与未知字段都点名报错。"""
    expected_set = set(expected)
    missing = sorted(expected_set - payload.keys())
    unknown = sorted(payload.keys() - expected_set)
    if missing:
        raise error(f"{source} 缺少必填字段: {', '.join(missing)}")
    if unknown:
        # 未知字段意味着产物携带了本实现不认识的语义，忽略它就是静默降级
        raise error(f"{source} 出现未知字段: {', '.join(unknown)}")


def check_nonempty_string(name: str, value: Any, error: type[Exception]) -> None:
    """校验协议中的必填字符串；只含空白同样视为缺失。"""
    if not isinstance(value, str) or not value.strip():
        raise error(f"{name} 必须是非空字符串，实际是 {value!r}")


def check_sha256_hex(name: str, value: Any, error: type[Exception]) -> None:
    """校验规范化 SHA256：64 位小写十六进制，避免同一摘要出现多种文本形式。"""
    if (
        not isinstance(value, str)
        or len(value) != _SHA256_HEX_LEN
        or value != value.lower()
        or any(c not in "0123456789abcdef" for c in value)
    ):
        raise error(
            f"{name} 必须是 {_SHA256_HEX_LEN} 位小写 sha256 hex，实际是 {value!r}"
        )


def check_integer(
    name: str, value: Any, error: type[Exception], *, minimum: int | None = None
) -> None:
    """校验协议整数并显式排除 bool；Python 中 bool 是 int 的子类，不能只用 isinstance。"""
    if not isinstance(value, int) or isinstance(value, bool):
        raise error(f"{name} 必须是整数，实际是 {value!r}")
    if minimum is not None and value < minimum:
        raise error(f"{name} 必须不小于 {minimum}，实际是 {value!r}")


def check_iso8601_timestamp(name: str, value: Any, error: type[Exception]) -> None:
    """校验带时区的 ISO-8601 时间；无时区时间无法跨机器解释。"""
    check_nonempty_string(name, value, error)
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise error(f"{name} 必须是 ISO-8601 时间，实际是 {value!r}") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise error(f"{name} 必须包含时区，实际是 {value!r}")


def _check_literal(name: str, actual: Any, expected: Any) -> None:
    if actual != expected or type(actual) is not type(expected):
        raise QuantConfigError(f"{name} 期望 {expected!r}，实际是 {actual!r}")


def _as_module_tuple(name: str, raw: Any) -> tuple[str, ...]:
    if not isinstance(raw, (list, tuple)):
        raise QuantConfigError(f"{name} 必须是字符串列表，实际是 {raw!r}")
    items = tuple(raw)
    for item in items:
        if not isinstance(item, str) or not item:
            raise QuantConfigError(f"{name} 的元素必须是非空字符串，实际是 {item!r}")
    duplicated = sorted({m for m in items if items.count(m) > 1})
    if duplicated:
        raise QuantConfigError(f"{name} 出现重复模块: {', '.join(duplicated)}")
    return items


# --- W8A8QuantConfig -----------------------------------------------------------


@dataclass(frozen=True, slots=True)
class W8A8QuantConfig:
    """`quant_config.json`：nano-vllm 侧的 W8A8 完整 schema。

    列表字段固化为 tuple，避免调用方在 loader/dispatch 里就地改动一份共享配置。
    """

    ignored_modules: tuple[str, ...] = ()
    fallback_modules: tuple[str, ...] = ()
    producer_fusion: tuple[str, ...] = ()
    quant_method: str = QUANT_METHOD
    weight_granularity: str = WEIGHT_GRANULARITY
    act_granularity: str = ACT_GRANULARITY
    zero_point: bool = False
    pack_format: str = PACK_FORMAT
    weight_scale_dtype: str = WEIGHT_SCALE_DTYPE
    activation_scale_dtype: str = ACTIVATION_SCALE_DTYPE
    format_version: str = FORMAT_VERSION

    def __post_init__(self) -> None:
        _parse_format_version(self.format_version, QuantConfigError)
        _check_literal("quant_method", self.quant_method, QUANT_METHOD)
        _check_literal(
            "weight_granularity", self.weight_granularity, WEIGHT_GRANULARITY
        )
        _check_literal("act_granularity", self.act_granularity, ACT_GRANULARITY)
        _check_literal("pack_format", self.pack_format, PACK_FORMAT)
        _check_literal(
            "weight_scale_dtype", self.weight_scale_dtype, WEIGHT_SCALE_DTYPE
        )
        _check_literal(
            "activation_scale_dtype",
            self.activation_scale_dtype,
            ACTIVATION_SCALE_DTYPE,
        )
        # v0.1 只做对称量化：带零点会让 INT32 累加器需要额外的 weight_sum 修正项
        _check_literal("zero_point", self.zero_point, False)
        object.__setattr__(
            self,
            "ignored_modules",
            _as_module_tuple("ignored_modules", self.ignored_modules),
        )
        object.__setattr__(
            self,
            "fallback_modules",
            _as_module_tuple("fallback_modules", self.fallback_modules),
        )
        object.__setattr__(
            self,
            "producer_fusion",
            _as_module_tuple("producer_fusion", self.producer_fusion),
        )
        conflict = sorted(set(self.ignored_modules) & set(self.fallback_modules))
        if conflict:
            raise QuantConfigError(
                f"模块同时出现在 ignored_modules 与 fallback_modules，运行时无法判定路径: {', '.join(conflict)}"
            )
        unknown_fusion = sorted(set(self.producer_fusion) - set(PRODUCER_FUSION_KINDS))
        if unknown_fusion:
            raise QuantConfigError(
                f"producer_fusion 出现未实现的能力: {', '.join(unknown_fusion)}；"
                f"支持集为 {', '.join(PRODUCER_FUSION_KINDS)}"
            )

    def to_json(self) -> dict:
        return {
            "format_version": self.format_version,
            "quant_method": self.quant_method,
            "weight_granularity": self.weight_granularity,
            "act_granularity": self.act_granularity,
            "zero_point": self.zero_point,
            "pack_format": self.pack_format,
            "weight_scale_dtype": self.weight_scale_dtype,
            "activation_scale_dtype": self.activation_scale_dtype,
            "ignored_modules": list(self.ignored_modules),
            "fallback_modules": list(self.fallback_modules),
            "producer_fusion": list(self.producer_fusion),
        }

    @classmethod
    def from_json(
        cls, payload: Mapping[str, Any], source: str = QUANT_CONFIG_FILENAME
    ) -> "W8A8QuantConfig":
        if "format_version" not in payload:
            raise QuantConfigError(f"{source} 缺少必填字段: format_version")
        # 先验版本再验字段集：大版本不同的产物本来就允许有别的字段，
        # 先报"未知字段"会掩盖真正的原因
        _parse_format_version(payload["format_version"], QuantConfigError)
        check_exact_keys(
            payload, {f.name for f in fields(cls)}, QuantConfigError, source
        )
        return cls(**payload)


def load_quant_config(path: Path | str) -> W8A8QuantConfig:
    """读取并校验 `quant_config.json`。异常信息带文件路径，便于多 artifact 排查。"""
    path = Path(path)
    with _reporting_path(path, QuantConfigError):
        return W8A8QuantConfig.from_json(
            load_json_object(path, QuantConfigError), source=str(path)
        )


# --- CalibrationManifest -------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CalibrationManifest:
    """`calibration_manifest.json`：让一次校准可以被原样回放。

    只记录"重跑一遍需要什么"，不记录统计量本身——激活统计属于中间产物，体积大且
    与最终权重强相关，放进 artifact 会让产物无法被独立校验。
    """

    method: str
    alpha: float
    dataset_name: str
    dataset_fingerprint: str
    num_samples: int
    seq_len: int
    seed: int
    source_model: str
    source_revision: str
    created_at: str
    format_version: str = FORMAT_VERSION

    def __post_init__(self) -> None:
        _parse_format_version(self.format_version, QuantConfigError)
        for name in ("method", "dataset_name", "source_model", "source_revision"):
            check_nonempty_string(name, getattr(self, name), QuantConfigError)
        check_iso8601_timestamp("created_at", self.created_at, QuantConfigError)
        if not isinstance(self.alpha, (int, float)) or isinstance(self.alpha, bool):
            raise QuantConfigError(f"alpha 必须是数值，实际是 {self.alpha!r}")
        # alpha 是 SmoothQuant 的迁移强度：0 全给权重、1 全给激活，出界即公式无意义
        if not 0.0 <= float(self.alpha) <= 1.0:
            raise QuantConfigError(f"alpha 必须落在 [0, 1]，实际是 {self.alpha!r}")
        check_sha256_hex(
            "dataset_fingerprint", self.dataset_fingerprint, QuantConfigError
        )
        for name in ("num_samples", "seq_len"):
            check_integer(name, getattr(self, name), QuantConfigError, minimum=1)
        check_integer("seed", self.seed, QuantConfigError)

    def to_json(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_json(
        cls, payload: Mapping[str, Any], source: str = CALIBRATION_MANIFEST_FILENAME
    ) -> "CalibrationManifest":
        if "format_version" not in payload:
            raise QuantConfigError(f"{source} 缺少必填字段: format_version")
        _parse_format_version(payload["format_version"], QuantConfigError)
        check_exact_keys(
            payload, {f.name for f in fields(cls)}, QuantConfigError, source
        )
        return cls(**payload)


def load_calibration_manifest(path: Path | str) -> CalibrationManifest:
    path = Path(path)
    with _reporting_path(path, QuantConfigError):
        return CalibrationManifest.from_json(
            load_json_object(path, QuantConfigError), source=str(path)
        )


# --- ArtifactManifest ----------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ArtifactFile:
    """artifact 中一个受哈希保护的文件。name 是相对根目录的 POSIX 路径。"""

    name: str
    size_bytes: int
    sha256: str

    def __post_init__(self) -> None:
        check_nonempty_string("文件名", self.name, QuantArtifactError)
        pure = Path(self.name)
        if pure.is_absolute() or ".." in pure.parts or "\\" in self.name:
            raise QuantArtifactError(
                f"文件名必须是不逃逸 artifact 根目录的相对 POSIX 路径: {self.name!r}"
            )
        if (
            not isinstance(self.size_bytes, int)
            or isinstance(self.size_bytes, bool)
            or self.size_bytes < 0
        ):
            raise QuantArtifactError(
                f"{self.name} 的 size_bytes 必须是非负整数，实际是 {self.size_bytes!r}"
            )
        check_sha256_hex(f"{self.name} 的 sha256", self.sha256, QuantArtifactError)

    def to_json(self) -> dict:
        return {"name": self.name, "size_bytes": self.size_bytes, "sha256": self.sha256}

    @classmethod
    def from_json(cls, payload: Mapping[str, Any], source: str) -> "ArtifactFile":
        if not isinstance(payload, Mapping):
            raise QuantArtifactError(
                f"{source} 的 files 元素必须是 object，实际是 {payload!r}"
            )
        check_exact_keys(
            payload,
            {f.name for f in fields(cls)},
            QuantArtifactError,
            f"{source} 的 files 元素",
        )
        return cls(**payload)


@dataclass(frozen=True, slots=True)
class ArtifactManifest:
    """`artifact_manifest.json`：版本三元组 + 受哈希保护的文件清单。

    三元组 `model_version / quant_version / kernel_version` 缺一不可：回滚的最小单位
    是整组，只换权重而复用旧 kernel profile / 旧 graph 是明确禁止的做法。
    """

    model_version: str
    quant_version: str
    kernel_version: str
    source_model: str
    source_revision: str
    created_at: str
    files: tuple[ArtifactFile, ...]
    format_version: str = FORMAT_VERSION

    def __post_init__(self) -> None:
        _parse_format_version(self.format_version, QuantArtifactError)
        for name in (
            "model_version",
            "quant_version",
            "kernel_version",
            "source_model",
            "source_revision",
            "created_at",
        ):
            check_nonempty_string(name, getattr(self, name), QuantArtifactError)
        check_iso8601_timestamp("created_at", self.created_at, QuantArtifactError)
        files = tuple(self.files)
        if not files:
            raise QuantArtifactError(
                "files 不能为空：没有受保护文件的 manifest 没有意义"
            )
        object.__setattr__(self, "files", files)
        names = [f.name for f in files]
        duplicated = sorted({n for n in names if names.count(n) > 1})
        if duplicated:
            raise QuantArtifactError(f"files 出现重复条目: {', '.join(duplicated)}")
        if ARTIFACT_MANIFEST_FILENAME in names:
            raise QuantArtifactError(
                f"{ARTIFACT_MANIFEST_FILENAME} 不能出现在自己的 files 里：自引用哈希无法收敛"
            )

    @property
    def version_triple(self) -> tuple[str, str, str]:
        return (self.model_version, self.quant_version, self.kernel_version)

    def to_json(self) -> dict:
        payload = {f.name: getattr(self, f.name) for f in fields(self)}
        payload["files"] = [f.to_json() for f in self.files]
        return payload

    @classmethod
    def from_json(
        cls, payload: Mapping[str, Any], source: str = ARTIFACT_MANIFEST_FILENAME
    ) -> "ArtifactManifest":
        if "format_version" not in payload:
            raise QuantArtifactError(f"{source} 缺少必填字段: format_version")
        _parse_format_version(payload["format_version"], QuantArtifactError)
        check_exact_keys(
            payload, {f.name for f in fields(cls)}, QuantArtifactError, source
        )
        raw_files = payload["files"]
        if not isinstance(raw_files, (list, tuple)):
            raise QuantArtifactError(
                f"{source} 的 files 必须是数组，实际是 {raw_files!r}"
            )
        kwargs = dict(payload)
        kwargs["files"] = tuple(
            ArtifactFile.from_json(item, source) for item in raw_files
        )
        return cls(**kwargs)


def load_artifact_manifest(path: Path | str) -> ArtifactManifest:
    path = Path(path)
    with _reporting_path(path, QuantArtifactError):
        return ArtifactManifest.from_json(
            load_json_object(path, QuantArtifactError), source=str(path)
        )


def validate_artifact_files(root: Path | str, manifest: ArtifactManifest) -> None:
    """逐文件校验存在性、大小与 sha256；任一不符即抛出并点名具体文件。

    先比 size 再比 hash：GB 级 safetensors 上能省一次全量读取，且"大小都不对"比
    "hash 不对"更能直接指向下载截断/文件写错这类原因。
    """
    root = Path(root)
    for entry in manifest.files:
        path = root / entry.name
        if not path.is_file():
            raise QuantArtifactError(f"artifact 缺少文件: {path}")
        actual_size = path.stat().st_size
        if actual_size != entry.size_bytes:
            raise QuantArtifactError(
                f"{path} 的 size 不符：期望 {entry.size_bytes}，实际 {actual_size}"
            )
        actual_sha = sha256_file(path)
        if actual_sha != entry.sha256:
            raise QuantArtifactError(
                f"{path} 的 sha256 不符：期望 {entry.sha256}，实际 {actual_sha}"
            )


def build_artifact_files(
    root: Path | str, names: Iterable[str]
) -> tuple[ArtifactFile, ...]:
    """按给定顺序对 root 下的文件求 size/sha256，产出 manifest 的 files 段。"""
    root = Path(root)
    entries = []
    for name in names:
        path = root / name
        if not path.is_file():
            raise QuantArtifactError(f"待登记的文件不存在: {path}")
        entries.append(
            ArtifactFile(
                name=name, size_bytes=path.stat().st_size, sha256=sha256_file(path)
            )
        )
    return tuple(entries)
