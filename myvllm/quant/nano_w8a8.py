"""`nano_w8a8_v1`：交付用的 W8A8 产物 schema，按 provenance 分段。

与旧的 `W8A8QuantConfig` 的根本区别是**它不再假装权重是本项目量化的**。职责边界固定为：

    平滑（激活统计 / smoothing scale / norm-linear fold）   本项目
    权重量化（GPTQ，INT8 weight + weight_scale）            llm-compressor
    激活量化（在线动态 per-token INT8）                      本项目

因此 schema 分成三段，每段显式记录 `producer`。这不是形式主义：产物出问题时，第一个
要回答的问题就是"是谁量化的、用什么算法、什么校准数据"，把它压进一个扁平的
`quant_method` 字符串就再也答不上来。

RTN 只保留为调试 oracle 与消融实验，不进入交付路径，因此不在本 schema 的取值集合里。

离线格式与运行时布局是两回事，中间必须隔一层 adapter（见 `importer.py`）：

    llm-compressor / compressed-tensors      离线，weight_scale 形如 [N, 1]
        ↓ import + normalize
    nano_w8a8_v1                             运行时，weight_scale 规范化为 fp32 [N]
        ↓ loader
    Triton INT8 kernel

隔这一层的理由与 llm-compressor 是否可靠无关：运行时不该依赖离线工具的 Python 包，
而且后续若需要权重转置/重排，改动应当只落在 adapter 里。
"""

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Mapping

from myvllm.quant.artifact import (
    QuantConfigError,
    _reporting_path,
    check_exact_keys,
    check_integer,
    check_nonempty_string,
    check_sha256_hex,
    load_json_object,
)

NANO_W8A8_FORMAT = "nano_w8a8_v1"
NANO_W8A8_CONFIG_FILENAME = "nano_w8a8_config.json"

# 运行时张量契约。离线侧写成什么样由 adapter 负责抹平。
RUNTIME_WEIGHT_DTYPE = "int8"
RUNTIME_WEIGHT_SCALE_DTYPE = "float32"
RUNTIME_ACT_SCALE_DTYPE = "float32"

_SMOOTH_PRODUCERS = frozenset({"ours", "llm-compressor", "none"})
_SMOOTH_OBSERVERS = frozenset({"per_channel_absmax"})
_WEIGHT_PRODUCERS = frozenset({"llm-compressor"})
_WEIGHT_ALGORITHMS = frozenset({"gptq"})
_WEIGHT_STRATEGIES = frozenset({"channel"})
_SOURCE_FORMATS = frozenset({"compressed-tensors"})
_ACT_PRODUCERS = frozenset({"nano-vllm"})
_ACT_STRATEGIES = frozenset({"dynamic_per_token"})


def _check_choice(name: str, value: Any, allowed: frozenset) -> None:
    if value not in allowed:
        raise QuantConfigError(
            f"{name} 取值必须属于 {sorted(allowed)}，实际是 {value!r}"
        )


def _check_bool(name: str, value: Any) -> None:
    if type(value) is not bool:
        raise QuantConfigError(f"{name} 必须是布尔值，实际是 {value!r}")


def _as_str_tuple(name: str, raw: Any) -> tuple[str, ...]:
    if not isinstance(raw, (list, tuple)):
        raise QuantConfigError(f"{name} 必须是字符串数组，实际是 {raw!r}")
    items = tuple(raw)
    for item in items:
        check_nonempty_string(f"{name} 的元素", item, QuantConfigError)
    duplicated = sorted({m for m in items if items.count(m) > 1})
    if duplicated:
        raise QuantConfigError(f"{name} 出现重复项: {', '.join(duplicated)}")
    return items


@dataclass(frozen=True, slots=True)
class SmoothQuantProvenance:
    """平滑段：谁做的、用什么 alpha、有没有真的折进权重、校准数据是哪一份。"""

    producer: str
    alpha: float
    folded: bool
    calibration_fingerprint: str
    observer: str = "per_channel_absmax"

    def __post_init__(self) -> None:
        _check_choice("smoothquant.producer", self.producer, _SMOOTH_PRODUCERS)
        _check_choice("smoothquant.observer", self.observer, _SMOOTH_OBSERVERS)
        _check_bool("smoothquant.folded", self.folded)
        if not isinstance(self.alpha, (int, float)) or isinstance(self.alpha, bool):
            raise QuantConfigError(f"smoothquant.alpha 必须是数值，实际是 {self.alpha!r}")
        if not 0.0 <= float(self.alpha) <= 1.0:
            raise QuantConfigError(f"smoothquant.alpha 必须落在 [0, 1]，实际是 {self.alpha!r}")
        # producer=none 表示没做平滑，这时不该有校准指纹可言
        if self.producer == "none":
            if self.folded or self.calibration_fingerprint:
                raise QuantConfigError(
                    "smoothquant.producer=none 时不得声明 folded 或 calibration_fingerprint"
                )
        else:
            check_sha256_hex(
                "smoothquant.calibration_fingerprint",
                self.calibration_fingerprint,
                QuantConfigError,
            )

    def to_json(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}


@dataclass(frozen=True, slots=True)
class WeightQuantProvenance:
    """权重段：一律由 llm-compressor 的 GPTQ 产出，本项目不实现正式权重量化算法。"""

    producer: str = "llm-compressor"
    algorithm: str = "gptq"
    bits: int = 8
    symmetric: bool = True
    strategy: str = "channel"
    ignored_modules: tuple[str, ...] = ("lm_head",)
    source_format: str = "compressed-tensors"

    def __post_init__(self) -> None:
        _check_choice("weight_quantization.producer", self.producer, _WEIGHT_PRODUCERS)
        _check_choice("weight_quantization.algorithm", self.algorithm, _WEIGHT_ALGORITHMS)
        _check_choice("weight_quantization.strategy", self.strategy, _WEIGHT_STRATEGIES)
        _check_choice("weight_quantization.source_format", self.source_format, _SOURCE_FORMATS)
        _check_bool("weight_quantization.symmetric", self.symmetric)
        check_integer("weight_quantization.bits", self.bits, QuantConfigError, minimum=8)
        if self.bits != 8:
            raise QuantConfigError(f"v1 只支持 8bit 权重，实际是 {self.bits}")
        if not self.symmetric:
            # 非对称需要 epilogue 用预计算的 weight_sum 修正零点，v1 的 kernel 没有这条路径
            raise QuantConfigError("v1 只支持对称权重量化")
        object.__setattr__(
            self,
            "ignored_modules",
            _as_str_tuple("weight_quantization.ignored_modules", self.ignored_modules),
        )

    def to_json(self) -> dict:
        payload = {f.name: getattr(self, f.name) for f in fields(self)}
        payload["ignored_modules"] = list(self.ignored_modules)
        return payload


@dataclass(frozen=True, slots=True)
class ActivationQuantSpec:
    """激活段：本项目自研的在线动态 per-token INT8，scale 不落盘、每次 forward 现算。"""

    producer: str = "nano-vllm"
    bits: int = 8
    strategy: str = "dynamic_per_token"
    symmetric: bool = True
    quant_min: int = -127
    quant_max: int = 127
    scale_dtype: str = RUNTIME_ACT_SCALE_DTYPE

    def __post_init__(self) -> None:
        _check_choice("activation_quantization.producer", self.producer, _ACT_PRODUCERS)
        _check_choice("activation_quantization.strategy", self.strategy, _ACT_STRATEGIES)
        _check_bool("activation_quantization.symmetric", self.symmetric)
        check_integer("activation_quantization.bits", self.bits, QuantConfigError, minimum=8)
        for name in ("quant_min", "quant_max"):
            check_integer(f"activation_quantization.{name}", getattr(self, name), QuantConfigError)
        if self.quant_min != -127 or self.quant_max != 127:
            # 与 Task 2 的 kernel 对称区间一致；-128 不在取值集内，避免与权重侧口径混淆
            raise QuantConfigError(
                f"v1 的激活区间固定为 [-127, 127]，实际是 [{self.quant_min}, {self.quant_max}]"
            )
        if self.scale_dtype != RUNTIME_ACT_SCALE_DTYPE:
            raise QuantConfigError(
                f"激活 scale 必须是 {RUNTIME_ACT_SCALE_DTYPE}，实际是 {self.scale_dtype!r}"
            )

    def to_json(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}


@dataclass(frozen=True, slots=True)
class NanoW8A8Config:
    """`nano_w8a8_config.json` 的顶层结构。"""

    smoothquant: SmoothQuantProvenance
    weight_quantization: WeightQuantProvenance
    activation_quantization: ActivationQuantSpec
    format_version: str = NANO_W8A8_FORMAT

    def __post_init__(self) -> None:
        if self.format_version != NANO_W8A8_FORMAT:
            raise QuantConfigError(
                f"format_version 期望 {NANO_W8A8_FORMAT!r}，实际是 {self.format_version!r}"
            )
        for name, expected in (
            ("smoothquant", SmoothQuantProvenance),
            ("weight_quantization", WeightQuantProvenance),
            ("activation_quantization", ActivationQuantSpec),
        ):
            if not isinstance(getattr(self, name), expected):
                raise QuantConfigError(f"{name} 必须是 {expected.__name__}")

    def to_json(self) -> dict:
        return {
            "format_version": self.format_version,
            "smoothquant": self.smoothquant.to_json(),
            "weight_quantization": self.weight_quantization.to_json(),
            "activation_quantization": self.activation_quantization.to_json(),
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, Any],
                  source: str = NANO_W8A8_CONFIG_FILENAME) -> "NanoW8A8Config":
        check_exact_keys(
            payload,
            {"format_version", "smoothquant", "weight_quantization", "activation_quantization"},
            QuantConfigError,
            source,
        )
        if payload["format_version"] != NANO_W8A8_FORMAT:
            raise QuantConfigError(
                f"{source} 的 format_version 期望 {NANO_W8A8_FORMAT!r}，"
                f"实际是 {payload['format_version']!r}"
            )
        sections = {
            "smoothquant": SmoothQuantProvenance,
            "weight_quantization": WeightQuantProvenance,
            "activation_quantization": ActivationQuantSpec,
        }
        built = {}
        for name, klass in sections.items():
            raw = payload[name]
            if not isinstance(raw, Mapping):
                raise QuantConfigError(f"{source}.{name} 必须是 object，实际是 {raw!r}")
            check_exact_keys(
                raw, {f.name for f in fields(klass)}, QuantConfigError, f"{source}.{name}"
            )
            built[name] = klass(**raw)
        return cls(format_version=payload["format_version"], **built)


def load_nano_w8a8_config(path: Path | str) -> NanoW8A8Config:
    path = Path(path)
    with _reporting_path(path, QuantConfigError):
        return NanoW8A8Config.from_json(
            load_json_object(path, QuantConfigError), source=str(path)
        )
