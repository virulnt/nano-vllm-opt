"""适配 llm-compressor ``compressed-tensors`` 权重布局并严格预检产物。

只做无损布局变换，不重新量化。
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open

from myvllm.quant.artifact import (
    ARTIFACT_MANIFEST_FILENAME,
    QuantArtifactError,
    load_artifact_manifest,
    validate_artifact_files,
)
from myvllm.quant.scheme import (
    FORMAT_TO_EXECUTION_PLAN,
    TENSOR_DTYPE_TAG,
    ExecutionPlan,
    QuantScheme,
    UnsupportedQuantScheme,
    match_execution_plan,
    operand_scheme_from_raw,
)


@dataclass(frozen=True, slots=True)
class QuantArtifactMetadata:
    """模型构造前完成校验的 compressed-tensors 只读契约。"""

    path: str
    quant_method: str
    format: str
    quantization_status: str
    targets: tuple[str, ...]
    ignore: tuple[str, ...]
    producer_version: str
    quantized_modules: tuple[str, ...]
    tensor_names: tuple[str, ...]
    tensor_files: tuple[str, ...]
    # QuantScheme 匹配结果（"w8a8_int8" | "w8a8_fp8"）；下游 Config/linear.py 据此选路，
    # 不重新解析 config_groups。
    execution_plan: str


@dataclass(frozen=True, slots=True)
class _TensorHeader:
    dtype: str
    shape: tuple[int, ...]
    file: str


_FLOAT_DTYPES = frozenset({"BF16", "F16", "F32", "F64"})


def _require_equal(config: Mapping, path: str, expected) -> None:
    cursor = config
    for part in path.split("."):
        if not isinstance(cursor, Mapping) or part not in cursor:
            raise QuantArtifactError(f"quantization_config.{path} 缺失")
        cursor = cursor[part]
    if cursor != expected:
        raise QuantArtifactError(f"quantization_config.{path} 期望 {expected!r}，实际 {cursor!r}")


def _read_json_object(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise QuantArtifactError(f"无法读取 {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise QuantArtifactError(f"{path} 顶层必须是 JSON object")
    return value


def _require_mapping(config: Mapping, path: str) -> Mapping:
    cursor = config
    for part in path.split("."):
        if not isinstance(cursor, Mapping) or part not in cursor:
            raise QuantArtifactError(f"quantization_config.{path} 缺失")
        cursor = cursor[part]
    if not isinstance(cursor, Mapping):
        raise QuantArtifactError(f"quantization_config.{path} 必须是 object")
    return cursor


def _validate_quantization_config(
    config: Mapping,
) -> tuple[tuple[str, ...], tuple[str, ...], ExecutionPlan]:
    """两层校验：`format` 只判存储契约，量化语义交给 QuantScheme 匹配器。

    `format` 描述产物怎么编码（`int-quantized` / `float-quantized`），不能反推量化
    语义；`config_groups` 才是语义事实源。两者独立校验、再要求彼此一致，避免"以
    format 猜方案"这种不可靠的映射。
    """
    _require_equal(config, "quant_method", "compressed-tensors")
    _require_equal(config, "quantization_status", "compressed")
    ignore_raw = config.get("ignore")
    if (
        not isinstance(ignore_raw, list)
        or "lm_head" not in ignore_raw
        or not all(isinstance(name, str) for name in ignore_raw)
    ):
        raise QuantArtifactError("quantization_config.ignore 必须是包含 'lm_head' 的字符串列表")
    if ignore_raw != ["lm_head"]:
        qwen35_allowed = all(
            name == "lm_head"
            or name == "re:^mtp.*"
            or name.startswith("model.visual.")
            or (name.startswith("model.language_model.layers.") and ".linear_attn." in name)
            for name in ignore_raw
        )
        if not qwen35_allowed:
            raise QuantArtifactError(f"quantization_config.ignore 不受支持: {ignore_raw!r}")

    top_format = config.get("format")
    if top_format not in FORMAT_TO_EXECUTION_PLAN:
        raise QuantArtifactError(
            f"quantization_config.format 期望 {sorted(FORMAT_TO_EXECUTION_PLAN)!r}，实际 {top_format!r}"
        )

    groups = config.get("config_groups")
    if not isinstance(groups, Mapping) or len(groups) != 1:
        raise QuantArtifactError("quantization_config.config_groups 必须恰好包含一个全局组")
    group_name, group = next(iter(groups.items()))
    if not isinstance(group, Mapping):
        raise QuantArtifactError(f"quantization_config.config_groups.{group_name} 必须是 object")
    base = f"config_groups.{group_name}"
    _require_equal(config, f"{base}.format", top_format)
    _require_equal(config, f"{base}.targets", ["Linear"])

    weights_raw = _require_mapping(config, f"{base}.weights")
    activations_raw = _require_mapping(config, f"{base}.input_activations")
    try:
        scheme = QuantScheme(
            weights=operand_scheme_from_raw(weights_raw),
            activations=operand_scheme_from_raw(activations_raw),
        )
        plan = match_execution_plan(scheme)
    except UnsupportedQuantScheme as exc:
        raise QuantArtifactError(
            f"{base} 量化语义不受支持：weights={dict(weights_raw)!r} "
            f"input_activations={dict(activations_raw)!r}（{exc}）"
        ) from exc

    if FORMAT_TO_EXECUTION_PLAN[top_format] is not plan:
        raise QuantArtifactError(
            f"quantization_config.format={top_format!r} 与 {base} 量化语义匹配出的方案 {plan.value!r} 不一致"
        )
    return ("Linear",), tuple(ignore_raw), plan


def _expected_quantized_modules(
    model_config: Mapping,
    ignored: tuple[str, ...],
) -> dict[str, tuple[int, int]]:
    """由架构与产物 ``ignore`` 生成量化 Linear 集合，禁止从 scale 张量反推。"""
    architectures = model_config.get("architectures")
    if not isinstance(architectures, list) or len(architectures) != 1:
        raise QuantArtifactError("config.json.architectures 必须包含一个受支持架构")
    architecture = architectures[0]
    if architecture == "Qwen3_5ForConditionalGeneration":
        text_config = model_config.get("text_config")
        if not isinstance(text_config, Mapping):
            raise QuantArtifactError("Qwen3.5 config.json.text_config 必须是 object")
        config = text_config
        checkpoint_prefix = "model.language_model."
    elif architecture in {"Qwen3ForCausalLM", "LlamaForCausalLM"}:
        config = model_config
        checkpoint_prefix = "model."
    else:
        raise QuantArtifactError(f"config.json.architectures 不支持 {architectures!r}")

    required = (
        "hidden_size",
        "intermediate_size",
        "num_attention_heads",
        "num_key_value_heads",
        "num_hidden_layers",
    )
    values: dict[str, int] = {}
    for name in required:
        value = config.get(name)
        if not isinstance(value, int) or value <= 0:
            raise QuantArtifactError(f"text config.{name} 必须是正整数")
        values[name] = value
    hidden = values["hidden_size"]
    head_dim = config.get("head_dim", hidden // values["num_attention_heads"])
    if not isinstance(head_dim, int) or head_dim <= 0:
        raise QuantArtifactError("text config.head_dim 必须是正整数")
    q_size = values["num_attention_heads"] * head_dim
    kv_size = values["num_key_value_heads"] * head_dim
    intermediate = values["intermediate_size"]
    layer_types = config.get("layer_types")
    if architecture == "Qwen3_5ForConditionalGeneration" and (
        not isinstance(layer_types, list) or len(layer_types) != values["num_hidden_layers"]
    ):
        raise QuantArtifactError("Qwen3.5 text_config.layer_types 与 num_hidden_layers 不匹配")

    expected: dict[str, tuple[int, int]] = {}
    for layer in range(values["num_hidden_layers"]):
        prefix = f"{checkpoint_prefix}layers.{layer}."
        if architecture != "Qwen3_5ForConditionalGeneration" or layer_types[layer] == "full_attention":
            expected.update(
                {
                    prefix + "self_attn.q_proj": (
                        q_size * (2 if architecture == "Qwen3_5ForConditionalGeneration" else 1),
                        hidden,
                    ),
                    prefix + "self_attn.k_proj": (kv_size, hidden),
                    prefix + "self_attn.v_proj": (kv_size, hidden),
                    prefix + "self_attn.o_proj": (hidden, q_size),
                }
            )
        elif layer_types[layer] == "linear_attention":
            gdn_fields = (
                "linear_num_key_heads",
                "linear_key_head_dim",
                "linear_num_value_heads",
                "linear_value_head_dim",
            )
            gdn_values = {name: config.get(name) for name in gdn_fields}
            if not all(isinstance(value, int) and value > 0 for value in gdn_values.values()):
                raise QuantArtifactError(f"Qwen3.5 GDN 维度必须是正整数: {gdn_values!r}")
            key_dim = gdn_values["linear_num_key_heads"] * gdn_values["linear_key_head_dim"]
            value_dim = gdn_values["linear_num_value_heads"] * gdn_values["linear_value_head_dim"]
            conv_dim = key_dim * 2 + value_dim
            expected.update(
                {
                    prefix + "linear_attn.in_proj_qkv": (conv_dim, hidden),
                    prefix + "linear_attn.in_proj_z": (value_dim, hidden),
                    prefix + "linear_attn.in_proj_b": (gdn_values["linear_num_value_heads"], hidden),
                    prefix + "linear_attn.in_proj_a": (gdn_values["linear_num_value_heads"], hidden),
                    prefix + "linear_attn.out_proj": (hidden, value_dim),
                }
            )
        else:
            raise QuantArtifactError(f"Qwen3.5 layer_types[{layer}] 不受支持: {layer_types[layer]!r}")
        expected.update(
            {
                prefix + "mlp.gate_proj": (intermediate, hidden),
                prefix + "mlp.up_proj": (intermediate, hidden),
                prefix + "mlp.down_proj": (hidden, intermediate),
            }
        )

    # compressed-tensors 的 ignore 以 checkpoint module 名为准。当前允许的 text
    # 项都是精确 Linear 名；visual/MTP 不在 text-only expected 集合中，无需特殊占位。
    ignored_set = set(ignored)
    return {name: shape for name, shape in expected.items() if name not in ignored_set}


def _artifact_files(path: Path) -> tuple[Path, ...]:
    index_path = path / "model.safetensors.index.json"
    if index_path.is_file():
        index = _read_json_object(index_path)
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, Mapping) or not weight_map:
            raise QuantArtifactError(f"{index_path}.weight_map 缺失或为空")
        names = sorted(set(weight_map.values()))
        if not all(isinstance(name, str) and name.endswith(".safetensors") for name in names):
            raise QuantArtifactError(f"{index_path}.weight_map 包含非法分片名")
        files = tuple(path / name for name in names)
    else:
        files = tuple(sorted(path.glob("*.safetensors")))
    if not files:
        raise QuantArtifactError(f"{path} 没有 safetensors 权重文件")
    missing = [str(file) for file in files if not file.is_file()]
    if missing:
        raise QuantArtifactError(f"权重分片缺失: {missing}")
    return files


def _read_tensor_headers(files: tuple[Path, ...]) -> dict[str, _TensorHeader]:
    headers: dict[str, _TensorHeader] = {}
    for file in files:
        try:
            with safe_open(file, framework="pt", device="cpu") as handle:
                for name in handle.keys():
                    if name in headers:
                        raise QuantArtifactError(f"张量 {name} 在 {headers[name].file} 与 {file.name} 重复映射")
                    tensor = handle.get_slice(name)
                    headers[name] = _TensorHeader(
                        dtype=tensor.get_dtype(),
                        shape=tuple(tensor.get_shape()),
                        file=file.name,
                    )
        except QuantArtifactError:
            raise
        except Exception as exc:
            raise QuantArtifactError(f"无法读取权重头 {file}: {exc}") from exc
    return headers


def _validate_tensor_headers(
    headers: Mapping[str, _TensorHeader],
    expected: Mapping[str, tuple[int, int]],
    weight_dtype_tag: str,
) -> None:
    """按 `weight_dtype_tag`（QuantScheme 匹配出的执行方案对应的物理 dtype）校验张量头。

    INT8/FP8 共用同一套结构性规则（缺失/多余/形状/scale 浮点性），只有权重张量的
    期望 dtype 记号随方案变化——这就是"两层校验"在张量层的体现。
    """
    expected_quant_tensors = {name for prefix in expected for name in (prefix + ".weight", prefix + ".weight_scale")}
    missing = sorted(expected_quant_tensors - headers.keys())
    if missing:
        raise QuantArtifactError(f"量化张量缺失: {', '.join(missing[:4])}")

    for prefix, shape in expected.items():
        weight_name = prefix + ".weight"
        scale_name = prefix + ".weight_scale"
        weight = headers[weight_name]
        scale = headers[scale_name]
        if weight.dtype != weight_dtype_tag or weight.shape != shape:
            raise QuantArtifactError(
                f"{weight_name} 期望 {weight_dtype_tag} {shape}，实际 {weight.dtype} {weight.shape}"
            )
        if scale.dtype not in _FLOAT_DTYPES or scale.shape not in {(shape[0],), (shape[0], 1)}:
            raise QuantArtifactError(
                f"{scale_name} 归一化前应为浮点 [{shape[0]}] 或 [{shape[0]},1]，实际 {scale.dtype} {scale.shape}"
            )

    unexpected_quant = sorted(
        name
        for name, header in headers.items()
        if name not in expected_quant_tensors and (name.endswith(".weight_scale") or header.dtype == weight_dtype_tag)
    )
    if unexpected_quant:
        raise QuantArtifactError(f"多余的量化张量: {', '.join(unexpected_quant[:4])}")
    non_float = sorted(
        name
        for name, header in headers.items()
        if name not in expected_quant_tensors and header.dtype not in _FLOAT_DTYPES
    )
    if non_float:
        raise QuantArtifactError(f"norm/embedding/非量化参数必须是浮点: {', '.join(non_float[:4])}")


def inspect_quant_artifact(path: str | Path, *, tensor_parallel_size: int = 1) -> QuantArtifactMetadata:
    """只读 JSON 与 safetensors header，在模型构造前校验正式 W8A8 产物。"""
    if tensor_parallel_size != 1:
        raise QuantArtifactError("compressed-tensors W8A8 当前仅支持 tp=1")
    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise QuantArtifactError(f"量化产物目录不存在: {root}")
    model_config = _read_json_object(root / "config.json")
    quant_config = model_config.get("quantization_config")
    if not isinstance(quant_config, Mapping):
        raise QuantArtifactError("config.json.quantization_config 缺失")
    targets, ignore, plan = _validate_quantization_config(quant_config)
    expected = _expected_quantized_modules(model_config, ignore)
    files = _artifact_files(root)
    headers = _read_tensor_headers(files)
    _validate_tensor_headers(headers, expected, TENSOR_DTYPE_TAG[plan])

    manifest_path = root / ARTIFACT_MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise QuantArtifactError(
            f"正式 compressed-tensors W8A8 产物缺少 {ARTIFACT_MANIFEST_FILENAME}；拒绝加载不可完整回放的量化血缘"
        )
    manifest = load_artifact_manifest(manifest_path)
    validate_artifact_files(root, manifest)
    return QuantArtifactMetadata(
        path=str(root),
        quant_method=str(quant_config["quant_method"]),
        format=str(quant_config["format"]),
        quantization_status=str(quant_config["quantization_status"]),
        targets=targets,
        ignore=ignore,
        producer_version=str(quant_config.get("version", "")),
        quantized_modules=tuple(sorted(expected)),
        tensor_names=tuple(sorted(headers)),
        tensor_files=tuple(file.name for file in files),
        execution_plan=plan.value,
    )


def unpack_weight_packed(packed: torch.Tensor, weight_shape: tuple[int, int], num_bits: int) -> torch.Tensor:
    """把标准 ``weight_packed`` 精确解包为有符号 int8 ``[N, K]``。"""
    if packed.dtype != torch.int32 or packed.ndim != 2:
        raise ValueError(f"weight_packed 必须是二维 int32，实际为 {packed.shape}/{packed.dtype}")
    if num_bits not in (4, 8):
        raise ValueError(f"当前仅支持 W4/W8，实际 num_bits={num_bits}")

    rows, cols = weight_shape
    values_per_word = 32 // num_bits
    expected = (rows, (cols + values_per_word - 1) // values_per_word)
    if tuple(packed.shape) != expected:
        raise ValueError(f"weight_packed 形状应为 {expected}，实际为 {tuple(packed.shape)}")

    shifts = torch.arange(0, 32, num_bits, dtype=torch.int32, device=packed.device)
    mask = (1 << num_bits) - 1
    unsigned = (packed.unsqueeze(-1) >> shifts) & mask
    unsigned = unsigned.reshape(rows, -1)[:, :cols]
    return (unsigned - (1 << (num_bits - 1))).to(torch.int8)


def w4_packed_to_internal(packed: torch.Tensor, weight_shape: tuple[int, int]) -> torch.Tensor:
    """W4 标准布局 ``[N,K/8]`` 转成内部 kernel 布局 ``[K/8,N]``。"""
    rows, cols = weight_shape
    expected = (rows, (cols + 7) // 8)
    if packed.dtype != torch.int32 or tuple(packed.shape) != expected:
        raise ValueError(f"W4 weight_packed 应为 int32 {expected}，实际为 {packed.dtype} {tuple(packed.shape)}")
    return packed.transpose(0, 1).contiguous()


def scale_to_internal(scale: torch.Tensor, target_shape: tuple[int, ...]) -> torch.Tensor:
    """把标准 scale 布局转换成 nano-vllm 参数布局。"""
    if tuple(scale.shape) == target_shape:
        return scale.contiguous()
    if len(target_shape) == 1 and scale.numel() == target_shape[0]:
        return scale.reshape(target_shape).contiguous()
    if scale.ndim == 2 and tuple(scale.transpose(0, 1).shape) == target_shape:
        return scale.transpose(0, 1).contiguous()
    raise ValueError(f"weight_scale 无法从 {tuple(scale.shape)} 转为 {target_shape}")
