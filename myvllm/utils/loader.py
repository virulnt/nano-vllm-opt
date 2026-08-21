import os
from dataclasses import dataclass
from glob import glob
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from safetensors import safe_open
from torch import nn

from myvllm.quant.compressed_tensors import (
    scale_to_internal,
    unpack_weight_packed,
    w4_packed_to_internal,
)

if TYPE_CHECKING:
    from myvllm.quant.compressed_tensors import QuantArtifactMetadata


@dataclass(frozen=True, slots=True)
class LoadReport:
    """一次权重加载的集合级结果，名称均指源 checkpoint 张量。"""

    expected: tuple[str, ...]
    loaded: tuple[str, ...]
    skipped: tuple[str, ...]
    unexpected: tuple[str, ...]


def default_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor):
    """把未分片、无需布局适配的 checkpoint 张量复制到目标参数。"""
    param.data.copy_(loaded_weight)


def _expand_model_source_names(model: nn.Module, ignored: tuple[str, ...]) -> set[str]:
    """把融合参数展开回 checkpoint 的 q/k/v、gate/up 源张量名。"""
    mapping = getattr(model, "packed_modules_mapping", {})
    target_to_sources: dict[str, list[str]] = {}
    for source, (target, _shard_id) in mapping.items():
        target_to_sources.setdefault(target, []).append(source)

    tensors = list(model.named_parameters()) + [
        item for item in model.named_buffers() if hasattr(item[1], "weight_loader")
    ]
    expected: set[str] = set()
    for name, tensor in tensors:
        if not hasattr(tensor, "weight_loader"):
            continue
        if any(name == prefix or name.startswith(prefix + ".") for prefix in ignored):
            continue
        parts = name.split(".")
        for index, part in enumerate(parts):
            if part in target_to_sources:
                for source in target_to_sources[part]:
                    expanded = parts.copy()
                    expanded[index] = source
                    expected.add(".".join(expanded))
                break
        else:
            expected.add(name)
    return expected


def _strict_files_and_names(path: Path, metadata: "QuantArtifactMetadata") -> tuple[tuple[Path, ...], tuple[str, ...]]:
    if path.resolve() != Path(metadata.path).resolve():
        raise ValueError(f"metadata 属于 {metadata.path}，不能用于加载 {path}")
    files = tuple(path / name for name in metadata.tensor_files)
    names: list[str] = []
    seen: set[str] = set()
    for file in files:
        with safe_open(file, "pt", "cpu") as handle:
            for name in handle.keys():
                if name in seen:
                    raise ValueError(f"张量 {name} 重复映射")
                seen.add(name)
                names.append(name)
    actual = tuple(sorted(names))
    if actual != metadata.tensor_names:
        missing = sorted(set(metadata.tensor_names) - set(actual))
        extra = sorted(set(actual) - set(metadata.tensor_names))
        raise ValueError(f"inspect 后产物发生变化；missing={missing[:4]}, unexpected={extra[:4]}")
    return files, actual


def load_model(
    model: nn.Module,
    path: str | Path,
    *,
    metadata: "QuantArtifactMetadata | None" = None,
) -> LoadReport:
    """加载 safetensors 权重，并按模型映射完成融合分片与量化布局适配。

    传入 artifact metadata 时启用严格集合校验：缺失、多余、重复或加载期间发生
    变化的张量都会显式报错；未传入时保留兼容普通 checkpoint 的宽松路径。
    """
    root = Path(path)
    packed_modules_mapping = getattr(model, "packed_modules_mapping", {})
    weight_name_mapper = getattr(model, "map_checkpoint_weight_name", lambda name: name)
    if metadata is None:
        files = tuple(Path(file) for file in sorted(glob(os.path.join(path, "*.safetensors"))))
        expected_names: tuple[str, ...] = ()
    else:
        files, expected_names = _strict_files_and_names(root, metadata)
        model_expected = _expand_model_source_names(model, metadata.ignore)
        mapped_checkpoint_names: set[str] = set()
        for source_name in expected_names:
            mapped = weight_name_mapper(source_name)
            if mapped is None or mapped.endswith(".weight_shape"):
                continue
            if mapped.endswith(".weight_packed"):
                mapped = mapped[: -len(".weight_packed")] + ".weight"
            mapped_checkpoint_names.add(mapped)
        missing_model_tensors = sorted(model_expected - mapped_checkpoint_names)
        if missing_model_tensors:
            raise ValueError(f"checkpoint 缺少模型期望张量: {missing_model_tensors[:4]}")

    weight_shapes: dict[str, tuple[int, int]] = {}
    for file in files:
        with safe_open(file, "pt", "cpu") as f:
            for name in f.keys():
                if name.endswith(".weight_shape"):
                    base = name[: -len(".weight_shape")]
                    weight_shapes[base] = tuple(int(v) for v in f.get_tensor(name).tolist())

    loaded_names: list[str] = []
    skipped_names: list[str] = []
    unexpected_names: list[str] = []
    for file in files:
        with safe_open(file, "pt", "cpu") as f:
            for weight_name in f.keys():
                if weight_name.endswith(".weight_shape"):
                    skipped_names.append(weight_name)
                    continue
                mapped_name = weight_name_mapper(weight_name)
                if mapped_name is None:
                    skipped_names.append(weight_name)
                    continue
                loaded_weight = f.get_tensor(weight_name)
                source_base = None
                if weight_name.endswith(".weight_packed"):
                    source_base = weight_name[: -len(".weight_packed")]
                    if source_base not in weight_shapes:
                        raise ValueError(f"{weight_name} 缺少配套 weight_shape")
                    mapped_base = weight_name_mapper(source_base)
                    if mapped_base is None:
                        skipped_names.append(weight_name)
                        continue
                    param_target = mapped_base + ".weight"
                elif weight_name.endswith(".weight_scale"):
                    source_base = weight_name[: -len(".weight_scale")]
                    mapped_base = weight_name_mapper(source_base)
                    if mapped_base is None:
                        skipped_names.append(weight_name)
                        continue
                    param_target = mapped_base + ".weight_scale"
                else:
                    param_target = mapped_name
                for k in packed_modules_mapping:
                    if k in param_target.split("."):
                        v, shard_id = packed_modules_mapping[k]
                        parts = param_target.split(".")
                        parts[parts.index(k)] = v
                        param_name = ".".join(parts)
                        try:
                            param = _get_parameter_or_buffer(model, param_name)
                        except AttributeError as exc:
                            unexpected_names.append(weight_name)
                            if metadata is not None:
                                raise ValueError(f"{weight_name} 映射到不存在的模型张量 {param_name}") from exc
                            raise
                        loaded = _adapt_compressed_tensor(param, loaded_weight, source_base, weight_shapes)
                        weight_loader = getattr(param, "weight_loader", default_weight_loader)
                        weight_loader(param, loaded, shard_id)
                        loaded_names.append(weight_name)
                        break
                else:
                    try:
                        param = _get_parameter_or_buffer(model, param_target)
                    except AttributeError as exc:
                        unexpected_names.append(weight_name)
                        if metadata is not None:
                            raise ValueError(f"checkpoint 多余张量: {weight_name}") from exc
                        raise
                    loaded = _adapt_compressed_tensor(param, loaded_weight, source_base, weight_shapes)
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, loaded)
                    loaded_names.append(weight_name)

    if metadata is None:
        expected_names = tuple(sorted(loaded_names))
    loaded_tuple = tuple(sorted(loaded_names))
    skipped_tuple = tuple(sorted(skipped_names))
    unexpected_tuple = tuple(sorted(unexpected_names))
    if metadata is not None:
        covered = set(loaded_tuple) | set(skipped_tuple)
        missing = sorted(set(expected_names) - covered)
        extra = sorted(covered - set(expected_names))
        if missing or extra or unexpected_tuple:
            raise ValueError(
                "权重加载集合不完整："
                f"missing={missing[:4]}, extra={extra[:4]}, "
                f"unexpected={list(unexpected_tuple[:4])}"
            )
    return LoadReport(
        expected=expected_names,
        loaded=loaded_tuple,
        skipped=skipped_tuple,
        unexpected=unexpected_tuple,
    )


def _get_parameter_or_buffer(model: nn.Module, name: str) -> torch.Tensor:
    try:
        return model.get_parameter(name)
    except AttributeError:
        return model.get_buffer(name)


def _adapt_compressed_tensor(
    param: torch.Tensor,
    loaded: torch.Tensor,
    source_base: str | None,
    weight_shapes: dict[str, tuple[int, int]],
) -> torch.Tensor:
    if source_base is None:
        return loaded
    if source_base not in weight_shapes:
        # int-quantized 的 scale 与直接 int8 权重同名，不带 weight_shape。
        # 融合层必须先按源 shard 压平，再交给 weight_loader 沿输出维拼接。
        if param.ndim == 1:
            return loaded.reshape(-1).to(param.dtype).contiguous()
        # 其他 scale 可能与未压缩权重同名；按目标布局适配。
        return scale_to_internal(loaded, tuple(param.shape))
    shape = weight_shapes[source_base]
    if loaded.dtype == torch.int32:
        if param.dtype == torch.int32:
            return w4_packed_to_internal(loaded, shape)
        if param.dtype == torch.int8:
            return unpack_weight_packed(loaded, shape, 8)
    if param.ndim == 1 and loaded.numel() == shape[0]:
        return loaded.reshape(-1).contiguous()
    if loaded.ndim == 2 and loaded.shape[0] == shape[0]:
        return loaded.transpose(0, 1).contiguous()
    return scale_to_internal(loaded, tuple(param.shape))
