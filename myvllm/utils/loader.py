import os
from glob import glob
import torch
from torch import nn
from safetensors import safe_open

from myvllm.quant.compressed_tensors import (
    scale_to_internal,
    unpack_weight_packed,
    w4_packed_to_internal,
)


def default_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor):
    param.data.copy_(loaded_weight)


def load_model(model: nn.Module, path: str):
    packed_modules_mapping = getattr(model, "packed_modules_mapping", {})
    weight_shapes: dict[str, tuple[int, int]] = {}
    for file in glob(os.path.join(path, "*.safetensors")):
        with safe_open(file, "pt", "cpu") as f:
            for name in f.keys():
                if name.endswith(".weight_shape"):
                    base = name[: -len(".weight_shape")]
                    weight_shapes[base] = tuple(int(v) for v in f.get_tensor(name).tolist())

    for file in glob(os.path.join(path, "*.safetensors")):
        with safe_open(file, "pt", "cpu") as f:
            for weight_name in f.keys():
                if weight_name.endswith(".weight_shape"):
                    continue
                loaded_weight = f.get_tensor(weight_name)
                source_base = None
                if weight_name.endswith(".weight_packed"):
                    source_base = weight_name[: -len(".weight_packed")]
                    if source_base not in weight_shapes:
                        raise ValueError(f"{weight_name} 缺少配套 weight_shape")
                    param_target = source_base + ".weight"
                elif weight_name.endswith(".weight_scale"):
                    source_base = weight_name[: -len(".weight_scale")]
                    param_target = source_base + ".weight_scale"
                # nano-vllm 自有 W8A8 artifact 的 qweight 仍归一化为层权重。
                elif weight_name.endswith(".qweight"):
                    param_target = weight_name[: -len(".qweight")] + ".weight"
                else:
                    param_target = weight_name
                for k in packed_modules_mapping:
                    if k in param_target:
                        v, shard_id = packed_modules_mapping[k]
                        param_name = param_target.replace(k, v)
                        param = _get_parameter_or_buffer(model, param_name)
                        loaded = _adapt_compressed_tensor(
                            param, loaded_weight, source_base, weight_shapes
                        )
                        weight_loader = getattr(param, "weight_loader", default_weight_loader)
                        weight_loader(param, loaded, shard_id)
                        break
                else:
                    param = _get_parameter_or_buffer(model, param_target)
                    loaded = _adapt_compressed_tensor(
                        param, loaded_weight, source_base, weight_shapes
                    )
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, loaded)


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
        # scale 可能与未压缩权重同名；这种情况下无需布局适配。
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
