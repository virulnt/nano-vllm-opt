"""compressed-tensors -> `nano_w8a8_v1` 的导入适配层。

离线格式与 kernel 布局不是一回事，中间必须隔一层。理由与 llm-compressor 是否可靠无关：

* 运行时不该依赖离线工具的 Python 包（`compressed_tensors` 只在导入期用得上）；
* 后续若需要权重转置/重排以适配新 kernel，改动应当只落在这一层；
* scale 的形状需要规范化（离线是 `[N, 1]`，运行时要 `[N]`）；
* llm-compressor 的版本会变，变化应当被这一层吸收而不是渗进 loader。

`int-quantized` 格式（对称、channel 策略）每个量化 Linear 只写两个张量：

    <linear>.weight        int8   [N, K]     朝向与 nn.Linear.weight 一致
    <linear>.weight_scale  float  [N, 1]

非对称时才有 `weight_zero_point`，actorder=group 时才有 `weight_g_idx`——本项目两者都不
支持，遇到就 fail-fast，不静默丢弃。
"""

import json
from pathlib import Path
from typing import Iterable, Mapping

import torch

from myvllm.quant.artifact import QuantArtifactError
from myvllm.quant.nano_w8a8 import RUNTIME_WEIGHT_SCALE_DTYPE

# 本项目不支持的可选张量，出现即说明产物用了我们没实现的语义
_UNSUPPORTED_SUFFIXES = ("weight_zero_point", "weight_g_idx")

_WEIGHT_SUFFIX = ".weight"
_SCALE_SUFFIX = ".weight_scale"


def normalize_weight_scale(scale: torch.Tensor, out_features: int) -> torch.Tensor:
    """把离线的 `[N, 1]`（或 `[N]`）scale 规范成运行时的 fp32 `[N]` 连续张量。

    压平而不是保留 `[N, 1]`：epilogue 里 scale 要按输出通道广播，多一个长度为 1 的尾维
    只会让每个 kernel 各自去 squeeze，迟早有一处忘记。
    """
    flat = scale.reshape(-1)
    if flat.numel() != out_features:
        raise QuantArtifactError(
            f"weight_scale 元素数 {flat.numel()} 与输出通道数 {out_features} 不符"
        )
    return flat.to(torch.float32).contiguous()


def iter_quantized_linears(tensor_names: Iterable[str]) -> list[str]:
    """从张量名集合里找出所有量化 Linear 的前缀（即带 `.weight_scale` 的那些）。"""
    return sorted(
        name[: -len(_SCALE_SUFFIX)] for name in tensor_names if name.endswith(_SCALE_SUFFIX)
    )


def check_unsupported_tensors(tensor_names: Iterable[str]) -> None:
    """遇到非对称/actorder 的附加张量直接报错，不静默忽略。"""
    found = sorted(
        name
        for name in tensor_names
        if any(name.endswith(suffix) for suffix in _UNSUPPORTED_SUFFIXES)
    )
    if found:
        raise QuantArtifactError(
            "产物包含本项目不支持的量化语义（非对称零点或 actorder 重排）："
            f"{', '.join(found[:4])}；v1 只支持对称 channel 量化"
        )


def read_compressed_tensors_config(source_dir: Path | str) -> dict:
    """读 compressed-tensors 写在 `config.json` 里的 `quantization_config`。"""
    source_dir = Path(source_dir)
    payload = json.loads((source_dir / "config.json").read_text(encoding="utf-8"))
    config = payload.get("quantization_config")
    if not isinstance(config, Mapping):
        raise QuantArtifactError(
            f"{source_dir}/config.json 里没有 quantization_config，"
            "这不是 llm-compressor 的产物"
        )
    return dict(config)


def verify_compressed_tensors_scheme(config: Mapping) -> None:
    """确认产物确实是「对称 / channel / 8bit int 权重」，否则我们的 kernel 读了就是错的。"""
    groups = config.get("config_groups")
    if not isinstance(groups, Mapping) or not groups:
        raise QuantArtifactError("quantization_config 缺少 config_groups")
    for name, group in groups.items():
        weights = (group or {}).get("weights")
        if not isinstance(weights, Mapping):
            raise QuantArtifactError(f"config_groups.{name} 缺少 weights 段")
        actual = {
            "num_bits": weights.get("num_bits"),
            "type": weights.get("type"),
            "symmetric": weights.get("symmetric"),
            "strategy": weights.get("strategy"),
        }
        expected = {"num_bits": 8, "type": "int", "symmetric": True, "strategy": "channel"}
        if actual != expected:
            raise QuantArtifactError(
                f"config_groups.{name} 的权重方案与 v1 不符：期望 {expected}，实际 {actual}"
            )


def load_source_tensors(source_dir: Path | str) -> dict[str, torch.Tensor]:
    """读入 compressed-tensors 产物的全部张量（支持单文件与分片两种布局）。"""
    from safetensors.torch import load_file

    source_dir = Path(source_dir)
    index_path = source_dir / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        shards = sorted(set(weight_map.values()))
    else:
        single = source_dir / "model.safetensors"
        if not single.is_file():
            raise QuantArtifactError(f"没有找到权重文件: {source_dir}")
        shards = [single.name]
    tensors: dict[str, torch.Tensor] = {}
    for shard in shards:
        tensors.update(load_file(source_dir / shard))
    return tensors


def import_runtime_weights(source_dir: Path | str) -> dict[str, torch.Tensor]:
    """把 compressed-tensors 产物转成运行时张量字典。

    输出里每个量化 Linear 是 `<linear>.weight`(int8 [N,K]) 与
    `<linear>.weight_scale`(fp32 [N])；非量化张量按原样保留。
    """
    tensors = load_source_tensors(source_dir)
    check_unsupported_tensors(tensors)
    verify_compressed_tensors_scheme(read_compressed_tensors_config(source_dir))

    out: dict[str, torch.Tensor] = {}
    quantized = set(iter_quantized_linears(tensors))
    for name, tensor in tensors.items():
        if name.endswith(_SCALE_SUFFIX):
            prefix = name[: -len(_SCALE_SUFFIX)]
            weight = tensors.get(prefix + _WEIGHT_SUFFIX)
            if weight is None:
                raise QuantArtifactError(f"{prefix} 有 weight_scale 但没有 weight")
            out[name] = normalize_weight_scale(tensor, weight.shape[0])
            continue
        if name.endswith(_WEIGHT_SUFFIX) and name[: -len(_WEIGHT_SUFFIX)] in quantized:
            if tensor.dtype != torch.int8:
                raise QuantArtifactError(
                    f"{name} 期望 int8，实际是 {tensor.dtype}；产物可能没被压缩"
                )
            out[name] = tensor
            continue
        out[name] = tensor
    return out
