"""SmoothQuant 的等价变换、W8 量化与 W8A8 产物导出。

要解决的问题来自 Task 1 的归因：激活误差是权重误差的约 3 倍，且 144 个可量化模块里
94 个呈现"固定通道离群"——少数几列跨 token 持续很大。per-token 的激活 scale 挂在外维 M，
与离群所在的内维 K 正交，压不住这种纹理。

SmoothQuant 的做法是把难度搬家而不是压制：在 RMSNorm 与它下游 Linear 之间插入一对
互逆的对角缩放，离线折进权重，运行期一条乘法都不多。

    gamma' = gamma / s
    W'[:, j] = W[:, j] * s[j]
    s_j = act_absmax_j^alpha / weight_absmax_j^(1-alpha)

只有"输出被唯一一组 Linear 消费"的 norm 才能这样折叠。Qwen3 每层正好两处：

    input_layernorm          -> {q,k,v}_proj
    post_attention_layernorm -> {gate,up}_proj

`down_proj` 的输入位于 SwiGLU 之后，没有可吸收缩放的 RMSNorm；它通过只缩放 up 分支
输出行、再反向缩放 down 输入列实现等价折叠。`o_proj` 仍只做 W8 量化，不做平滑。

产物格式见 `docs/quantization/w8a8-artifact-format.md`，schema 实现见 `artifact.py`。
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch

from myvllm.layers.quant import quant_per_channel
from myvllm.quant.artifact import (
    ARTIFACT_MANIFEST_FILENAME,
    CALIBRATION_MANIFEST_FILENAME,
    QUANT_CONFIG_FILENAME,
    ArtifactManifest,
    CalibrationManifest,
    QuantArtifactError,
    QuantConfigError,
    W8A8QuantConfig,
    build_artifact_files,
    dump_canonical_json,
)

# scale 与 absmax 的下界。LLMC 用的也是 1e-5：低于它的通道本来就没有信息量，
# 再往下取只会让 1/w 把噪声放大成主导项。
DEFAULT_EPS = 1e-5

# 每层可量化的 HF Linear（相对 `model.layers.<i>.` 的后缀）
QUANTIZED_LINEARS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)

# 两组"norm -> 共享输入的 Linear"折叠对
SMOOTH_GROUPS = {
    "attn": (
        "input_layernorm",
        ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    ),
    "mlp": ("post_attention_layernorm", ("mlp.gate_proj", "mlp.up_proj")),
}

# 默认分片大小：safetensors 单文件太大不利于校验与断点，太小则 index 冗长
DEFAULT_SHARD_BYTES = 2 << 30


# --- 纯函数 --------------------------------------------------------------------


def _check_1d_finite(name: str, tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim != 1:
        raise QuantConfigError(
            f"{name} 必须是一维张量，实际 shape={tuple(tensor.shape)}"
        )
    value = tensor.detach().to(torch.float32)
    if not bool(torch.isfinite(value).all()):
        raise QuantConfigError(f"{name} 含非有限值，上游统计已经损坏，拒绝继续")
    return value


def compute_smooth_scale(
    act_absmax: torch.Tensor,
    weight_absmax: torch.Tensor,
    alpha: float,
    eps: float = DEFAULT_EPS,
) -> torch.Tensor:
    """SmoothQuant 的逐输入通道缩放 `s_j = act_j^alpha / weight_j^(1-alpha)`。

    全程 FP32：BF16 只有 8 位尾数，先取幂再相除会把舍入误差放大后永久烙进权重。

    与本地 LLMC 实现的关系：LLMC 用的是 `(x^alpha / w^alpha)`，两个指数都是 alpha；
    本函数按设计文档 §4.1 用官方 SmoothQuant 的 `1-alpha`。两者**仅在 alpha=0.5 时恒等**，
    这也是手册指定用 0.5 做交叉验证的原因。其他 alpha 上不可拿 LLMC 数字当参照。
    """
    if not isinstance(alpha, (int, float)) or isinstance(alpha, bool):
        raise QuantConfigError(f"alpha 必须是数值，实际是 {alpha!r}")
    alpha = float(alpha)
    if not (alpha >= 0.0) or not (alpha <= 1.0):  # 顺带拦住 NaN
        raise QuantConfigError(f"alpha 必须落在 [0, 1]，实际是 {alpha!r}")
    act = _check_1d_finite("act_absmax", act_absmax)
    weight = _check_1d_finite("weight_absmax", weight_absmax)
    if act.shape != weight.shape:
        raise QuantConfigError(
            f"act_absmax 与 weight_absmax 长度不一致：{tuple(act.shape)} vs {tuple(weight.shape)}"
        )
    act = act.clamp(min=eps)
    weight = weight.clamp(min=eps)
    return (act.pow(alpha) / weight.pow(1.0 - alpha)).clamp(min=eps)


def compute_group_weight_absmax(weights: Iterable[torch.Tensor]) -> torch.Tensor:
    """一组共享输入的 Linear 的逐输入列 absmax，形状 `[K]`。

    必须先合并整组再取 max：q/k/v 吃的是同一份激活，只能共享同一个 s。分别算会得到
    三个不同的 s，而 norm 只有一个 gamma 可以吸收，等价性立刻破裂。
    """
    absmax = None
    for index, weight in enumerate(weights):
        if weight.ndim != 2:
            raise QuantConfigError(
                f"weights[{index}] 必须是二维 [N, K]，实际 shape={tuple(weight.shape)}"
            )
        current = weight.detach().to(torch.float32).abs().amax(dim=0)
        if absmax is None:
            absmax = current
        elif absmax.shape != current.shape:
            raise QuantConfigError(
                f"同组 Linear 的输入维不一致：{absmax.shape[0]} vs {current.shape[0]}"
            )
        else:
            absmax = torch.maximum(absmax, current)
    if absmax is None:
        raise QuantConfigError("weights 不能为空：没有权重就没有可共享的 scale")
    return absmax


def fold_rmsnorm_linears(
    norm_weight: torch.Tensor,
    linear_weights: Sequence[torch.Tensor],
    scale: torch.Tensor,
) -> None:
    """就地执行 `gamma /= s` 与 `W[:, j] *= s[j]`，保持各自原 dtype。

    就地是有意的：Qwen3-4B 的一层权重就有上亿个元素，导出侧不该为一次对角缩放再留一份
    副本。计算走 FP32、写回原 dtype，避免 BF16 上"先乘后除"把有效位磨掉。
    """
    if norm_weight.ndim != 1:
        raise QuantConfigError(
            f"norm_weight 必须是一维，实际 shape={tuple(norm_weight.shape)}"
        )
    scale32 = _check_1d_finite("scale", scale)
    if scale32.shape != norm_weight.shape:
        raise QuantConfigError(
            f"scale 与 norm_weight 长度不一致：{scale32.shape[0]} vs {norm_weight.shape[0]}"
        )
    if not bool((scale32 > 0).all()):
        # 负值会翻转符号、0 会让 gamma 变成 inf，两者都会静默毁掉整列
        raise QuantConfigError("scale 必须逐元素为正")
    for index, weight in enumerate(linear_weights):
        if weight.ndim != 2 or weight.shape[1] != norm_weight.shape[0]:
            raise QuantConfigError(
                f"linear_weights[{index}] 的输入维必须等于 norm_weight 长度："
                f"shape={tuple(weight.shape)}，期望 [*, {norm_weight.shape[0]}]"
            )

    norm_weight.copy_(
        (norm_weight.detach().to(torch.float32) / scale32).to(norm_weight.dtype)
    )
    for weight in linear_weights:
        weight.copy_(
            (weight.detach().to(torch.float32) * scale32[None, :]).to(weight.dtype)
        )


def fold_swiglu_down(
    up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    scale: torch.Tensor,
) -> None:
    """把 down 输入通道平滑离线折入 SwiGLU 的 up 分支。

    Qwen3 MLP 为 ``down(SiLU(gate(x)) * up(x))``。逐 intermediate channel 使用
    正缩放 ``s`` 时，只能执行 ``up' = up / s`` 与 ``down' = down * s``；gate 分支
    经过 SiLU，缩放不能穿过该非线性。两个权重均就地改写并保持 checkpoint dtype。
    """
    if up_weight.ndim != 2 or down_weight.ndim != 2:
        raise QuantConfigError(
            "up_weight 与 down_weight 必须都是二维 [N, K] 张量："
            f"实际 {tuple(up_weight.shape)} 与 {tuple(down_weight.shape)}"
        )
    intermediate = up_weight.shape[0]
    if down_weight.shape[1] != intermediate:
        raise QuantConfigError(
            "up_weight 输出维必须等于 down_weight 输入维："
            f"{intermediate} vs {down_weight.shape[1]}"
        )
    scale32 = _check_1d_finite("scale", scale)
    if scale32.shape[0] != intermediate:
        raise QuantConfigError(
            f"scale 长度必须等于 intermediate size：{scale32.shape[0]} vs {intermediate}"
        )
    if not bool((scale32 > 0).all()):
        raise QuantConfigError("scale 必须逐元素为正")

    up_weight.copy_(
        (up_weight.detach().to(torch.float32) / scale32[:, None]).to(up_weight.dtype)
    )
    down_weight.copy_(
        (down_weight.detach().to(torch.float32) * scale32[None, :]).to(
            down_weight.dtype
        )
    )


def quantize_weight_per_channel(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """per-output-channel 对称 W8：返回 `(int8 [N,K], fp16 scale [N])`。

    直接复用 runtime 的 `quant_per_channel()`，包括它"用 FP32 scale 取整、落盘 FP16 scale"
    的既有契约。导出侧另写一份公式，就意味着产物与推理路径从第一天起就不是同一个东西。
    """
    if weight.ndim != 2:
        raise QuantConfigError(
            f"weight 必须是二维 [N, K]，实际 shape={tuple(weight.shape)}"
        )
    return quant_per_channel(weight)


def build_calibration_manifest(
    *,
    method: str,
    alpha: float,
    dataset_name: str,
    dataset_fingerprint: str,
    num_samples: int,
    seq_len: int,
    seed: int,
    source_model: str,
    source_revision: str,
    created_at: str | None = None,
) -> CalibrationManifest:
    """组装 `calibration_manifest.json`，让一次校准可以被原样回放。"""
    return CalibrationManifest(
        method=method,
        alpha=float(alpha),
        dataset_name=dataset_name,
        dataset_fingerprint=dataset_fingerprint,
        num_samples=num_samples,
        seq_len=seq_len,
        seed=seed,
        source_model=source_model,
        source_revision=source_revision,
        created_at=created_at
        or datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )


# --- 导出 ----------------------------------------------------------------------


def layer_ids_from_index(weight_map: Mapping[str, str]) -> list[int]:
    """从 index 的 weight_map 推出层号集合，按路径组件精确匹配。"""
    ids = set()
    for name in weight_map:
        parts = name.split(".")
        if len(parts) > 3 and parts[0] == "model" and parts[1] == "layers":
            if parts[2].isascii() and parts[2].isdigit():
                ids.add(int(parts[2]))
    return sorted(ids)


class _ShardWriter:
    """按累计字节切分 safetensors 分片，并记录 tensor→分片映射。

    边攒边写而不是一次性 save：Qwen3-4B 的产物约 4.4GB，本机可用内存只有十几 GB，
    把整份 state dict 攒在内存里既没必要也不稳。
    """

    def __init__(self, output_dir: Path, shard_bytes: int = DEFAULT_SHARD_BYTES):
        self.output_dir = Path(output_dir)
        self.shard_bytes = shard_bytes
        self._buffer: dict[str, torch.Tensor] = {}
        self._buffered_bytes = 0
        # 已落盘分片的 (临时文件名, tensor 名列表)。分片攒满就写盘，内存里只留当前这一份。
        self._written: list[tuple[Path, list[str]]] = []
        self.weight_map: dict[str, str] = {}
        self.total_bytes = 0

    def add(self, name: str, tensor: torch.Tensor) -> None:
        if name in self.weight_map or name in self._buffer:
            raise QuantArtifactError(f"重复写入同名 tensor: {name}")
        tensor = tensor.detach().contiguous().cpu()
        nbytes = tensor.numel() * tensor.element_size()
        self._buffer[name] = tensor
        self._buffered_bytes += nbytes
        self.total_bytes += nbytes
        if self._buffered_bytes >= self.shard_bytes:
            self._flush()

    def _flush(self) -> None:
        """把当前缓冲写成一个临时分片并立刻释放内存。

        最终文件名要带 `-of-{总数}`，而总数在全部写完之前不知道；所以先写临时名，
        finalize 时再重命名。这样内存峰值是一个分片而不是整份产物——Qwen3-4B 的产物
        约 4.4GB，本机可用内存十几 GB，攒完再写虽然能跑，但没有任何理由这么做。
        """
        from safetensors.torch import save_file

        if not self._buffer:
            return
        path = self.output_dir / f".shard-{len(self._written):05d}.tmp"
        save_file(self._buffer, path, metadata={"format": "pt"})
        self._written.append((path, list(self._buffer)))
        self._buffer = {}
        self._buffered_bytes = 0

    def finalize(self) -> list[str]:
        """把临时分片改成正式名字并写 index。返回登记用的文件名（含 index）。"""
        self._flush()
        total = len(self._written)
        names = []
        for position, (path, tensor_names) in enumerate(self._written, start=1):
            filename = f"model-{position:05d}-of-{total:05d}.safetensors"
            path.rename(self.output_dir / filename)
            for tensor_name in tensor_names:
                self.weight_map[tensor_name] = filename
            names.append(filename)
        dump_canonical_json(
            {
                "metadata": {"total_size": self.total_bytes},
                "weight_map": dict(sorted(self.weight_map.items())),
            },
            self.output_dir / "model.safetensors.index.json",
        )
        return names + ["model.safetensors.index.json"]


def _source_readers(source_dir: Path):
    """打开源 checkpoint 的全部分片，返回 (weight_map, 文件名 -> safetensors 句柄)。

    同时支持两种布局：分片 checkpoint 带 `model.safetensors.index.json`（Qwen3-4B），
    小模型则只有单个 `model.safetensors` 而没有 index（Qwen3-0.6B）。后者不是异常情况，
    冒烟验证正好要走这条路，因此在这里就地补全 weight_map，而不是让调用方分叉。
    """
    from safetensors import safe_open

    index_path = source_dir / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    else:
        single = source_dir / "model.safetensors"
        if not single.is_file():
            raise QuantArtifactError(
                f"源 checkpoint 既没有 {index_path.name} 也没有 {single.name}: {source_dir}"
            )
        with safe_open(single, framework="pt") as handle:
            weight_map = {name: single.name for name in handle.keys()}
    handles = {
        filename: safe_open(source_dir / filename, framework="pt")
        for filename in sorted(set(weight_map.values()))
    }
    return weight_map, handles


def export_w8a8_artifact(
    source_dir: Path | str,
    output_dir: Path | str,
    *,
    smooth_scales: Mapping[int, Mapping[str, torch.Tensor]],
    quant_config: W8A8QuantConfig,
    calibration: CalibrationManifest,
    model_version: str,
    quant_version: str,
    kernel_version: str,
    alpha: float,
    smooth_groups: Sequence[str] = (*SMOOTH_GROUPS, "down"),
    group_alphas: Mapping[str, float] | None = None,
    shard_bytes: int = DEFAULT_SHARD_BYTES,
) -> Path:
    """把源 FP checkpoint 折叠 + W8 量化后导出为完整 W8A8 artifact，返回输出目录。

    与手册 §8.2 列出的 `export_w8a8_artifact(model, tokenizer, config, output_dir)` 相比，
    这里接的是**源目录而不是加载好的模型**：Qwen3-4B 的 FP 权重有 7.5GB，本机可用内存
    十几 GB，先把整个 HF 模型读进来再导出会让内存成为无谓的瓶颈。改为逐层从 safetensors
    流式读取后，峰值只有一层权重（约 200MB）。

    `smooth_scales` 形如 `{layer_id: {"attn": s, "mlp": s, "down": s}}`，由校准阶段产出。
    """
    source_dir, output_dir = Path(source_dir), Path(output_dir)
    smooth_groups = tuple(smooth_groups)
    supported_groups = set(SMOOTH_GROUPS) | {"down"}
    unknown_groups = sorted(set(smooth_groups) - supported_groups)
    if unknown_groups:
        raise QuantArtifactError(
            f"未知 smooth group: {', '.join(unknown_groups)}；"
            f"支持 {', '.join(sorted(supported_groups))}"
        )
    if len(set(smooth_groups)) != len(smooth_groups):
        raise QuantArtifactError("smooth_groups 不得重复")
    group_alphas = dict(
        group_alphas or {group: float(alpha) for group in smooth_groups}
    )
    if set(group_alphas) != set(smooth_groups):
        raise QuantArtifactError(
            "group_alphas 的键必须与 smooth_groups 完全一致："
            f"{sorted(group_alphas)} vs {sorted(smooth_groups)}"
        )
    for group, value in group_alphas.items():
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not 0.0 <= float(value) <= 1.0
        ):
            raise QuantArtifactError(
                f"group_alphas[{group!r}] 必须落在 [0, 1]，实际是 {value!r}"
            )
    if output_dir.exists() and any(output_dir.iterdir()):
        # 产物目录不可原地修改：换权重必须换目录
        raise QuantArtifactError(f"输出目录已存在且非空，拒绝覆盖: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    weight_map, handles = _source_readers(source_dir)
    layer_ids = layer_ids_from_index(weight_map)
    if not layer_ids:
        raise QuantArtifactError(f"源 checkpoint 里没有 model.layers.*: {source_dir}")
    missing = sorted(set(layer_ids) - set(smooth_scales))
    if missing:
        raise QuantArtifactError(f"缺少这些层的 smooth scale: {missing}")

    def read(name: str) -> torch.Tensor:
        return handles[weight_map[name]].get_tensor(name)

    writer = _ShardWriter(output_dir, shard_bytes)
    quantized_names: list[str] = []

    # 非层级张量原样保留（embed_tokens 与最后的 model.norm）
    for name in sorted(n for n in weight_map if not n.startswith("model.layers.")):
        writer.add(name, read(name))

    for layer_id in layer_ids:
        prefix = f"model.layers.{layer_id}."
        tensors = {
            suffix: read(prefix + suffix)
            for suffix in sorted(
                n[len(prefix) :] for n in weight_map if n.startswith(prefix)
            )
        }
        scales = smooth_scales[layer_id]
        for group, (norm_name, linear_names) in SMOOTH_GROUPS.items():
            if group not in smooth_groups:
                continue
            if group not in scales:
                raise QuantArtifactError(
                    f"层 {layer_id} 缺少 {group} 组的 smooth scale"
                )
            fold_rmsnorm_linears(
                tensors[norm_name + ".weight"],
                [tensors[n + ".weight"] for n in linear_names],
                scales[group],
            )
        if "down" in smooth_groups:
            if "down" not in scales:
                raise QuantArtifactError(f"层 {layer_id} 缺少 down 组的 smooth scale")
            fold_swiglu_down(
                tensors["mlp.up_proj.weight"],
                tensors["mlp.down_proj.weight"],
                scales["down"],
            )
        for suffix, tensor in tensors.items():
            name = prefix + suffix
            linear = suffix[: -len(".weight")] if suffix.endswith(".weight") else None
            if linear in QUANTIZED_LINEARS:
                q, scale = quantize_weight_per_channel(tensor)
                writer.add(f"{prefix}{linear}.qweight", q)
                writer.add(f"{prefix}{linear}.weight_scale", scale)
                quantized_names.append(f"{prefix}{linear}")
            else:
                writer.add(name, tensor)

    shard_files = writer.finalize()

    config_payload = json.loads(
        (source_dir / "config.json").read_text(encoding="utf-8")
    )
    config_payload["quantization_config"] = {
        "quant_method": quant_config.quant_method,
        "format_version": quant_config.format_version,
        "alpha": float(alpha),
        "group_alphas": {key: float(group_alphas[key]) for key in sorted(group_alphas)},
        "smooth_groups": list(smooth_groups),
        "calibration": calibration.dataset_name,
    }
    dump_canonical_json(config_payload, output_dir / "config.json")
    dump_canonical_json(quant_config.to_json(), output_dir / QUANT_CONFIG_FILENAME)
    dump_canonical_json(
        calibration.to_json(), output_dir / CALIBRATION_MANIFEST_FILENAME
    )

    # tokenizer 等辅助文件原样复制：artifact 必须能被新进程独立加载
    copied = _copy_auxiliary_files(source_dir, output_dir)

    registered = sorted(
        shard_files
        + ["config.json", QUANT_CONFIG_FILENAME, CALIBRATION_MANIFEST_FILENAME]
        + copied
    )
    manifest = ArtifactManifest(
        model_version=model_version,
        quant_version=quant_version,
        kernel_version=kernel_version,
        source_model=calibration.source_model,
        source_revision=calibration.source_revision,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        files=build_artifact_files(output_dir, registered),
    )
    dump_canonical_json(manifest.to_json(), output_dir / ARTIFACT_MANIFEST_FILENAME)
    return output_dir


_AUXILIARY_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "generation_config.json",
    "special_tokens_map.json",
)


def _copy_auxiliary_files(source_dir: Path, output_dir: Path) -> list[str]:
    """复制 tokenizer 等文件，让 artifact 目录可被独立加载。"""
    import shutil

    copied = []
    for name in _AUXILIARY_FILES:
        source = source_dir / name
        if source.is_file():
            shutil.copyfile(source, output_dir / name)
            copied.append(name)
    return copied


def dequantize_weight(
    qweight: torch.Tensor, weight_scale: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    """`qweight × weight_scale` 还原成 FP 权重，供 oracle 与 round-trip 校验使用。

    这不是推理路径——推理走 INT8 GEMM，不会把权重反量化回 FP。它的用途是在 Task 4 的
    loader 就位之前，用 FP GEMM 复现 artifact 应有的数值，从而把"导出对不对"与
    "loader 对不对"分成两个可以各自失败的问题。
    """
    return (qweight.to(torch.float32) * weight_scale.to(torch.float32)[:, None]).to(
        dtype
    )
