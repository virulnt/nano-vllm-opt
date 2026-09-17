"""离线量化共用的 HF 架构、输出保护与 compressed-tensors 血缘工具。

RTN 与 GPTQ 共用产物协议，不共用权重量化算法；可选工具链只在执行时导入。
"""

import hashlib
from datetime import UTC, datetime
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any

import torch

from myvllm.quant.artifact import (
    ARTIFACT_MANIFEST_FILENAME,
    ArtifactManifest,
    build_artifact_files,
    dump_canonical_json,
    load_json_object,
    sha256_file,
)

# 引擎 `Config.quantization` 名称 -> llm-compressor 预设。两者的权重均为 per-channel 静态对称、
# 激活均为动态 per-token 对称，与 `compressed_tensors.py` 接受的 int-quantized / float-quantized 一致。
SCHEMES = {"w8a8_int8": "W8A8", "w8a8_fp8": "FP8_DYNAMIC"}

DEFAULT_MODEL = Path("~/huggingface/Qwen3.5-4B").expanduser()
# 引擎能加载的架构及其不量化的模块。Qwen3.5 与现有 FP8 产物的 recipe 一致：视觉塔与 MTP 头
# 保持原精度（MTP 另由 `mtp_artifact` 抽取），否则 `compressed_tensors.py` 推导的量化 Linear 集合对不上。
_IGNORE_BY_MODEL_TYPE = {
    "qwen3_5": ("lm_head", r"re:model\.visual\..*", r"re:model\.mtp\..*"),
    "qwen3": ("lm_head",),
    "llama": ("lm_head",),
}


def read_model_type(model_dir: Path) -> str:
    """读取 `config.json` 的 model_type，并确认它是引擎能加载的架构。"""
    model_type = load_json_object(Path(model_dir) / "config.json").get("model_type")
    if model_type not in _IGNORE_BY_MODEL_TYPE:
        raise ValueError(f"离线量化只支持 model_type {tuple(_IGNORE_BY_MODEL_TYPE)}，实际为 {model_type!r}")
    return model_type


def quantization_ignore(model_type: str) -> list[str]:
    """返回该架构不量化的模块名或 `re:` 正则。"""
    return list(_IGNORE_BY_MODEL_TYPE[model_type])


def load_model(model_dir: Path, model_type: str) -> Any:
    """在 CPU 上按原 dtype 加载模型；需要校准时由 oneshot 流水线逐层调度。

    Qwen3.5 必须按 `Qwen3_5ForConditionalGeneration` 加载：`AutoModelForCausalLM` 会得到纯文本的
    `Qwen3_5ForCausalLM`，导出的权重键与 architectures 都不再是引擎认的 `model.language_model.*`。
    """
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    loader = AutoModelForImageTextToText if model_type == "qwen3_5" else AutoModelForCausalLM
    return loader.from_pretrained(str(model_dir), dtype="auto")


def checkpoint_digest(directory: Path) -> str:
    """按文件名排序的 (名称, sha256) 序列再取 sha256，作为本地 checkpoint 的内容版本。

    本地目录没有 Hub revision，只有权重与 config 的内容哈希能证明量化作用在哪份模型上。
    """
    directory = Path(directory)
    names = sorted(p.name for p in directory.glob("*.safetensors"))
    if not names:
        raise ValueError(f"没有 safetensors: {directory}")
    names.append("config.json")
    lines = "".join(f"{name}\t{sha256_file(directory / name)}\n" for name in names)
    return "sha256-files:" + hashlib.sha256(lines.encode("utf-8")).hexdigest()


def drop_non_linear_ignores(output: Path, model: torch.nn.Module) -> list[str]:
    """从产物 `quantization_config.ignore` 删去不是 `nn.Linear` 的模块名，返回被删的名字。

    compressed-tensors 0.17.1 的 `get_vllm_module_type` 为 MoE router 把类名含 "Gate" 的模块当作
    Linear，Qwen3.5 的 `Qwen3_5GatedDeltaNet` / `Qwen3_5RMSNormGated` 因此被写成“未量化的 Linear”。
    它们没有可量化的权重，写进 ignore 只会让 `compressed_tensors.py` 拒绝产物；且 loader 按前缀
    解释 ignore，留着 GDN 容器名可能把整层参数移出严格校验。上游不再误判时本函数不做修改。
    """
    config_path = Path(output) / "config.json"
    config = load_json_object(config_path)
    quant_config = config["quantization_config"]
    modules = dict(model.named_modules())
    kept, dropped = [], []
    for name in quant_config["ignore"]:
        module = modules.get(name)
        (dropped if module is not None and not isinstance(module, torch.nn.Linear) else kept).append(name)
    if dropped:
        quant_config["ignore"] = kept
        dump_canonical_json(config, config_path)
    return dropped


def quant_version(scheme: str, *, method: str = "gptq") -> str:
    """产物的量化工具链版本，格式沿用现有 FP8 产物的 `llmcompressor-<v>-compressed-tensors-<v>-<方法>`。"""
    return (
        f"llmcompressor-{package_version('llmcompressor')}"
        f"-compressed-tensors-{package_version('compressed-tensors')}-{method}-{SCHEMES[scheme].lower()}"
    )


def write_artifact_manifest(
    output: Path, source_model: str, source_revision: str, scheme: str, *, method: str = "gptq"
) -> None:
    """为产物目录写 `artifact_manifest.json`，引擎加载正式 W8A8 产物时会逐文件校验 size 与 sha256。

    必须在其它文件定稿后调用：登记目录下除自身外的全部文件，之后再改任何文件都会让加载失败。
    """
    output = Path(output)
    names = sorted(p.name for p in output.iterdir() if p.is_file() and p.name != ARTIFACT_MANIFEST_FILENAME)
    manifest = ArtifactManifest(
        model_version=f"{source_model}@{source_revision}",
        quant_version=quant_version(scheme, method=method),
        kernel_version=f"nano-vllm-opt-{scheme.replace('_', '-')}-v1",
        source_model=source_model,
        source_revision=source_revision,
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        files=build_artifact_files(output, names),
    )
    dump_canonical_json(manifest.to_json(), output / ARTIFACT_MANIFEST_FILENAME)


def check_output_dir(output_dir: str | Path) -> Path:
    """返回展开的输出路径；非空目录或已有普通文件一律拒绝，不删除或覆盖任何内容。"""
    output = Path(output_dir).expanduser()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"输出目录非空或不是目录，拒绝覆盖：{output}")
    return output
