"""从本地 HF checkpoint 导出 W8A8 FP8 权重，记录源模型、配方和校准数据。"""

import argparse
import hashlib
import json
from datetime import UTC, datetime
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any

import torch

from myvllm.config import DEFAULT_CALIB_SAMPLES, DEFAULT_CALIB_SEED, DEFAULT_CALIB_SEQLEN, DEFAULT_QUANT_METHOD
from quant.manifest import (
    ARTIFACT_MANIFEST_FILENAME,
    CALIBRATION_MANIFEST_FILENAME,
    ArtifactManifest,
    CalibrationManifest,
    build_artifact_files,
    check_integer,
    dump_canonical_json,
    load_json_object,
    sha256_file,
)
from quant.recipes import SCHEMES, check_output_dir, quantization_ignore, quantize_gptq, quantize_rtn
from quant.smoothquant import FOLDABLE_MODEL_TYPES

DEFAULT_MODEL = Path("~/huggingface/Qwen3.5-4B").expanduser()
CALIB_DATASET_NAME = "Salesforce/wikitext:wikitext-2-raw-v1:train"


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


def build_calibration_dataset(tokenizer: Any, num_samples: int, seq_len: int) -> tuple[Any, str]:
    """WikiText-2 train 拼接后切成定长片段，返回预分词数据集与其指纹。

    直接给 `input_ids`，不走「切 token → decode → 再分词」：decode 不是分词的逆运算，绕一圈后
    实际喂进模型的 token 与记录的不是同一批。指纹是全部 token id 紧凑 JSON 的 sha256。

    Raises:
        ValueError: 语料不足 `num_samples` 条完整片段。
    """
    from datasets import Dataset, load_dataset

    data = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    ids = tokenizer("\n\n".join(data["text"])).input_ids
    if len(ids) < num_samples * seq_len:
        raise ValueError(f"校准语料只有 {len(ids)} token，不足 {num_samples} × {seq_len}")
    input_ids = [ids[i * seq_len : (i + 1) * seq_len] for i in range(num_samples)]
    fingerprint = hashlib.sha256(json.dumps(input_ids, separators=(",", ":")).encode("utf-8")).hexdigest()
    dataset = Dataset.from_dict({"input_ids": input_ids, "attention_mask": [[1] * seq_len for _ in input_ids]})
    return dataset, fingerprint


def quantize(
    source: str | Path,
    output: str | Path,
    *,
    scheme: str,
    method: str | None = None,
    num_samples: int | None = None,
    seq_len: int | None = None,
    seed: int | None = None,
    smoothing_strength: float | None = None,
    calibration_method: str | None = None,
    alpha: float | None = None,
) -> None:
    """RTN 无需校准。GPTQ 可先平滑，也可用 calibration_method 和 alpha 登记已折叠权重的来源。"""
    method = DEFAULT_QUANT_METHOD if method is None else method
    if scheme not in SCHEMES or method not in ("rtn", "gptq"):
        raise ValueError(f"不支持的量化方案或方法: {scheme!r}, {method!r}")
    if method == "rtn" and any(
        v is not None for v in (num_samples, seq_len, seed, smoothing_strength, calibration_method, alpha)
    ):
        raise ValueError("RTN 不使用校准数据或平滑参数")

    source, output = Path(source).expanduser(), check_output_dir(output)
    model_type = load_json_object(source / "config.json").get("model_type")
    ignore = quantization_ignore(model_type)
    if smoothing_strength is not None and model_type not in FOLDABLE_MODEL_TYPES:
        raise ValueError(f"model_type {model_type!r} 没有可用的 SmoothQuant 映射")

    from transformers import AutoTokenizer

    if method == "gptq":
        num_samples = DEFAULT_CALIB_SAMPLES if num_samples is None else num_samples
        seq_len = DEFAULT_CALIB_SEQLEN if seq_len is None else seq_len
        seed = DEFAULT_CALIB_SEED if seed is None else seed
        check_integer("num_samples", num_samples, ValueError, minimum=1)
        check_integer("seq_len", seq_len, ValueError, minimum=1)
        check_integer("seed", seed, ValueError)

    tokenizer = AutoTokenizer.from_pretrained(str(source))
    print(f"[{method}] {source} → {output}：{scheme}", flush=True)
    if method == "gptq":
        dataset, fingerprint = build_calibration_dataset(tokenizer, num_samples, seq_len)
        model = load_model(source, model_type)
        torch.manual_seed(seed)
        quantize_gptq(
            model,
            tokenizer,
            dataset,
            output,
            seq_len,
            scheme=scheme,
            ignore=ignore,
            smoothing_strength=smoothing_strength,
        )
    else:
        model = load_model(source, model_type)
        quantize_rtn(model, tokenizer, output, scheme=scheme, ignore=ignore)

    drop_non_linear_ignores(output, model)
    source_model = str(source.resolve())
    revision = checkpoint_digest(source)
    if method == "gptq":
        fold_alpha = smoothing_strength if smoothing_strength is not None else alpha
        calibration = CalibrationManifest(
            method=calibration_method or ("llmc-smoothquant+gptq" if smoothing_strength is not None else "gptq"),
            alpha=float(fold_alpha) if fold_alpha is not None else None,
            dataset_name=CALIB_DATASET_NAME,
            dataset_fingerprint=fingerprint,
            num_samples=len(dataset),
            seq_len=seq_len,
            seed=seed,
            source_model=source_model,
            source_revision=revision,
            created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        )
        dump_canonical_json(calibration.to_json(), output / CALIBRATION_MANIFEST_FILENAME)
    # config 与校准记录都定稿后再计算产物哈希。
    write_artifact_manifest(output, source_model, revision, scheme, method=method)


def main(argv: list[str] | None = None) -> int:
    """解析统一量化 CLI；--help 无需可选量化工具链 llmcompressor / datasets。"""
    parser = argparse.ArgumentParser(description="导出 W8A8 FP8 权重，激活使用动态 per-token 量化")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help=f"源模型目录，默认 {DEFAULT_MODEL}")
    parser.add_argument("--output", type=Path, required=True, help="输出目录，必须不存在或为空")
    parser.add_argument("--scheme", required=True, choices=tuple(SCHEMES))
    parser.add_argument("--method", choices=("rtn", "gptq"), help=f"默认 {DEFAULT_QUANT_METHOD}")
    parser.add_argument("--calib-samples", type=int, help=f"仅 GPTQ，默认 {DEFAULT_CALIB_SAMPLES}")
    parser.add_argument("--calib-seqlen", type=int, help=f"仅 GPTQ，默认 {DEFAULT_CALIB_SEQLEN}")
    parser.add_argument("--seed", type=int, help=f"仅 GPTQ，默认 {DEFAULT_CALIB_SEED}")
    parser.add_argument("--smoothing-strength", type=float, help="GPTQ 前应用 SmoothQuant；限 Qwen3 和 Llama")
    args = parser.parse_args(argv)
    quantize(
        args.model,
        args.output,
        scheme=args.scheme,
        method=args.method,
        num_samples=args.calib_samples,
        seq_len=args.calib_seqlen,
        seed=args.seed,
        smoothing_strength=args.smoothing_strength,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
