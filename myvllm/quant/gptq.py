"""离线 GPTQ：用 llm-compressor 生成引擎可加载的 W8A8 INT8 / FP8 compressed-tensors 产物。

本模块负责 GPTQ recipe 与校准流程；架构加载和产物血缘工具共用 `common.py`。
Hessian 求解复用 llm-compressor，不在此实现。可选工具链 llmcompressor / datasets 在执行时导入；
transformers 属于引擎原有依赖。产物只覆盖引擎的两条加载血缘（见 `scheme.FORMAT_TO_EXECUTION_PLAN`），不产出 INT4。

用法（在另装 llm-compressor 的量化环境中）：

    python -m myvllm.quant.gptq --scheme w8a8_int8 --output ~/huggingface/Qwen3.5-4B-GPTQ-INT8
    python -m myvllm.quant.gptq --scheme w8a8_fp8 --output ~/huggingface/Qwen3.5-4B-GPTQ-FP8
"""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from myvllm.quant.artifact import CALIBRATION_MANIFEST_FILENAME, check_integer, dump_canonical_json
from myvllm.quant.common import (
    DEFAULT_MODEL,
    SCHEMES,
    check_output_dir,
    checkpoint_digest,
    drop_non_linear_ignores,
    load_model,
    quantization_ignore,
    read_model_type,
    write_artifact_manifest,
)
from myvllm.quant.smoothquant import build_calibration_manifest

CALIB_DATASET_NAME = "Salesforce/wikitext:wikitext-2-raw-v1:train"
# 社区 W8A8 配方的校准规模；校准取 train split，与 PPL 评测的 test split 不重叠。
CALIB_SAMPLES = 512
CALIB_SEQLEN = 1024

# llm-compressor 默认 SmoothQuant 映射只适用于 RMSNorm 为 `x * w` 且层命名标准的模型；
# Qwen3.5 是 `x * (1 + w)` 且含 GDN 层，没有对应映射。
_SMOOTHABLE_MODEL_TYPES = ("qwen3", "llama")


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


def quantize_gptq(
    model: Any,
    tokenizer: Any,
    dataset: Any,
    output_dir: str | Path,
    max_seq_length: int,
    *,
    scheme: str = "w8a8_int8",
    ignore: list[str] | tuple[str, ...] = ("lm_head",),
    smoothing_strength: float | None = None,
    batch_size: int | None = None,
) -> Any:
    """对已加载模型运行 GPTQ，可选先应用 SmoothQuant。

    Args:
        model: 调用方持有的模型；上游会原地修改其参数。
        tokenizer: 与模型及校准数据匹配的 tokenizer。
        dataset: 带长度的非空校准集；原样交给 oneshot，不重新分词或采样。
        output_dir: 不存在或为空的输出目录，写出标准 compressed-tensors。
        max_seq_length: 正整数校准序列长度。
        scheme: `SCHEMES` 的键，即引擎 `Config.quantization` 的取值。
        ignore: 不量化的模块名或 `re:` 正则，必须包含 `lm_head`。
        smoothing_strength: None 表示不平滑，否则先执行强度在 [0, 1] 内的 SmoothQuant。
        batch_size: 正整数或 None；None 保持上游默认值，不显式覆盖。

    Returns:
        oneshot 返回的量化模型。

    Raises:
        ValueError: 不支持的方案、非法校准参数或非空输出目录。
        ImportError: 执行时缺少 llmcompressor；不降级为 RTN。
    """
    if scheme not in SCHEMES:
        raise ValueError(f"GPTQ 只支持 {tuple(SCHEMES)}，实际为 {scheme!r}")
    if "lm_head" not in ignore:
        raise ValueError("lm_head 不量化，ignore 必须包含 'lm_head'")
    if not isinstance(max_seq_length, int) or isinstance(max_seq_length, bool) or max_seq_length <= 0:
        raise ValueError("max_seq_length 必须为正整数")
    if len(dataset) == 0:
        raise ValueError("GPTQ 校准集不能为空")
    if batch_size is not None and (
        not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0
    ):
        raise ValueError("batch_size 必须为正整数或 None")
    if smoothing_strength is not None and (
        isinstance(smoothing_strength, bool)
        or not isinstance(smoothing_strength, (int, float))
        or not 0.0 <= smoothing_strength <= 1.0
    ):
        raise ValueError("smoothing_strength 必须在 [0, 1] 内或为 None")
    output = check_output_dir(output_dir)

    from llmcompressor import oneshot
    from llmcompressor.modifiers.gptq import GPTQModifier

    modifier = GPTQModifier(targets="Linear", scheme=SCHEMES[scheme], ignore=list(ignore))
    recipe = modifier
    if smoothing_strength is not None:
        from llmcompressor.modifiers.transform.smoothquant import SmoothQuantModifier

        recipe = [SmoothQuantModifier(smoothing_strength=smoothing_strength), modifier]

    kwargs = {} if batch_size is None else {"batch_size": batch_size}
    return oneshot(
        model=model,
        tokenizer=tokenizer,
        dataset=dataset,
        recipe=recipe,
        num_calibration_samples=len(dataset),
        max_seq_length=max_seq_length,
        output_dir=str(output),
        **kwargs,
    )


def run_gptq(
    source: Path,
    output: Path,
    *,
    scheme: str,
    num_samples: int = CALIB_SAMPLES,
    seq_len: int = CALIB_SEQLEN,
    seed: int = 0,
    smoothing_strength: float | None = None,
    method: str | None = None,
    alpha: float | None = None,
) -> None:
    """从模型目录到量化产物的完整流程，并在产物目录写入校准 manifest 与 artifact manifest。

    Args:
        source: 原精度（或已 SmoothQuant 折叠的）HF checkpoint 目录。
        output: 不存在或为空的输出目录。
        scheme: `SCHEMES` 的键。
        num_samples: 校准片段数。
        seq_len: 每条片段的 token 数。
        seed: llm-compressor 用全局 RNG 的 RandomSampler 打乱样本，固定种子才能按 manifest 回放；
            这里取全部样本，种子只影响顺序，进而影响浮点累加的舍入。
        smoothing_strength: 交给 llm-compressor 的 SmoothQuant 强度；只支持 `x * w` RMSNorm 的架构。
        method: manifest 的 method；None 时按是否平滑取默认值。调用方对已折叠的 checkpoint 传入折叠来源。
        alpha: manifest 的 alpha；smoothing_strength 非 None 时以它为准。

    Raises:
        ValueError: 架构、方案、平滑强度或输出目录不合法。
    """
    source, output = Path(source).expanduser(), check_output_dir(output)
    if scheme not in SCHEMES:
        raise ValueError(f"GPTQ 只支持 {tuple(SCHEMES)}，实际为 {scheme!r}")
    for name, value in (("num_samples", num_samples), ("seq_len", seq_len)):
        check_integer(name, value, ValueError, minimum=1)
    check_integer("seed", seed, ValueError)
    model_type = read_model_type(source)
    if smoothing_strength is not None:
        if model_type not in _SMOOTHABLE_MODEL_TYPES:
            raise ValueError(f"model_type {model_type!r} 没有可用的 SmoothQuant 映射，不能设置 smoothing_strength")
        method, alpha = method or "llmc-smoothquant+gptq", smoothing_strength
    method = method or "gptq"

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(source))
    dataset, fingerprint = build_calibration_dataset(tokenizer, num_samples, seq_len)
    print(f"[gptq] {source} → {output}：{scheme}，校准 {len(dataset)} 条 × {seq_len} token，method={method}", flush=True)
    model = load_model(source, model_type)
    torch.manual_seed(seed)
    quantize_gptq(
        model,
        tokenizer,
        dataset,
        output,
        seq_len,
        scheme=scheme,
        ignore=quantization_ignore(model_type),
        smoothing_strength=smoothing_strength,
    )
    source_revision = checkpoint_digest(source)
    # oneshot 原地修改 model，用它的模块类型核对导出的 ignore
    dropped = drop_non_linear_ignores(output, model)
    if dropped:
        print(f"[gptq] 从 ignore 删去 {len(dropped)} 个非 Linear 模块名，如 {dropped[0]}", flush=True)
    manifest = build_calibration_manifest(
        method=method,
        alpha=alpha,
        dataset_name=CALIB_DATASET_NAME,
        dataset_fingerprint=fingerprint,
        num_samples=len(dataset),
        seq_len=seq_len,
        seed=seed,
        source_model=str(source.resolve()),
        source_revision=source_revision,
    )
    dump_canonical_json(manifest.to_json(), output / CALIBRATION_MANIFEST_FILENAME)
    write_artifact_manifest(output, str(source.resolve()), source_revision, scheme)
    print(f"[gptq] 写出 {output}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GPTQ 生成引擎可加载的 W8A8 INT8 / FP8 compressed-tensors 产物")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help=f"源模型目录，默认 {DEFAULT_MODEL}")
    parser.add_argument("--output", type=Path, required=True, help="输出目录，必须不存在或为空")
    parser.add_argument("--scheme", required=True, choices=tuple(SCHEMES))
    parser.add_argument("--calib-samples", type=int, default=CALIB_SAMPLES)
    parser.add_argument("--calib-seqlen", type=int, default=CALIB_SEQLEN)
    parser.add_argument("--seed", type=int, default=0, help="校准样本顺序的随机种子，写入 manifest")
    parser.add_argument("--smoothing-strength", type=float, default=None, help="先做 SmoothQuant；Qwen3.5 不支持")
    args = parser.parse_args(argv)
    if args.calib_samples <= 0 or args.calib_seqlen <= 0:
        parser.error("校准样本数与序列长度必须为正")
    run_gptq(
        args.model,
        args.output,
        scheme=args.scheme,
        num_samples=args.calib_samples,
        seq_len=args.calib_seqlen,
        seed=args.seed,
        smoothing_strength=args.smoothing_strength,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
