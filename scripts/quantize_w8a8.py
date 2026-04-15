"""按 llm-compressor 社区配方做 Qwen3 W8A8：SmoothQuant 折叠 + GPTQ 权重量化。

与 Task 3 初版的区别只有一处，但那一处是决定性的：**权重用 GPTQ 而不是 RTN**。

社区配方（`ramblingpolymath/Qwen3-4B-W8A8`，llm-compressor 官方 example）：

    SmoothQuantModifier(smoothing_strength=0.8)
    GPTQModifier(targets="Linear", scheme="W8A8", ignore=["lm_head"])

平滑点严格对齐 llm-compressor 的 `DEFAULT_SMOOTHQUANT_MAPPINGS`，**只有两处**：

    q/k/v    <- input_layernorm
    gate/up  <- post_attention_layernorm

不含 `down_proj` 与 `o_proj`——llm-compressor 的默认映射也不含。

为什么 GPTQ 是关键：alpha 越大，越多量化难度从激活被搬到权重。GPTQ 用 Hessian 做误差
补偿，把这笔账擦掉，所以 alpha=0.8 对社区成立；RTN 全额付账，实测 alpha=0.8 在 RTN 路径上
只收回 13% 的掉点，远不如 0.70。这个脚本就是要验证换成 GPTQ 后社区取值能否成立。

阶段：

    smooth   从源 checkpoint 流式折叠 alpha，写出一份 FP checkpoint
    smooth-reference  从 LLMC checkpoint 恢复其实际 scale，再用我们的 fold 写出 FP checkpoint
    gptq     用 llm-compressor GPTQModifier(W8A8) 量化那份 checkpoint
    convert  compressed-tensors 可由 nano-vllm 直接加载，无需重新量化
    eval     用 fake-quant oracle 测 corpus PPL

用法：
    python scripts/quantize_w8a8.py --alpha 0.8 --work-dir ~/huggingface/w8a8-community
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

import torch

from myvllm.quant.smoothquant import (
    SMOOTH_GROUPS,
    compute_smooth_scale,
    fold_rmsnorm_linears,
)


def _source_readers(source_dir: Path):
    """打开源 checkpoint 的全部分片，返回 (weight_map, 文件名 -> safetensors 句柄)。

    同时支持分片布局（带 `model.safetensors.index.json`）与单文件小模型两种。
    """
    from safetensors import safe_open

    index_path = source_dir / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    else:
        single = source_dir / "model.safetensors"
        if not single.is_file():
            raise SystemExit(
                f"源 checkpoint 既没有 {index_path.name} 也没有 {single.name}: {source_dir}"
            )
        with safe_open(single, framework="pt") as handle:
            weight_map = {name: single.name for name in handle.keys()}
    handles = {
        filename: safe_open(source_dir / filename, framework="pt")
        for filename in sorted(set(weight_map.values()))
    }
    return weight_map, handles

_DATA_DIR = _REPO_ROOT / "docs" / "superpowers" / "results" / "data" / "stage3"
_ABSMAX = _DATA_DIR / "smoothquant-absmax.safetensors"

# 社区配方的校准规模。数据集换成本地 wikitext-2 train：ultrachat_200k 在本机拉不下来
# （HF 流式访问超时），而校准集与评测集（test/validation）不重叠这一条仍然成立。
CALIB_SAMPLES = 512
CALIB_SEQLEN = 1024

_AUX_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "generation_config.json",
    "special_tokens_map.json",
    "config.json",
)


def stage_smooth(source: Path, output: Path, alpha: float) -> None:
    """按社区映射折叠 SmoothQuant，写出一份仍是 FP 的 checkpoint。

    只折 `SMOOTH_GROUPS` 里的两组（attn / mlp），与 llm-compressor 默认映射一致。
    逐层流式读写，峰值只有一层权重——12GB 卡上放不下第二份 7.5GB FP 副本。
    """
    from safetensors.torch import save_file

    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"输出目录非空，拒绝覆盖: {output}")
    output.mkdir(parents=True, exist_ok=True)

    absmax = _load_absmax()
    weight_map, handles = _source_readers(source)
    read = lambda name: handles[weight_map[name]].get_tensor(name)  # noqa: E731

    layer_ids = sorted(
        {
            int(n.split(".")[2])
            for n in weight_map
            if n.startswith("model.layers.") and n.split(".")[2].isdigit()
        }
    )
    tensors: dict[str, torch.Tensor] = {}
    for name in weight_map:
        if not name.startswith("model.layers."):
            tensors[name] = read(name)

    folded = 0
    for layer_id in layer_ids:
        prefix = f"model.layers.{layer_id}."
        local = {
            n[len(prefix) :]: read(n) for n in weight_map if n.startswith(prefix)
        }
        for group, (norm_name, linear_names) in SMOOTH_GROUPS.items():
            scale = compute_smooth_scale(
                absmax[f"L{layer_id}.{group}.act"],
                absmax[f"L{layer_id}.{group}.weight"],
                alpha=alpha,
            )
            fold_rmsnorm_linears(
                local[norm_name + ".weight"],
                [local[n + ".weight"] for n in linear_names],
                scale,
            )
            folded += 1
        for suffix, tensor in local.items():
            tensors[prefix + suffix] = tensor
        print(f"  折叠层 {layer_id}", flush=True)

    save_file(tensors, output / "model.safetensors", metadata={"format": "pt"})
    for name in _AUX_FILES:
        if (source / name).is_file():
            shutil.copyfile(source / name, output / name)
    print(f"[smooth] alpha={alpha}，折叠 {folded} 组，写出 {output}")


def recover_reference_scale(
    source_norm: torch.Tensor, reference_norm: torch.Tensor
) -> torch.Tensor:
    """由 ``gamma_source / gamma_smoothed`` 恢复 checkpoint 实际使用的 scale。"""
    if source_norm.ndim != 1 or reference_norm.shape != source_norm.shape:
        raise ValueError(
            "源与参考 RMSNorm 权重必须是相同形状的一维张量："
            f"{tuple(source_norm.shape)} vs {tuple(reference_norm.shape)}"
        )
    scale = source_norm.float() / reference_norm.float()
    if not bool(torch.isfinite(scale).all()) or not bool((scale > 0).all()):
        raise ValueError("从参考 RMSNorm 恢复出的 scale 必须全部有限且为正")
    return scale


def stage_smooth_reference(source: Path, reference: Path, output: Path) -> None:
    """使用 LLMC checkpoint 的实际 scale 执行本项目 fold，形成严格单变量对比。"""
    from safetensors.torch import save_file

    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"输出目录非空，拒绝覆盖: {output}")
    output.mkdir(parents=True, exist_ok=True)

    weight_map, handles = _source_readers(source)
    reference_map, reference_handles = _source_readers(reference)

    def read(name: str) -> torch.Tensor:
        return handles[weight_map[name]].get_tensor(name)

    def read_reference(name: str) -> torch.Tensor:
        return reference_handles[reference_map[name]].get_tensor(name)

    layer_ids = sorted(
        {
            int(name.split(".")[2])
            for name in weight_map
            if name.startswith("model.layers.") and name.split(".")[2].isdigit()
        }
    )
    tensors = {
        name: read(name) for name in weight_map if not name.startswith("model.layers.")
    }
    folded = 0
    for layer_id in layer_ids:
        prefix = f"model.layers.{layer_id}."
        local = {
            name[len(prefix) :]: read(name)
            for name in weight_map
            if name.startswith(prefix)
        }
        for _group, (norm_name, linear_names) in SMOOTH_GROUPS.items():
            norm_key = prefix + norm_name + ".weight"
            scale = recover_reference_scale(read(norm_key), read_reference(norm_key))
            fold_rmsnorm_linears(
                local[norm_name + ".weight"],
                [local[name + ".weight"] for name in linear_names],
                scale,
            )
            if not torch.equal(
                local[norm_name + ".weight"], read_reference(norm_key)
            ):
                raise RuntimeError(
                    f"{norm_key} 未逐位复现参考 fold，拒绝进入 GPTQ"
                )
            folded += 1
        for suffix, tensor in local.items():
            tensors[prefix + suffix] = tensor
        print(f"  参考 scale 折叠层 {layer_id}", flush=True)

    save_file(tensors, output / "model.safetensors", metadata={"format": "pt"})
    for name in _AUX_FILES:
        if (source / name).is_file():
            shutil.copyfile(source / name, output / name)
    (output / "smooth-reference.json").write_text(
        json.dumps(
            {"reference": str(reference), "folded_groups": folded},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[smooth-reference] 折叠 {folded} 组，写出 {output}")


def _load_absmax() -> dict:
    from safetensors.torch import load_file

    if not _ABSMAX.is_file():
        raise SystemExit(
            f"缺少校准统计 {_ABSMAX}（应随仓库提交）；smooth 阶段消费这份逐输入通道 absmax，"
            "默认 oneshot 阶段则由 llm-compressor 自行采集，不依赖它"
        )
    return load_file(_ABSMAX)


def _calibration_rows(tokenizer, num_samples: int, seqlen: int):
    """wikitext-2 train 的定长片段，作为 GPTQ 的校准集。"""
    from datasets import load_dataset

    data = load_dataset(
        "Salesforce/wikitext",
        "wikitext-2-raw-v1",
        split="train",
        cache_dir=str(_REPO_ROOT / "cache"),
    )
    ids = tokenizer("\n\n".join(data["text"])).input_ids
    rows = []
    for index in range(num_samples):
        chunk = ids[index * seqlen : (index + 1) * seqlen]
        if len(chunk) < seqlen:
            break
        rows.append(
            {
                "input_ids": torch.tensor(chunk),
                "attention_mask": torch.ones(len(chunk), dtype=torch.long),
            }
        )
    if not rows:
        raise SystemExit("校准语料不足")
    return rows


def stage_gptq(folded: Path, output: Path, num_samples: int, seqlen: int) -> None:
    """llm-compressor GPTQ W8A8，对齐社区 scheme。

    `group_size=-1` 就是 channelwise（每个输出通道一个 scale），与社区 `scheme="W8A8"`
    的 static per-channel 权重 scale 一致；`lm_head` 默认不量化，也与 `ignore=["lm_head"]` 一致。
    """
    from datasets import Dataset
    from llmcompressor import oneshot
    from llmcompressor.modifiers.gptq import GPTQModifier
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"输出目录非空，拒绝覆盖: {output}")

    tokenizer = AutoTokenizer.from_pretrained(str(folded))
    rows = _calibration_rows(tokenizer, num_samples, seqlen)
    calib = Dataset.from_dict(
        {"text": [tokenizer.decode(row["input_ids"]) for row in rows]}
    )
    print(f"[gptq] 校准 {len(calib)} 条 × {seqlen} token", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        str(folded), dtype="auto", device_map="auto"
    )
    oneshot(
        model=model,
        tokenizer=tokenizer,
        dataset=calib,
        recipe=GPTQModifier(targets="Linear", scheme="W8A8", ignore=["lm_head"]),
        num_calibration_samples=len(calib),
        max_seq_length=seqlen,
        batch_size=1,
        output_dir=str(output),
    )
    print(f"[gptq] 写出 {output}")


def _calibration_dataset(tokenizer, num_samples: int, seqlen: int):
    """预分词的校准集。

    直接给 `input_ids`，不走「切 token → decode 成文本 → 再分词」那一圈：
    decode 不是分词的逆运算，绕一圈会让实际喂进模型的 token 与我们记录的不是同一批，
    校准指纹也就失去意义。
    """
    from datasets import Dataset

    rows = _calibration_rows(tokenizer, num_samples, seqlen)
    return Dataset.from_dict(
        {
            "input_ids": [row["input_ids"].tolist() for row in rows],
            "attention_mask": [row["attention_mask"].tolist() for row in rows],
        }
    )


def stage_oneshot(source: Path, output: Path, alpha: float,
                  num_samples: int, seqlen: int) -> None:
    """社区原样配方：SmoothQuant + GPTQ 一次 oneshot 跑完，直接作用于原始 checkpoint。

    与 `smooth`+`gptq` 两段式的区别：平滑的激活统计由 llm-compressor 自己在校准中采集，
    平滑点用它的 `DEFAULT_SMOOTHQUANT_MAPPINGS`（q/k/v ← input_layernorm、
    gate/up ← post_attention_layernorm，不含 down_proj/o_proj）。这条路才是社区配方本身，
    不掺我们自己的折叠实现。
    """
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import GPTQModifier
    from llmcompressor.modifiers.transform.smoothquant import SmoothQuantModifier
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"输出目录非空，拒绝覆盖: {output}")

    tokenizer = AutoTokenizer.from_pretrained(str(source))
    calib = _calibration_dataset(tokenizer, num_samples, seqlen)
    print(f"[oneshot] 校准 {len(calib)} 条 × {seqlen} token，alpha={alpha}", flush=True)

    # 在 CPU 上加载，由 oneshot 的 sequential 流水线逐层搬上 GPU：
    # 12GB 卡放不下 7.6GB 权重 + GPTQ 的 Hessian（down_proj 的 9728² FP32 就有 0.38GB）
    model = AutoModelForCausalLM.from_pretrained(str(source), dtype="auto")
    oneshot(
        model=model,
        tokenizer=tokenizer,
        dataset=calib,
        recipe=[
            SmoothQuantModifier(smoothing_strength=alpha),
            GPTQModifier(targets="Linear", scheme="W8A8", ignore=["lm_head"]),
        ],
        num_calibration_samples=len(calib),
        max_seq_length=seqlen,
        output_dir=str(output),
    )
    print(f"[oneshot] 写出 {output}")


def stage_inspect(gptq_dir: Path) -> None:
    """打印 GPTQ 产物的张量布局，供 convert 阶段确认解包方式。"""
    from safetensors import safe_open

    shards = sorted(gptq_dir.glob("*.safetensors"))
    if not shards:
        raise SystemExit(f"没有 safetensors: {gptq_dir}")
    with safe_open(shards[0], framework="pt") as handle:
        keys = sorted(handle.keys())
        layer0 = [k for k in keys if ".layers.0." in k]
        for key in layer0[:14]:
            sl = handle.get_slice(key)
            print(f"  {key:60s} {sl.get_shape()} {sl.get_dtype()}")
    print(f"  张量总数(首分片) {len(keys)}")
    cfg = json.loads((gptq_dir / "config.json").read_text())
    print("  quantization_config:", json.dumps(cfg.get("quantization_config", {}), ensure_ascii=False)[:400])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path,
                        default=Path("~/huggingface/Qwen3-4B").expanduser())
    parser.add_argument("--work-dir", type=Path,
                        default=Path("~/huggingface/w8a8-community").expanduser())
    parser.add_argument("--alpha", type=float, default=0.8)
    parser.add_argument(
        "--smooth-reference",
        type=Path,
        default=None,
        help="LLMC 已平滑 checkpoint；smooth-reference 阶段从中恢复实际 scale",
    )
    parser.add_argument("--stages", default="oneshot,inspect")
    parser.add_argument("--calib-samples", type=int, default=CALIB_SAMPLES)
    parser.add_argument("--calib-seqlen", type=int, default=CALIB_SEQLEN)
    args = parser.parse_args()

    work = Path(os.path.expanduser(str(args.work_dir)))
    folded = work / f"folded-a{args.alpha}"
    gptq_dir = work / f"gptq-a{args.alpha}"
    oneshot_dir = work / f"llmc-a{args.alpha}"
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]

    if "oneshot" in stages:
        stage_oneshot(Path(os.path.expanduser(str(args.source))), oneshot_dir,
                      args.alpha, args.calib_samples, args.calib_seqlen)
    if "smooth" in stages:
        stage_smooth(Path(os.path.expanduser(str(args.source))), folded, args.alpha)
    if "smooth-reference" in stages:
        if args.smooth_reference is None:
            raise SystemExit("smooth-reference 阶段必须传 --smooth-reference")
        stage_smooth_reference(
            Path(os.path.expanduser(str(args.source))),
            Path(os.path.expanduser(str(args.smooth_reference))),
            folded,
        )
    if "gptq" in stages:
        stage_gptq(folded, gptq_dir, args.calib_samples, args.calib_seqlen)
    if "inspect" in stages:
        stage_inspect(oneshot_dir if "oneshot" in stages else gptq_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
