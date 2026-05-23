#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Qwen3-4B GPTQ W4A16 量化脚本（llm-compressor）。

产出 ``compressed-tensors`` 标准 checkpoint，可由 vLLM 直接部署，也可由
nano-vllm 以 ``quantization="w4a16"`` 加载。

Marlin 友好配置：bits=4、group_size=128、sym=True、static act-order。
static act-order 只改变 GPTQ 求解顺序，保存前恢复原列序，因此推理无需运行时 g_idx。

用法：
    python scripts/quantize_qwen3_4b_gptq.py

前置：`uv sync --extra quant`。
"""

import os
import time

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# 输入原始 fp16 模型与输出量化目录
MODEL_ID = os.path.expanduser("~/huggingface/Qwen3-4B")
OUTPUT_DIR = os.path.expanduser("~/huggingface/Qwen3-4B-gptq-w4a16")

# 校准配置：wikitext-2 若干条长文本
N_CALIB_SAMPLES = 512
CALIB_SEQLEN = 1024


def prepare_calibration_dataset(tokenizer, nsamples=N_CALIB_SAMPLES, seqlen=CALIB_SEQLEN):
    """把 wikitext-2 train 连续切成定长且互不重叠的校准文本。"""
    from datasets import Dataset, load_dataset

    print("正在准备校准数据集（wikitext-2）...")
    # datasets 5.x 不再支持脚本式 `wikitext` repo，用 parquet 镜像 Salesforce/wikitext
    traindata = load_dataset(
        "Salesforce/wikitext", "wikitext-2-raw-v1", split="train", cache_dir="./cache"
    )
    ids = tokenizer("\n\n".join(traindata["text"]), add_special_tokens=False).input_ids
    samples = []
    for index in range(nsamples):
        chunk = ids[index * seqlen : (index + 1) * seqlen]
        if len(chunk) < seqlen:
            break
        samples.append(tokenizer.decode(chunk, skip_special_tokens=False))
    if not samples:
        raise RuntimeError("wikitext-2 train 无法组成一个完整校准样本")
    print(f"已准备 {len(samples)} 个校准样本")
    return Dataset.from_dict({"text": samples})


def main():
    import torch
    from llmcompressor import oneshot
    from llmcompressor.modifiers.gptq import GPTQModifier
    from transformers import AutoModelForCausalLM
    from transformers import AutoTokenizer

    print(f"===== Qwen3-4B GPTQ W4A16 量化 =====\n输入：{MODEL_ID}\n输出：{OUTPUT_DIR}")

    if os.path.exists(OUTPUT_DIR):
        print(f"输出目录已存在，跳过量化：{OUTPUT_DIR}")
        return

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    calibration_dataset = prepare_calibration_dataset(tokenizer)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype="auto",
        device_map="auto",
    )

    t0 = time.time()
    oneshot(
        model=model,
        tokenizer=tokenizer,
        dataset=calibration_dataset,
        recipe=GPTQModifier(
            targets="Linear",
            scheme="W4A16",
            ignore=["lm_head"],
            block_size=128,
            dampening_frac=0.01,
            actorder="static",
        ),
        num_calibration_samples=len(calibration_dataset),
        max_seq_length=CALIB_SEQLEN,
        batch_size=1,
        output_dir=OUTPUT_DIR,
    )
    print(f"量化完成，耗时：{time.time() - t0:.1f}s")
    print(f"已保存量化模型到：{OUTPUT_DIR}")
    print("输出目录为 compressed-tensors 标准格式")


if __name__ == "__main__":
    import logging

    logging.basicConfig(
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        level=logging.INFO,
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    main()
