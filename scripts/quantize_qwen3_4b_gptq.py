#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Qwen3-4B GPTQ W4A16 量化脚本（复用 GPTQModel）。

复用 LLM-Quantization/GPTQModel 的量化算法产出 Marlin 友好的 W4A16 checkpoint，
供 nano-vllm 以 quantization="w4a16" 加载。

Marlin 友好配置：bits=4, group_size=128, sym=True, desc_act=False。
（desc_act=False 让每组 scale 与列顺序对齐，Marlin 打包无需 act-order 重排。）

用法：
    python scripts/quantize_qwen3_4b_gptq.py

前置：装好 GPTQModel（本地源码，含 gptqmodel_ext）。见计划 Task 3。
"""

import os
import time

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# 输入原始 fp16 模型与输出量化目录
MODEL_ID = os.path.expanduser("~/huggingface/Qwen3-4B")
OUTPUT_DIR = os.path.expanduser("~/huggingface/Qwen3-4B-gptq-w4a16")

# 校准配置：wikitext-2 若干条长文本
N_CALIB_SAMPLES = 256
CALIB_SEQLEN = 1024


def prepare_calibration_dataset(tokenizer, nsamples=N_CALIB_SAMPLES, seqlen=CALIB_SEQLEN):
    """准备 wikitext-2 校准样本（GPTQModel.quantize 接收 tokenizer 输出的列表）。"""
    from datasets import load_dataset

    print("正在准备校准数据集（wikitext-2）...")
    # datasets 5.x 不再支持脚本式 `wikitext` repo，用 parquet 镜像 Salesforce/wikitext
    traindata = load_dataset(
        "Salesforce/wikitext", "wikitext-2-raw-v1", split="train", cache_dir="./cache"
    )
    # 过滤过短文本，保证每条能凑够 seqlen
    traindata = traindata.filter(lambda x: len(x["text"]) >= seqlen)

    actual = min(nsamples, len(traindata))
    if actual < nsamples:
        print(f"警告：可用样本 {actual} 少于请求的 {nsamples}")

    samples = [
        tokenizer(example["text"][:seqlen])
        for example in traindata.select(range(actual))
    ]
    print(f"已准备 {len(samples)} 个校准样本")
    return samples


def _patch_transformers_compat():
    """transformers 5.x 把 no_init_weights 从 modeling_utils 挪到 initialization；
    GPTQModel(dev) 仍按旧路径导入，这里补一个别名让其可导入。"""
    import transformers.modeling_utils as mu

    if not hasattr(mu, "no_init_weights"):
        from transformers.initialization import no_init_weights

        mu.no_init_weights = no_init_weights


def main():
    import torch  # noqa: F401 — 触发 CUDA 初始化，确保设备可用

    _patch_transformers_compat()
    from gptqmodel import GPTQModel, QuantizeConfig
    from transformers import AutoTokenizer

    print(f"===== Qwen3-4B GPTQ W4A16 量化 =====\n输入：{MODEL_ID}\n输出：{OUTPUT_DIR}")

    if os.path.exists(OUTPUT_DIR):
        print(f"输出目录已存在，跳过量化：{OUTPUT_DIR}")
        return

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    calibration_dataset = prepare_calibration_dataset(tokenizer)

    # Marlin 友好：对称 4bit、group 128、不做 act-order 重排
    quant_config = QuantizeConfig(
        bits=4,
        group_size=128,
        sym=True,
        desc_act=False,
        true_sequential=True,
        v2=False,
    )

    print(
        f"量化配置：bits={quant_config.bits}, group_size={quant_config.group_size}, "
        f"sym={quant_config.sym}, desc_act={quant_config.desc_act}"
    )

    model = GPTQModel.load(MODEL_ID, quant_config)

    t0 = time.time()
    model.quantize(calibration_dataset, batch_size=1)
    print(f"量化完成，耗时：{time.time() - t0:.1f}s")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model.save(OUTPUT_DIR)
    print(f"已保存量化模型到：{OUTPUT_DIR}")
    print("输出目录应含量化 safetensors + quantize_config.json")


if __name__ == "__main__":
    import logging

    logging.basicConfig(
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        level=logging.INFO,
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    main()
