"""把 Qwen3-4B 的 fp16 权重用 RTN 量化成 GPTQ v1 格式的 W4A16 checkpoint。

不依赖 GPTQModel——量化与打包全部转调 myvllm.quant.rtn，本脚本只做目录遍历、
张量分派与写盘。产物格式与 GPTQModel 7.3.1 的 FORMAT.GPTQ 默认输出一致，
可被 nano-vllm 的 quantization="w4a16" 直接加载。

用法：
    .venv/bin/python scripts/rtn_quant.py
    .venv/bin/python scripts/rtn_quant.py --src ... --dst ... --group-size 32 --force

RTN 全程在 CPU 上做，不占显存。内存峰值约等于一个分片的大小：源张量量化完
立刻被打包结果替换，不会同时持有 fp16 与量化两份全模型。
"""

import argparse
import json
import os
import shutil
import sys
from glob import glob
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from myvllm.quant.rtn import (
    make_g_idx,
    make_qzeros_v1_sym,
    pack_int4_gptq,
    quantize_group_sym,
)

# 默认值；命令行可覆盖（见 parse_args，__main__ 里回写这几个全局量）
SRC = os.path.expanduser("~/huggingface/Qwen3-4B")
DST = os.path.expanduser("~/huggingface/Qwen3-4B-rtn-w4a16")
G_SIZE = 128
FORCE = False

# 只量化这七类投影；embed_tokens、各 norm、lm_head 一律原样透传
QUANT_SUFFIXES = (
    "q_proj.weight",
    "k_proj.weight",
    "v_proj.weight",
    "o_proj.weight",
    "gate_proj.weight",
    "up_proj.weight",
    "down_proj.weight",
)

# 存在则复制的附带文件
SIDE_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
)


def quantize_one(w: torch.Tensor) -> dict[str, torch.Tensor]:
    """(N, K) fp16/bf16 权重 → GPTQ v1 的四个张量。

    不在这里 .float()：quantize_group_sym 内部转置时会一并升精度，提前升会白白
    多一份全尺寸 fp32 副本（down_proj 这种形状是 100MB），且整体慢三成。
    """
    n, k = w.shape
    q, scales = quantize_group_sym(w, G_SIZE)
    return {
        "qweight": pack_int4_gptq(q),
        "scales": scales,
        "qzeros": make_qzeros_v1_sym(k, n, G_SIZE),
        "g_idx": make_g_idx(k, G_SIZE),
    }


def quant_config_dict() -> dict:
    """按 GPTQModel 7.3.1 的字段描述量化配置。

    不写旧版的 meta.v2 / v2_alpha——那是旧版 GPTQ v2 算法的开关，7.3.1 已无此字段，
    且与 checkpoint 格式无关。
    """
    return {
        "bits": 4,
        "group_size": G_SIZE,
        "desc_act": False,
        "sym": True,
        "lm_head": False,
        "quant_method": "gptq",
        "checkpoint_format": "gptq",
        "pack_dtype": "int32",
        "meta": {"quantizer": ["nano-vllm-rtn"]},
    }


def write_configs() -> None:
    """量化配置要落两处，缺一处就有一类消费方读不到。

    quantize_config.json —— GPTQModel 自己认这个（QUANT_CONFIG_FILENAME_COMPAT
    里排第一），nano-vllm 也不依赖 config.json。

    config.json 的 quantization_config 字段 —— transformers 只看这里，读不到就
    把模型当 fp16 加载，投影层参数名对不上直接崩。参照 checkpoint（GPTQModel 产出）
    两处都写了，我们只写前者，所以产物在 transformers 生态里其实是加载不了的。
    """
    cfg = quant_config_dict()
    with open(os.path.join(DST, "quantize_config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    # config.json 此时已从源模型复制过来，就地补一个字段后回写
    config_path = os.path.join(DST, "config.json")
    with open(config_path) as f:
        model_config = json.load(f)
    model_config["quantization_config"] = cfg
    with open(config_path, "w") as f:
        json.dump(model_config, f, indent=2)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="RTN 量化成 GPTQ v1 格式的 W4A16 checkpoint")
    p.add_argument("--src", default=SRC, help="源 fp16/bf16 模型目录")
    p.add_argument("--dst", default=DST, help="输出目录")
    p.add_argument("--group-size", type=int, default=G_SIZE, help="量化 group 大小")
    p.add_argument("--force", action="store_true", help="输出目录已存在时清空重写")
    return p.parse_args()


def main() -> None:
    shards = sorted(glob(os.path.join(SRC, "*.safetensors")))
    assert shards, f"{SRC} 下没有 safetensors 分片"

    # 不能只 exist_ok=True 往里写：上一次若是不同的分片布局，旧分片会留在目录里
    # 且不被新 index 引用——一个不报错、只在加载时才发作的脏产物。
    if os.path.isdir(DST) and os.listdir(DST):
        assert FORCE, f"{DST} 已存在且非空，加 --force 清空重写"
        shutil.rmtree(DST)
    os.makedirs(DST, exist_ok=True)

    weight_map: dict[str, str] = {}
    total_size = 0
    n_quantized = 0

    for shard in shards:
        base = os.path.basename(shard)
        out: dict[str, torch.Tensor] = {}
        with safe_open(shard, "pt", "cpu") as f:
            for name in f.keys():
                t = f.get_tensor(name)
                if name.endswith(QUANT_SUFFIXES):
                    prefix = name[: -len(".weight")]
                    for suffix, qt in quantize_one(t).items():
                        out[f"{prefix}.{suffix}"] = qt
                    n_quantized += 1
                    del t          # 立刻释放 fp16 源张量
                else:
                    out[name] = t
        for key, tensor in out.items():
            weight_map[key] = base
            total_size += tensor.numel() * tensor.element_size()
        save_file(out, os.path.join(DST, base), metadata={"format": "pt"})
        print(f"写出 {base}：{len(out)} 个张量")
        del out

    # 权重名变了（weight → qweight/scales/qzeros/g_idx），index 必须重建
    with open(os.path.join(DST, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": total_size}, "weight_map": weight_map}, f, indent=2)

    for name in SIDE_FILES:
        src = os.path.join(SRC, name)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(DST, name))

    write_configs()
    print(f"完成：量化 {n_quantized} 个投影层，产物在 {DST}")


if __name__ == "__main__":
    args = parse_args()
    SRC, DST, G_SIZE, FORCE = args.src, args.dst, args.group_size, args.force
    main()
