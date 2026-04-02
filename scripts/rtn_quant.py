"""把 Qwen3-4B 的 fp16 权重用 RTN 量化成 GPTQ v1 格式的 W4A16 checkpoint。

不依赖 GPTQModel——量化与打包全部转调 myvllm.quant.rtn，本脚本只做目录遍历、
张量分派与写盘。产物格式与 GPTQModel 7.3.1 的 FORMAT.GPTQ 默认输出一致，
可被 nano-vllm 的 quantization="w4a16" 直接加载。

用法：
    .venv/bin/python scripts/rtn_quant.py

RTN 全程在 CPU 上做，不占显存。内存峰值约等于一个分片的大小：源张量量化完
立刻被打包结果替换，不会同时持有 fp16 与量化两份全模型。
"""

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

SRC = os.path.expanduser("~/huggingface/Qwen3-4B")
DST = os.path.expanduser("~/huggingface/Qwen3-4B-rtn-w4a16")
G_SIZE = 128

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
    """(N, K) fp16/bf16 权重 → GPTQ v1 的四个张量。"""
    n, k = w.shape
    q, scales = quantize_group_sym(w.float(), G_SIZE)
    return {
        "qweight": pack_int4_gptq(q),
        "scales": scales,
        "qzeros": make_qzeros_v1_sym(k, n, G_SIZE),
        "g_idx": make_g_idx(k, G_SIZE),
    }


def write_quantize_config() -> None:
    """按 GPTQModel 7.3.1 的字段写 quantize_config.json。

    不写旧版的 meta.v2 / v2_alpha——那是旧版 GPTQ v2 算法的开关，7.3.1 已无此字段，
    且与 checkpoint 格式无关。
    """
    cfg = {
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
    with open(os.path.join(DST, "quantize_config.json"), "w") as f:
        json.dump(cfg, f, indent=2)


def main() -> None:
    os.makedirs(DST, exist_ok=True)
    shards = sorted(glob(os.path.join(SRC, "*.safetensors")))
    assert shards, f"{SRC} 下没有 safetensors 分片"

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

    write_quantize_config()
    print(f"完成：量化 {n_quantized} 个投影层，产物在 {DST}")


if __name__ == "__main__":
    main()
