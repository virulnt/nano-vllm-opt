"""共享的质量评测输入、量化参考操作与显存受限运行参数。"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from tests.benchmarks.protocol import fingerprint_dataset
from myvllm.layers.quant import quant_per_channel, quant_per_token_reference

_DATASET_CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"

# Qwen3-4B 在 12 GB 卡上运行质量评测时的保守引擎上限；调用方可按其负载覆写。
QUALITY_GPU_MEMORY_UTILIZATION = 0.95
QUALITY_MAX_MODEL_LEN = 1024
QUALITY_MAX_NUM_BATCHED_TOKENS = 512

_PROJECTIONS = {
    ("self_attn", "qkv_proj"),
    ("self_attn", "o_proj"),
    ("mlp", "gate_up_proj"),
    ("mlp", "down_proj"),
}


def _parse_quant_linear_name(name: str) -> tuple[int, str] | None:
    parts = name.split(".")
    if len(parts) != 5 or parts[:2] != ["model", "layers"]:
        return None
    if not (parts[2].isascii() and parts[2].isdigit()):
        return None
    key = (parts[3], parts[4])
    if key not in _PROJECTIONS:
        return None
    return int(parts[2]), {
        ("self_attn", "qkv_proj"): "qkv",
        ("self_attn", "o_proj"): "o",
        ("mlp", "gate_up_proj"): "gate_up",
        ("mlp", "down_proj"): "down",
    }[key]


def collect_quant_linears(model: nn.Module) -> list[tuple[int, str, nn.Module]]:
    """按层号和投影类型稳定收集可量化 Linear。"""
    projection_order = ("qkv", "o", "gate_up", "down")
    found = []
    for name, module in model.named_modules():
        parsed = _parse_quant_linear_name(name)
        if parsed is not None and getattr(module, "quantizable", False):
            found.append((*parsed, module))
    found.sort(key=lambda item: (item[0], projection_order.index(item[1])))
    return found


def fake_quant_activation_per_token(x: torch.Tensor) -> torch.Tensor:
    """以生产参考公式执行 per-token 对称 A8 量化再反量化。"""
    x_q, scale = quant_per_token_reference(x)
    return (x_q.to(torch.float32) * scale[..., None]).to(x.dtype)


def fake_quant_weight_per_channel(w: torch.Tensor) -> torch.Tensor:
    """以生产参考公式执行 per-output-channel 对称 W8 量化再反量化。"""
    w_q, scale = quant_per_channel(w)
    return (w_q.to(torch.float32) * scale.to(torch.float32)[:, None]).to(w.dtype)


def load_corpus_chunks(
    tokenizer, num_samples: int, seq_len: int, split: str = "test"
) -> list[list[int]]:
    """从本地 wikitext-2 指定划分切出定长 token 块。"""
    from datasets import load_dataset

    data = load_dataset(
        "Salesforce/wikitext",
        "wikitext-2-raw-v1",
        split=split,
        cache_dir=str(_DATASET_CACHE_DIR),
    )
    ids = tokenizer("\n\n".join(data["text"])).input_ids
    needed = num_samples * seq_len
    if len(ids) < needed:
        raise ValueError(f"wikitext-2 {split} 只有 {len(ids)} 个 token，不足 {needed} 个")
    return [ids[i * seq_len : (i + 1) * seq_len] for i in range(num_samples)]


def fingerprint_chunks(chunks: list[list[int]]) -> str:
    """对实际喂进模型的 token 块求顺序敏感指纹。"""
    return fingerprint_dataset(
        {"index": index, "ids": ids} for index, ids in enumerate(chunks)
    )


def sequence_nll(logits: torch.Tensor, ids: list[int], row_block: int = 64) -> float:
    """分块计算 teacher-forced 负对数似然，避免整段 logits 的 FP32 峰值。"""
    target = torch.tensor(ids[1:], device=logits.device)
    predictive = logits[: target.numel()]
    total = 0.0
    for start in range(0, target.numel(), row_block):
        block = predictive[start : start + row_block].float()
        total += float(
            F.cross_entropy(block, target[start : start + row_block], reduction="sum")
        )
        del block
    return total
