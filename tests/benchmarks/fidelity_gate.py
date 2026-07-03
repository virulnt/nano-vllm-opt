"""FP16 vs 真实 W8A8 的逐 logits 保真度门禁（KL + top-1）。

精度边界：子进程存 fp16 logits，父进程转 fp32 再 log_softmax；产出为
'相对可比、用于抓回归'的 KL，非可对外引用的精确值（要精确改存 fp32）。
"""
import os

import torch

from tests.benchmarks.metrics import kl_divergence, top1_agreement


def compute_fidelity(path_a: str, path_b: str) -> dict:
    """加载两侧 fp16 logits [N,V]，返回 KL 统计与 top-1 一致率。"""
    a = torch.load(path_a, map_location="cpu")
    b = torch.load(path_b, map_location="cpu")
    finite = torch.isfinite(a).all(-1) & torch.isfinite(b).all(-1)
    finite_ratio = float(finite.float().mean())
    a, b = a[finite], b[finite]
    if a.shape[0] == 0:
        # 全部位置非有限时如实报出 finite_ratio=0，而不是在空张量上让 quantile/max
        # 抛不透明的 reduction 错误，把"两侧 logits 全坏了"这条最该看见的诊断信号盖掉。
        nan = float("nan")
        return {
            "evaluated_positions": 0,
            "finite_ratio": finite_ratio,
            "mean_kl": nan,
            "median_kl": nan,
            "p95_kl": nan,
            "max_kl": nan,
            "top1_agreement": nan,
        }
    kl = kl_divergence(a, b)
    return {
        "evaluated_positions": int(a.shape[0]),
        "finite_ratio": finite_ratio,
        "mean_kl": float(kl.mean()),
        "median_kl": float(kl.median()),
        "p95_kl": float(kl.quantile(0.95)),
        "max_kl": float(kl.max()),
        "top1_agreement": top1_agreement(a, b),
    }


def op_dump_logits(req) -> dict:
    """子进程 operation：构造引擎，逐 chunk forward_logits，存 fp16 logits。"""
    from transformers import AutoTokenizer

    from myvllm import LLM
    from tests.benchmarks.quality_utils import (
        QUALITY_GPU_MEMORY_UTILIZATION,
        QUALITY_MAX_MODEL_LEN,
        QUALITY_MAX_NUM_BATCHED_TOKENS,
        load_corpus_chunks,
    )

    cfg = req.config
    tokenizer = AutoTokenizer.from_pretrained(req.model_path)
    chunks = load_corpus_chunks(
        tokenizer, cfg["num_chunks"], cfg["chunk_len"], split=cfg.get("split", "test")
    )
    llm = LLM(
        req.model_path,
        enforce_eager=True,
        tensor_parallel_size=1,
        quantization=req.quantization,
        # KV 量化轴：固定 quantization、切换 kvcache_dtype 即隔离出 KV 量化净影响
        kvcache_dtype=cfg.get("kvcache_dtype", "fp16"),
        gpu_memory_utilization=QUALITY_GPU_MEMORY_UTILIZATION,
        max_model_len=QUALITY_MAX_MODEL_LEN,
        max_num_batched_tokens=QUALITY_MAX_NUM_BATCHED_TOKENS,
    )
    # chunk_size>0 走 cache-aware 分块前向，让 INT8 KV 真正参与（KL 才测得到 KV 量化）；
    # =0 保持整段 fresh prefill（W8A8 权重轴对比的既有口径，不读 KV cache）。
    chunk_size = int(cfg.get("chunk_size", 0))
    rows = []
    for ids in chunks:
        if chunk_size > 0:
            logits = llm.forward_logits_chunked(ids, chunk_size)  # [len, vocab]（cuda）
        else:
            logits = llm.forward_logits(ids)                 # [len, vocab]（cuda）
        rows.append(logits[:-1].to(torch.float16).cpu())     # 末位无 target，丢弃
    out = torch.cat(rows, dim=0)
    os.makedirs(os.path.dirname(cfg["out_path"]), exist_ok=True)
    torch.save(out, cfg["out_path"])
    return {"logits_path": cfg["out_path"], "positions": int(out.shape[0])}
