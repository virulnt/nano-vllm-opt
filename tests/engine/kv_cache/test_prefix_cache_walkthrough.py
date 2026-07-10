"""真实 GPU 模型上的 Prefix Cache cold/warm 生命周期调试场景。"""

import os
from pathlib import Path

import pytest
import torch

from myvllm import LLM, SamplingParams
from myvllm.engine.sequence import Sequence

pytestmark = [pytest.mark.gpu, pytest.mark.optional, pytest.mark.slow]

MODEL_DIR = Path(
    os.environ.get("MYVLLM_PREFIX_DEBUG_MODEL", "~/huggingface/Qwen3-4B")
).expanduser()
BLOCK_SIZE = 16
SHARED_BLOCKS = 2
TAIL_TOKENS = 4


def _fixed_tokens(tokenizer, text: str, count: int) -> list[int]:
    tokens = tokenizer.encode(text, add_special_tokens=False)
    assert tokens, f"调试文本 {text!r} 没有产生 token"
    repeats = (count + len(tokens) - 1) // len(tokens)
    return (tokens * repeats)[:count]


def test_prefix_cache_real_model_cold_then_warm(engine_factory):
    """跑两次真实 Qwen3 prefill，验证第二次从 GPU KV Cache 复用两个块。"""
    if not MODEL_DIR.is_dir():
        pytest.skip(f"需要本地模型 {MODEL_DIR}，也可设置 MYVLLM_PREFIX_DEBUG_MODEL")

    llm = engine_factory(
        LLM,
        str(MODEL_DIR),
        enforce_eager=True,
        enable_prefix_cache=True,
        prefix_cache_eviction_policy="arc",
        attention_backend="triton",
        kvcache_block_size=BLOCK_SIZE,
        max_model_len=128,
        max_num_batched_tokens=128,
        max_num_seqs=1,
        gpu_memory_utilization=0.9,
    )
    manager = llm.scheduler.block_manager
    assert llm.model_runner.kv_cache.is_cuda
    assert Sequence.block_size == manager.block_size == BLOCK_SIZE

    shared_prefix = _fixed_tokens(
        llm.tokenizer,
        "The GPU prefix cache keeps reusable attention states. ",
        SHARED_BLOCKS * BLOCK_SIZE,
    )
    cold_tail = _fixed_tokens(llm.tokenizer, " cold request tail", TAIL_TOKENS)
    warm_tail = _fixed_tokens(llm.tokenizer, " warm request tail", TAIL_TOKENS)
    cold_prompt = shared_prefix + cold_tail
    warm_prompt = shared_prefix + warm_tail
    sampling = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)

    # 阶段 1：真实 cold prefill 在 GPU 上执行，并把两个封闭块发布到 Prefix Cache。
    cold_output = llm.generate([cold_prompt], sampling, use_tqdm=False)
    stats_after_cold = manager.stats
    cached_blocks_after_cold = {
        content_hash: block_id
        for content_hash, block_id in manager.hash_to_block_id.items()
        if manager.blocks[block_id].ref_count == 0
    }
    assert len(cold_output[0]["token_ids"]) == 1
    assert stats_after_cold.prefix_cached_blocks_reused == 0
    assert len(cached_blocks_after_cold) >= SHARED_BLOCKS

    # 阶段 2：同前缀、不同尾部再次跑模型；prepare_prefill 只送未命中的尾部进入 GPU。
    reused_before_warm = manager.stats.prefix_cached_blocks_reused
    warm_output = llm.generate([warm_prompt], sampling, use_tqdm=False)
    reused_by_warm = manager.stats.prefix_cached_blocks_reused - reused_before_warm
    queue_after_warm = manager.free_block_ids.stats()

    assert len(warm_output[0]["token_ids"]) == 1
    assert reused_by_warm == SHARED_BLOCKS
    assert queue_after_warm["t2_size"] >= SHARED_BLOCKS
    assert queue_after_warm["revivals"] >= SHARED_BLOCKS
    assert torch.cuda.memory_allocated() > 0
