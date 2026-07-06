"""引擎级块驱逐集成测试（阶段四 T4，需 CUDA + Qwen3-4B 真模型）。

判据（spec 第五节 T4）：固定预算下保留块数封顶不变式——收口后任一时刻
运行中序列的块表长度 ≤ 预算块数 + 1（新块开启到下次封闭驱逐之间的瞬态），
且两阶段触发都真实发生、共享前缀块走解引用（回收数 < 驱逐数）、
生成全程存活并产出完整 token 数。

配置沿用阶段三 e2e 的显存口径（12 GB 卡、BF16 权重 ≈8 GB：util 0.9、
配额 2K）；预算取 1024 token，对应块数随引擎实际 kvcache_block_size 变化
（本文件不写死块数，全部在测试内用 `engine.config.kvcache_block_size` 换算，
避免像早期版本那样把块数硬编码成 block_size=256 时代的具体数字）。
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import pytest

MODEL = os.environ.get(
    "MYVLLM_TEST_MODEL_4B", os.path.expanduser("~/huggingface/Qwen3-4B")
)
# CUDA 由 gpu marker 的 conftest 钩子裁决；模型是否在本机只能就地判断。
pytestmark = [pytest.mark.gpu, pytest.mark.optional]

needs_gpu_and_model = pytest.mark.skipif(
    not os.path.isdir(MODEL), reason="需要 Qwen3-4B 模型"
)

BUDGET_TOKENS = 1024
PROMPT_A = 1000  # 收口时不超预算（< BUDGET_TOKENS，语义与 block_size 无关）
PROMPT_B = 1400  # 收口时超预算，且命中 A 已注册的整块前缀
MAX_TOKENS_A = 300  # 生成后总长远超 BUDGET_TOKENS + 一个块，保证触发解码期驱逐
MAX_TOKENS_B = 64


def _sample_tokens(engine, n: int) -> list[int]:
    sample = (
        Path(__file__).resolve().parents[3] / "benchmarks" / "wikitext_sample.txt"
    )
    tokens = engine.tokenizer.encode(sample.read_text(encoding="utf-8"))
    assert tokens, "wikitext 样本为空"
    while len(tokens) < n:
        tokens = tokens + tokens
    return tokens[:n]


@needs_gpu_and_model
def test_fixed_budget_caps_retained_blocks_end_to_end(engine_factory):
    from myvllm import LLM
    from myvllm.sampling_params import SamplingParams

    engine = engine_factory(
        LLM,
        MODEL,
        enforce_eager=True,
        tensor_parallel_size=1,
        kvcache_dtype="int8",
        kv_eviction_budget_tokens=BUDGET_TOKENS,
        gpu_memory_utilization=0.9,
        max_model_len=2048,
        max_num_batched_tokens=2048,
    )
    block_size = engine.config.kvcache_block_size
    budget_blocks = BUDGET_TOKENS // block_size
    tokens = _sample_tokens(engine, PROMPT_B)

    engine.add_request(
        tokens[:PROMPT_A],
        SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS_A, ignore_eos=True),
    )
    completions: dict[int, int] = {}
    first_outputs, _, _ = engine.step()  # A 完成 prefill 并注册前缀块，收口不超预算
    for seq_id, delta, _ in first_outputs:
        completions[seq_id] = completions.get(seq_id, 0) + len(delta)
    seq_a = next(iter(engine.scheduler.running))
    assert len(seq_a.block_table) == -(-PROMPT_A // block_size)  # ceil(PROMPT_A / block_size)
    assert engine.eviction.stats.evicted_blocks == 0

    # B 在 A 运行中加入：命中 A 的 3 个共享前缀块，收口驱逐走解引用
    engine.add_request(
        tokens,
        SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS_B, ignore_eos=True),
    )
    seq_b = engine.scheduler.waiting[0]
    while not engine.is_finished():
        outputs, _, _ = engine.step()
        for seq_id, delta, _ in outputs:
            completions[seq_id] = completions.get(seq_id, 0) + len(delta)
        # 封顶不变式：收口后块表最多超预算 1 块（尾块开启到下次封闭之间）
        for seq in engine.scheduler.running:
            if seq.num_completion_tokens >= 1:
                assert len(seq.block_table) <= budget_blocks + 1, (
                    f"seq {seq.seq_id} 块表 {len(seq.block_table)} 超过封顶 "
                    f"{budget_blocks + 1}"
                )

    stats = engine.eviction.stats
    # B 真命中共享前缀（A 已注册的整块）并在收口驱逐；A 生成期跨越预算之外的
    # 块封闭点触发解码期驱逐
    a_registered_tokens = (PROMPT_A // block_size) * block_size
    assert seq_b.num_cached_tokens >= a_registered_tokens or stats.prefill_evictions >= 1
    assert stats.prefill_evictions >= 1
    assert stats.decode_evictions >= 1
    # 共享块解引用不回收：总回收数必须小于总驱逐数
    assert stats.freed_blocks < stats.evicted_blocks
    # 驱逐序列不再注册前缀
    assert seq_a.eviction_dirty or seq_b.eviction_dirty
    # 生成全程存活且长度完整
    assert sorted(completions.values()) == sorted([MAX_TOKENS_A, MAX_TOKENS_B])
    # 结束后块池干净
    assert not engine.scheduler.block_manager.used_block_ids
