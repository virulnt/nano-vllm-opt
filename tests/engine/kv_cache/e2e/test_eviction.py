"""CUDA/Qwen3-4B 集成：未形成严重压力证据时 active eviction 必须保持休眠。"""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from myvllm.engine.eviction import PagedEvictionRunner
from myvllm.engine.scheduler import Scheduler
from myvllm.engine.sequence import Sequence, SequenceStatus
from myvllm.sampling_params import SamplingParams

MODEL = os.environ.get("MYVLLM_TEST_MODEL_4B", os.path.expanduser("~/huggingface/Qwen3-4B"))
pytestmark = [pytest.mark.gpu, pytest.mark.optional]

needs_model = pytest.mark.skipif(not os.path.isdir(MODEL), reason="需要 Qwen3-4B 模型")


def _sample_tokens(engine, n: int) -> list[int]:
    sample = Path(__file__).resolve().parents[3] / "benchmarks" / "wikitext_sample.txt"
    tokens = engine.tokenizer.encode(sample.read_text(encoding="utf-8"))
    assert tokens, "wikitext 样本为空"
    while len(tokens) < n:
        tokens += tokens
    return tokens[:n]


def _pressure_scheduler() -> tuple[Scheduler, torch.Tensor]:
    block_size = 16
    Sequence.block_size = block_size
    config = SimpleNamespace(
        max_num_seqs=16,
        max_num_batched_tokens=256,
        eos=-1,
        kvcache_block_size=block_size,
        num_kvcache_blocks=20,
        speculative=False,
        kv_eviction_min_retained_tokens=2 * block_size,
        kv_eviction_high_watermark=0.95,
        kv_eviction_low_watermark=0.90,
        kv_eviction_preemption_window=32,
        kv_eviction_preemption_threshold=2,
        kv_eviction_recent_window=1,
    )
    scheduler = Scheduler(config)
    scores = torch.full((20, block_size, 1), 10.0, device="cuda")
    scheduler.set_eviction_runner(
        PagedEvictionRunner(
            scheduler.block_manager,
            block_size,
            2 * block_size,
            1,
            lambda: scores,
            stats=scheduler.stats,
        )
    )
    return scheduler, scores


def _allocated_running_seq(scheduler: Scheduler, num_tokens: int) -> Sequence:
    seq = Sequence(
        list(range(num_tokens)),
        SamplingParams(temperature=1.0, max_tokens=1000, ignore_eos=True),
    )
    scheduler.block_manager.allocate(seq, 0)
    seq.num_cached_tokens = seq.num_tokens
    seq.status = SequenceStatus.RUNNING
    seq.is_prefill = False
    return seq


@pytest.mark.gpu
def test_gpu_scheduler_critical_reclaims_cuda_scored_page_before_preemption():
    """真实 CUDA score gather/argmin 必须能经 scheduler 回收页并避免本次抢占。"""
    scheduler, scores = _pressure_scheduler()
    for _ in range(2):
        preempted = _allocated_running_seq(scheduler, 16)
        scheduler.preempt(preempted)
        assert scheduler.waiting.popleft() is preempted

    holder = _allocated_running_seq(scheduler, 19 * 16)
    target = _allocated_running_seq(scheduler, 16)
    target.append_token(999)  # 下一 decode step 需要一个新 block，正好触发 allocation failure。
    scores[holder.block_table[2]] = 0.0
    scheduler.running.extend((holder, target))
    scheduler._update_pressure_state()
    assert scheduler.kv_pressure_critical is True

    scheduled, _ = scheduler.schedule()

    assert scheduled == [holder, target]
    assert len(holder.block_table) == 18
    assert scheduler.stats.lossy_reclaim_successes == 1
    assert scheduler.stats.preemptions_avoided == 1
    assert scheduler.stats.preemptions == 2  # 仅是进入 CRITICAL 前记录的 history events。


@needs_model
def test_active_eviction_stays_dormant_without_critical_pressure(engine_factory):
    from myvllm import LLM
    from myvllm.sampling_params import SamplingParams

    engine = engine_factory(
        LLM,
        MODEL,
        enforce_eager=True,
        tensor_parallel_size=1,
        kvcache_dtype="int8",
        kv_eviction_min_retained_tokens=1024,
        gpu_memory_utilization=0.9,
        max_model_len=2048,
        max_num_batched_tokens=2048,
    )
    prompts = [_sample_tokens(engine, 1400), _sample_tokens(engine, 1200)]
    params = [SamplingParams(temperature=0.0, max_tokens=32, ignore_eos=True) for _ in prompts]

    outputs = engine.generate(prompts, params, use_tqdm=False)

    stats = engine.scheduler.stats
    assert [len(output["token_ids"]) for output in outputs] == [32, 32]
    assert stats.preemptions == 0
    assert stats.lossy_reclaim_attempts == 0
    assert stats.evicted_blocks == 0
    assert not engine.scheduler.block_manager.used_block_ids
