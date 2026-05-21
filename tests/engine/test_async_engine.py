import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest
from helpers import close_engine

from myvllm import LLM, SamplingParams
from myvllm.engine.async_llm_engine import AsyncLLMEngine

MODEL = os.environ.get("MYVLLM_TEST_MODEL", os.path.expanduser("~/huggingface/Qwen3-0.6B"))

# CUDA 由 gpu marker 的 conftest 钩子裁决；模型是否在本机只能就地判断，
# 故 optional 只作声明（供 -m 过滤），实际跳过仍靠 skipif。
pytestmark = [pytest.mark.gpu, pytest.mark.optional]

needs_gpu = pytest.mark.skipif(
    not os.path.isdir(MODEL),
    reason="需要本地测试模型（MYVLLM_TEST_MODEL 可覆盖路径）",
)


@needs_gpu
def test_single_stream_matches_sync_generate(engine_factory):
    # 单请求下批形状每步恒定（prefill 一批 + decode M=1），贪心结果与同步路径可位级对齐
    prompt = list(range(100, 148))
    sp = SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True)

    engine = engine_factory(AsyncLLMEngine, MODEL, enforce_eager=True, max_model_len=512)

    async def consume():
        toks, text, finish = [], "", None
        async for d in engine.generate(prompt, sp):
            toks.extend(d.token_ids)
            text += d.text_delta
            finish = d.finish_reason
        return toks, text, finish

    toks, text, finish = asyncio.run(consume())
    assert len(toks) == 16
    assert finish == "length"
    assert text == engine.tokenizer.decode(toks)
    close_engine(engine)  # 提前释放，给下面的同步引擎腾显存

    llm = engine_factory(LLM, MODEL, enforce_eager=True, max_model_len=512)
    outs = llm.generate([prompt], [sp], use_tqdm=False)
    assert outs[0]["token_ids"] == toks


@needs_gpu
def test_concurrent_streams_are_well_formed(engine_factory):
    engine = engine_factory(AsyncLLMEngine, MODEL, enforce_eager=True, max_model_len=512)
    prompts = [list(range(100 * (i + 1), 100 * (i + 1) + 48)) for i in range(8)]
    sp = SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True)

    async def consume(p):
        toks, text, finish = [], "", None
        async for d in engine.generate(p, sp):
            toks.extend(d.token_ids)
            text += d.text_delta
            finish = d.finish_reason
        return toks, text, finish

    async def main():
        return await asyncio.gather(*(consume(p) for p in prompts))

    results = asyncio.run(main())
    assert len(results) == 8
    for toks, text, finish in results:
        assert len(toks) == 16
        assert finish == "length"
        assert text == engine.tokenizer.decode(toks)
    # 全部完成后引擎应空闲、无块占用
    assert engine.engine.is_finished()
    assert not engine.engine.scheduler.block_manager.used_block_ids


@needs_gpu
def test_cancel_aborts_and_releases_blocks(engine_factory):
    engine = engine_factory(AsyncLLMEngine, MODEL, enforce_eager=True, max_model_len=512)
    bm = engine.engine.scheduler.block_manager
    sp = SamplingParams(temperature=0.0, max_tokens=400, ignore_eos=True)

    async def main():
        agen = engine.generate(list(range(500, 564)), sp)
        first = await anext(agen)
        assert first.token_ids
        await agen.aclose()  # 模拟客户端断连 → finally 发 ABORT
        for _ in range(100):
            if not bm.used_block_ids:
                break
            await asyncio.sleep(0.05)
        assert not bm.used_block_ids
        assert engine.engine.is_finished()

    asyncio.run(main())


@needs_gpu
def test_shutdown_fails_pending_and_new_requests(engine_factory):
    engine = engine_factory(AsyncLLMEngine, MODEL, enforce_eager=True, max_model_len=512)
    sp = SamplingParams(temperature=0.0, max_tokens=400, ignore_eos=True)

    async def consume_rest(agen):
        async for _ in agen:
            pass

    async def main():
        agen = engine.generate(list(range(600, 664)), sp)
        first = await anext(agen)
        assert first.token_ids
        # 关停：在飞请求应尽快收到错误而不是永久挂起（挂起会表现为 TimeoutError）
        await asyncio.to_thread(engine.shutdown)
        with pytest.raises(RuntimeError):
            await asyncio.wait_for(consume_rest(agen), timeout=10)
        # 关停后的新请求应立刻失败
        with pytest.raises(RuntimeError):
            async for _ in engine.generate([1, 2, 3], sp):
                pass

    asyncio.run(main())


@needs_gpu
def test_speculative_accepts_greedy_matches_non_speculative(engine_factory):
    """贪心（temperature=0）投机解码曾在 add_request 入口被 ValueError 拒绝；
    EAGLE-3 接入时给 rejection_verify 加了确定性分支使其无损（2026-08-19
    spec §3.2：贪心投机输出与非投机贪心逐 token 相同），入口拒绝同时解除，
    对 ngram 同样生效——这里验证的正是默认 ngram drafter 这条路径。
    """
    prompt = list(range(100, 148))
    sp = SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True)

    engine = engine_factory(AsyncLLMEngine, MODEL, enforce_eager=True, speculative=True, max_model_len=512)

    async def consume():
        toks: list[int] = []
        async for d in engine.generate(prompt, sp):
            toks.extend(d.token_ids)
        return toks

    spec_toks = asyncio.run(consume())
    assert len(spec_toks) == 16
    close_engine(engine)  # 提前释放，给下面的非投机引擎腾显存

    llm = engine_factory(LLM, MODEL, enforce_eager=True, max_model_len=512)
    baseline_out = llm.generate([prompt], [sp], use_tqdm=False)
    assert spec_toks == baseline_out[0]["token_ids"]
