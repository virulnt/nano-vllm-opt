import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest

from myvllm import LLM, SamplingParams
from myvllm.engine.llm_engine import _finish_reason
from myvllm.engine.sequence import Sequence, SequenceStatus

MODEL = os.environ.get("MYVLLM_TEST_MODEL", os.path.expanduser("~/huggingface/Qwen3-0.6B"))

# 本文件只有真跑引擎的三条需要 GPU 与模型，纯逻辑的 _finish_reason 用例不需要，
# 故逐条声明而非 pytestmark。
needs_model = pytest.mark.skipif(
    not os.path.isdir(MODEL),
    reason="需要本地测试模型（MYVLLM_TEST_MODEL 可覆盖路径）",
)


def test_finish_reason_unit():
    seq = Sequence([1, 2, 3], SamplingParams(temperature=1.0, max_tokens=4))
    seq.append_token(7)
    seq.append_token(5)
    seq.status = SequenceStatus.FINISHED
    assert _finish_reason(seq, eos=5) == "stop"

    # ignore_eos 时命中 max_tokens，即使末 token 恰为 eos 也算 length
    seq2 = Sequence([1, 2, 3], SamplingParams(temperature=1.0, max_tokens=2, ignore_eos=True))
    seq2.append_token(5)
    seq2.append_token(5)
    seq2.status = SequenceStatus.FINISHED
    assert _finish_reason(seq2, eos=5) == "length"


@pytest.mark.gpu
@pytest.mark.optional
@needs_model
def test_step_deltas_match_generate(engine_factory):
    llm = engine_factory(LLM, MODEL, enforce_eager=True, max_model_len=512)
    prompts = [list(range(100, 132)), list(range(200, 248))]
    sps = [SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True) for _ in prompts]
    for p, sp in zip(prompts, sps):
        llm.add_request(p, sp)

    acc: dict[int, list[int]] = {}
    finishes: dict[int, str] = {}
    while not llm.is_finished():
        output, _, _ = llm.step()
        for seq_id, delta, finish in output:
            acc.setdefault(seq_id, []).extend(delta)
            if finish is not None:
                finishes[seq_id] = finish
    assert len(acc) == 2
    for toks in acc.values():
        assert len(toks) == 8
    assert set(finishes.values()) == {"length"}

    # generate() 行为不变，且贪心下与流式增量逐 token 一致
    outs = llm.generate(prompts, sps, use_tqdm=False)
    assert [o["token_ids"] for o in outs] == [acc[k] for k in sorted(acc)]


@pytest.mark.gpu
@pytest.mark.optional
@needs_model
def test_abort_releases_blocks(engine_factory):
    llm = engine_factory(LLM, MODEL, enforce_eager=True, max_model_len=512)
    bm = llm.scheduler.block_manager
    sp = SamplingParams(temperature=0.0, max_tokens=256, ignore_eos=True)

    # waiting 中未持块即中止
    llm.add_request(list(range(300, 364)), sp)
    seq_id = llm.scheduler.waiting[0].seq_id
    assert llm.abort_request(seq_id) is True
    assert llm.is_finished()
    assert not bm.used_block_ids

    # running 中持块中止：块应全部回收
    llm.add_request(list(range(400, 464)), sp)
    seq_id = llm.scheduler.waiting[0].seq_id
    for _ in range(3):
        llm.step()
    assert bm.used_block_ids
    assert llm.abort_request(seq_id) is True
    assert llm.is_finished()
    assert not bm.used_block_ids

    # 不存在（已完成）的 id：静默返回 False
    assert llm.abort_request(999999) is False


@pytest.mark.gpu
@pytest.mark.optional
@needs_model
def test_speculative_step_deltas(engine_factory):
    llm = engine_factory(LLM, MODEL, enforce_eager=True, speculative=True,
                         num_speculative_tokens=4, max_model_len=512)
    prompt = ("def add(a, b):\n    return a + b\n"
              "def add(a, b):\n    return a + b\n"
              "def add(a, b):\n    return")
    llm.add_request(prompt, SamplingParams(temperature=0.8, max_tokens=32, ignore_eos=True))

    total: list[int] = []
    finish_seen = None
    while not llm.is_finished():
        output, _, _ = llm.step()
        for _, delta, finish in output:
            total.extend(delta)
            if finish is not None:
                finish_seen = finish
    assert len(total) == 32
    assert finish_seen == "length"

    # 守卫回归：贪心（temperature=0）投机曾在入口被 ValueError 拒绝；EAGLE-3 接入时
    # rejection_verify 加了确定性分支使其无损（2026-08-19 spec §3.2），入口拒绝
    # 同时解除，对 ngram 同样生效。逐 token 正确性判据见
    # tests/engine/test_async_engine.py::test_speculative_accepts_greedy_matches_non_speculative；
    # 这里只需确认 add_request 不再拒绝且能推进到完成，不重复加载第二个引擎。
    llm.add_request([1, 2, 3], SamplingParams(temperature=0.0, max_tokens=4))
    while not llm.is_finished():
        llm.step()
