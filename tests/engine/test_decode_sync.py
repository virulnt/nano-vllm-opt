"""T0 回归：decode 路径不得产生隐式设备到主机同步。

`.superpowers/specs/2026-08-19-quantized-kv-runtime-cuda-design.md` §2.1 —— 修前
`ModelRunner.prepare_decode` 用内建 `max()` 作用于已转 CUDA 的 `context_lens`，
逐元素比较触发设备到主机同步；`Context.max_seqlen_k` 因此变成 0 维张量，沿路径
一路把张量比较、`math.ceil` 等主机运算污染成隐式同步点。
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest
import torch

from myvllm import LLM, SamplingParams
from myvllm.utils.context import get_context, reset_context

MODEL = os.environ.get("MYVLLM_TEST_MODEL", os.path.expanduser("~/huggingface/Qwen3-0.6B"))

needs_model = pytest.mark.skipif(
    not os.path.isdir(MODEL),
    reason="需要本地测试模型（MYVLLM_TEST_MODEL 可覆盖路径）",
)


@pytest.mark.gpu
@pytest.mark.optional
@needs_model
def test_decode_max_seqlen_k_is_host_int(engine_factory):
    llm = engine_factory(LLM, MODEL, enforce_eager=True, max_model_len=512)
    llm.add_request(
        list(range(100, 132)),
        SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True),
    )
    llm.step()  # prefill
    llm.step()  # decode：prepare_decode 在这一步写 context
    ctx = get_context()
    assert isinstance(ctx.max_seqlen_k, int), (
        f"max_seqlen_k 应为主机侧 int，实际 {type(ctx.max_seqlen_k)}"
    )


@pytest.mark.gpu
@pytest.mark.optional
@needs_model
def test_prepare_decode_has_no_device_host_sync(engine_factory):
    """只包住 `prepare_decode` 本身：采样后的 `.tolist()` 是必要的主机读回，
    不属于本回归覆盖范围（那是把 token id 送回 Python 的正常同步点，与
    `max_seqlen_k` 的元数据同步是两回事）。
    """
    llm = engine_factory(LLM, MODEL, enforce_eager=True, max_model_len=512)
    llm.add_request(
        list(range(200, 232)),
        SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True),
    )
    llm.step()  # prefill：不受本回归约束
    seqs, is_prefill = llm.scheduler.schedule()
    assert not is_prefill, "第二步应已进入 decode"
    prev_mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        llm.model_runner.call("prepare_decode", seqs)
    finally:
        torch.cuda.set_sync_debug_mode(prev_mode)
        reset_context()
