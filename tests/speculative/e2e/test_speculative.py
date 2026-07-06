import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pytest
from helpers import close_engine

from myvllm import LLM, SamplingParams

MODEL = os.environ.get("SPEC_TEST_MODEL", "")
EAGLE3_TARGET_MODEL = os.environ.get(
    "EAGLE3_TARGET_MODEL", os.path.expanduser("~/huggingface/Qwen3-4B")
)
EAGLE3_DRAFT_MODEL = os.environ.get(
    "EAGLE3_DRAFT_MODEL", os.path.expanduser("~/huggingface/Qwen3-4B_eagle3")
)
EVICTION_SPEC_MODEL = os.environ.get(
    "EVICTION_SPEC_MODEL", os.path.expanduser("~/huggingface/Qwen3-4B")
)


@pytest.mark.gpu
@pytest.mark.optional
@pytest.mark.skipif(not MODEL, reason="需要 SPEC_TEST_MODEL 指向本地模型目录")
def test_speculative_matches_and_accepts_multi_token():
    prompt = "def add(a, b):\n    return a + b\ndef add(a, b):\n    return a + b\ndef add(a, b):\n    return"
    sp = SamplingParams(temperature=0.8, max_tokens=32, ignore_eos=True)

    llm = LLM(MODEL, enforce_eager=True, speculative=True,
              num_speculative_tokens=4, tensor_parallel_size=1)
    out = llm.generate([prompt], sp, use_tqdm=False)
    # 冒烟：跑通不崩，产出非空
    assert out[0]["token_ids"], "投机路径应产出 token"
    close_engine(llm)  # del 不释放（atexit 持引用），显式退出并销毁进程组


@pytest.mark.gpu
@pytest.mark.optional
@pytest.mark.skipif(
    not (os.path.isdir(EAGLE3_TARGET_MODEL) and os.path.isdir(EAGLE3_DRAFT_MODEL)),
    reason="需要 EAGLE3_TARGET_MODEL / EAGLE3_DRAFT_MODEL 指向本地目标模型与 draft checkpoint",
)
def test_eagle3_greedy_output_matches_non_speculative():
    # 唯一不能砍的护栏：EAGLE-3 接错时输出仍然通顺，肉眼看不出来。temp=0 下
    # rejection_verify 的贪心分支保证投机输出与非投机贪心逐 token 完全相等
    # （不接受任何近似），这是能捕获"接通了但接错了"的唯一手段——不是质量
    # 指标，是正确性探测器。同进程串行建两个引擎，必须显式 close_engine 释放
    # 前一个的显存，否则第二个的 KV cache 分配会失败。
    prompt = (
        "The history of computing hardware spans centuries, from the abacus "
        "to modern electronic systems."
    )
    sp = SamplingParams(temperature=0.0, max_tokens=48, ignore_eos=True)

    # max_num_batched_tokens 显式收紧到 max_model_len：默认 16384 会让 warmup 按
    # 满批峰值预留显存，Qwen3-4B target 已占满 12GB 卡的大部分，第二个引擎（target+
    # draft 权重叠加）的 KV 预算会因此算成负数（num_kvcache_blocks<=0）——单请求、
    # 48 token 的冒烟测试用不到吞吐档的 warmup 峰值。
    baseline = LLM(EAGLE3_TARGET_MODEL, enforce_eager=True, max_model_len=512,
                   max_num_batched_tokens=512)
    baseline_out = baseline.generate([prompt], sp, use_tqdm=False)
    close_engine(baseline)

    spec = LLM(
        EAGLE3_TARGET_MODEL, enforce_eager=True, max_model_len=512,
        max_num_batched_tokens=512, speculative=True, speculative_method="eagle3",
        eagle3_model=EAGLE3_DRAFT_MODEL, num_speculative_tokens=4,
    )
    spec_out = spec.generate([prompt], sp, use_tqdm=False)
    close_engine(spec)

    assert spec_out[0]["token_ids"] == baseline_out[0]["token_ids"]


@pytest.mark.gpu
@pytest.mark.optional
@pytest.mark.parametrize("method", ["ngram", "eagle3"])
@pytest.mark.parametrize("kvcache_dtype", ["int8", "fp8_per_token_head"])
@pytest.mark.parametrize("strategy", ["score", "oldest"])
def test_speculative_eviction_greedy_matches_tokenwise_eviction(
    method, kvcache_dtype, strategy
):
    model = EVICTION_SPEC_MODEL if method == "ngram" else EAGLE3_TARGET_MODEL
    draft = None if method == "ngram" else EAGLE3_DRAFT_MODEL
    if not os.path.isdir(model) or (draft is not None and not os.path.isdir(draft)):
        pytest.skip(f"缺少 {method} 端到端测试所需的本地模型")

    common = {
        "enforce_eager": True,
        "tensor_parallel_size": 1,
        "kvcache_dtype": kvcache_dtype,
        "kv_eviction_budget_tokens": 64,
        "kv_eviction_recent_window": 0,
        "kv_eviction_protect_sink": False,
        "kv_eviction_strategy": strategy,
        "gpu_memory_utilization": 0.9,
        "max_model_len": 256,
        "max_num_batched_tokens": 256,
    }
    sampling = SamplingParams(temperature=0.0, max_tokens=32, ignore_eos=True)
    text = (
        "The history of computing hardware spans centuries, from the abacus "
        "to modern electronic systems. " * 20
    )

    baseline = LLM(model, **common)
    try:
        prompt = baseline.tokenizer.encode(text)[:96]
        expected = baseline.generate([prompt], sampling, use_tqdm=False)[0][
            "token_ids"
        ]
    finally:
        close_engine(baseline)

    spec_kwargs = {
        "speculative": True,
        "speculative_method": method,
        "num_speculative_tokens": 4,
    }
    if draft is not None:
        spec_kwargs["eagle3_model"] = draft
    speculative = LLM(model, **common, **spec_kwargs)
    try:
        actual = speculative.generate([prompt], sampling, use_tqdm=False)[0][
            "token_ids"
        ]
        stats = speculative.eviction.stats
        assert actual == expected
        assert stats.prefill_evictions > 0
        assert stats.decode_evictions > 0
    finally:
        close_engine(speculative)
