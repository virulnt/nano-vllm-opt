"""真实 Qwen3.5-4B 上 GDN decode frontend 的贪心逐 token 对拍（计划 T5）。

单独成文件而不是并进 `test_gdn_frontend_state_lifecycle.py`：那里用模块级 gloo 进程组直接
构造单层 GDN，`LLM` 会自己再初始化一次默认进程组，同进程共存会直接报
"initialize the default process group twice"。

贪心 token 逐一相同是"接通了但接错了"的探测器，不是质量指标——frontend 接错时输出仍然
通顺，只有逐 token 比较才看得出来；不一致必须报告并定位，不用文本相似度替代。
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pytest
from helpers import close_engine

pytestmark = [pytest.mark.gpu, pytest.mark.optional, pytest.mark.slow]

MODEL_ROOT = Path(os.environ.get("MYVLLM_TEST_MODEL_ROOT", os.path.expanduser("~/huggingface")))
WEIGHT_DIRS = {
    "bf16": "Qwen3.5-4B",
    "w8a8_fp8": "Qwen3.5-4B-W8A8-FP8",
    "w8a8_int8": "Qwen3.5-4B-W8A8",
}
GREEDY_PROMPTS = (
    "The history of computing hardware spans centuries, from the abacus to",
    "In a single sentence, explain why the sky appears blue:",
)


def _engine_kwargs(quantization):
    # max_model_len / max_num_batched_tokens 收紧到 512：默认值会按满批峰值预留显存，
    # 12 GB 卡上串行建两个 4B 引擎时第二个的 KV 预算会算成负数。
    kwargs = {
        "enforce_eager": True,
        "enable_prefix_cache": False,
        "attention_backend": "flash_attn",
        "kvcache_block_size": 256,
        "max_model_len": 512,
        "max_num_batched_tokens": 512,
        "max_num_seqs": 4,
    }
    if quantization is not None:
        kwargs["quantization"] = quantization
    return kwargs


def _greedy_tokens(model_dir, quantization, backend, max_tokens):
    from myvllm import LLM, SamplingParams

    engine = LLM(str(model_dir), gdn_decode_frontend_backend=backend, **_engine_kwargs(quantization))
    try:
        outputs = engine.generate(
            list(GREEDY_PROMPTS),
            SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True),
            use_tqdm=False,
        )
        return [output["token_ids"] for output in outputs]
    finally:
        # atexit 持有 engine.exit 的 bound method，光 del 不释放权重；串行建两个引擎必须显式退出。
        close_engine(engine)


@pytest.mark.parametrize(
    "profile, quantization, max_tokens",
    [
        ("bf16", None, 32),
        ("w8a8_fp8", "w8a8_fp8", 32),
        ("w8a8_int8", "w8a8_int8", 8),  # INT8 只做冒烟，不作为主验收
    ],
)
def test_real_model_greedy_tokens_match_between_frontends(profile, quantization, max_tokens):
    model_dir = MODEL_ROOT / WEIGHT_DIRS[profile]
    if not model_dir.is_dir():
        pytest.skip(f"需要本地 {model_dir}")

    unfused = _greedy_tokens(model_dir, quantization, "unfused", max_tokens)
    fused = _greedy_tokens(model_dir, quantization, "cuda", max_tokens)

    assert len(unfused) == len(fused) == len(GREEDY_PROMPTS)
    for index, (reference, actual) in enumerate(zip(unfused, fused, strict=True)):
        assert actual, f"prompt {index} 未产出 token"
        if actual != reference:
            divergence = next(
                (i for i, (a, b) in enumerate(zip(actual, reference)) if a != b), min(len(actual), len(reference))
            )
            raise AssertionError(
                f"prompt {index} 在第 {divergence} 个 token 处分叉："
                f"fused={actual[: divergence + 1]}, unfused={reference[: divergence + 1]}"
            )


# 一份 GDN 检查点约 49.5 MiB（24 层 conv + recurrent）；给 host 池留两份的预算。
_HOST_CHECKPOINT_BYTES = 128 * 2**20


@pytest.mark.parametrize(
    "recovery_kwargs, label",
    [
        (
            {
                "enable_prefix_cache": True,
                "preemption_recovery": "recompute",
                "hybrid_state_host_bytes": _HOST_CHECKPOINT_BYTES,
                "hybrid_state_cache_interval": 256,
            },
            "host_checkpoint",
        ),
        (
            {
                "enable_prefix_cache": False,
                "preemption_recovery": "hybrid_swap",
                "hybrid_swap_host_bytes": _HOST_CHECKPOINT_BYTES,
            },
            "hybrid_swap",
        ),
    ],
)
def test_recovery_configurations_keep_both_frontends_in_lockstep(recovery_kwargs, label):
    """host 检查点层与 hybrid swap 各自走它们允许的 eager 配置，恢复后仍用同一 frontend。

    两条恢复路径都要求 `enforce_eager=True`（Config 强制），因此这里比较的是 eager 档；
    graph 档的恢复语义不在本版范围内。
    """
    model_dir = MODEL_ROOT / WEIGHT_DIRS["bf16"]
    if not model_dir.is_dir():
        pytest.skip(f"需要本地 {model_dir}")

    def run(backend):
        from myvllm import LLM, SamplingParams

        kwargs = _engine_kwargs(None)
        kwargs.update(recovery_kwargs)
        engine = LLM(str(model_dir), gdn_decode_frontend_backend=backend, **kwargs)
        try:
            outputs = engine.generate(
                list(GREEDY_PROMPTS),
                SamplingParams(temperature=0.0, max_tokens=24, ignore_eos=True),
                use_tqdm=False,
            )
            return [output["token_ids"] for output in outputs]
        finally:
            close_engine(engine)

    unfused = run("unfused")
    fused = run("cuda")

    assert all(tokens for tokens in fused), f"{label}: 未产出 token"
    assert fused == unfused, f"{label}: 两条 frontend 的贪心输出不一致"
