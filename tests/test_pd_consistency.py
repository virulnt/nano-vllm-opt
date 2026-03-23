import os
import gc
import atexit
import pytest
import torch

pytestmark = pytest.mark.gpu

MODEL = os.path.expanduser("~/huggingface/Qwen3-0.6B/")


def _reference(prompts, sp):
    from myvllm.engine.llm_engine import LLMEngine
    ref = LLMEngine(MODEL, enforce_eager=True, tensor_parallel_size=1,
                    gpu_memory_utilization=0.6, max_num_batched_tokens=2048)
    out = ref.generate(prompts, sp, use_tqdm=False)
    atexit.unregister(ref.exit)   # exit 后 model_runner 属性被删，避免 atexit 二次调用报错
    ref.exit()
    del ref
    gc.collect()
    torch.cuda.empty_cache()
    return out


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 GPU")
def test_pd_matches_llmengine_greedy_cpu_baseline():
    from myvllm.sampling_params import SamplingParams
    from myvllm.engine.pd_engine import PDEngine

    prompts = ["The capital of France is", "List three primes:"]
    sp = SamplingParams(temperature=0.0, max_tokens=16)

    ref_out = _reference(prompts, sp)

    pd = PDEngine(MODEL, use_ipc=False, enforce_eager=True, max_num_batched_tokens=2048)
    pd_out = pd.generate(prompts, sp)
    pd.close()

    for r, p in zip(ref_out, pd_out):
        assert r["token_ids"] == p["token_ids"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 GPU")
def test_pd_ipc_matches_llmengine_greedy():
    from myvllm.sampling_params import SamplingParams
    from myvllm.engine.pd_engine import PDEngine

    prompts = ["The capital of France is", "List three primes:"]
    sp = SamplingParams(temperature=0.0, max_tokens=16)

    ref_out = _reference(prompts, sp)

    pd = PDEngine(MODEL, use_ipc=True, enforce_eager=True, max_num_batched_tokens=2048)
    pd_out = pd.generate(prompts, sp)
    pd.close()

    for r, p in zip(ref_out, pd_out):
        assert r["token_ids"] == p["token_ids"]
