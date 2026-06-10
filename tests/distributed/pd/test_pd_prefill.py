import os
import pytest
import torch

pytestmark = pytest.mark.gpu

MODEL = os.path.expanduser("~/huggingface/Qwen3-0.6B/")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 GPU")
def test_prefill_returns_first_token_and_kv():
    from myvllm.config import Config
    from myvllm.engine.pd_engine import PrefillWorker, blocks_needed
    from transformers import AutoTokenizer

    config = Config(MODEL, enforce_eager=True, tensor_parallel_size=1,
                    gpu_memory_utilization=0.35)
    tok = AutoTokenizer.from_pretrained(MODEL)
    config.eos = tok.eos_token_id
    w = PrefillWorker(config, "tcp://localhost:2333")
    ids = tok.encode("Hello")
    first, payload = w.prefill(ids, temperature=0.0, max_tokens=8, ignore_eos=False)
    assert isinstance(first, int)
    nb = blocks_needed(len(ids), config.kvcache_block_size)
    assert payload.shape[0] == 2 and payload.shape[2] == nb
    assert payload.is_cuda
