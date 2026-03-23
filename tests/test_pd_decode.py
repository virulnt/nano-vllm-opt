import os
import pytest
import torch

pytestmark = pytest.mark.gpu

MODEL = os.path.expanduser("~/huggingface/Qwen3-0.6B/")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 GPU")
def test_decode_emits_first_token_then_generates():
    from myvllm.config import Config
    from myvllm.sampling_params import SamplingParams
    from myvllm.engine.sequence import Sequence
    from myvllm.engine.pd_engine import DecodeWorker, KVMeta, extract_kv
    from transformers import AutoTokenizer

    config = Config(MODEL, enforce_eager=True, tensor_parallel_size=1,
                    gpu_memory_utilization=0.35)
    tok = AutoTokenizer.from_pretrained(MODEL)
    config.eos = tok.eos_token_id

    # 单个 worker：默认进程组只能建一次，用它同时承担 prefill（自产 KV）与 decode
    dw = DecodeWorker(config, "tcp://localhost:2333")
    ids = tok.encode("The capital of France is")
    seq = Sequence(ids, SamplingParams(temperature=0.0, max_tokens=8))
    dw.allocator.ensure(seq.block_table, seq.num_tokens, dw.block_size)
    seq.num_cached_tokens = 0
    seq.num_scheduled_tokens = seq.num_tokens
    first = dw.run([seq], True)[0]
    payload = extract_kv(dw.kv_cache, seq.block_table)
    dw.allocator.free_blocks(seq.block_table)

    out = []
    dw.decode(payload, KVMeta(0, len(ids), first, 0.0, 8, False, config.eos),
              emit=out.append)
    assert out[0] == first
    assert 1 <= len(out) <= 8
