from types import SimpleNamespace

import pytest

from myvllm.engine import pd_engine
from myvllm.engine.pd_engine import KVMeta, PDEngine, _PDWorkerBase
from myvllm.engine.sequence import Sequence
from myvllm.sampling_params import SamplingParams


def test_kvmeta_fields():
    m = KVMeta(req_id=1, seq_len=5, first_token=42, temperature=0.0, max_tokens=8, ignore_eos=False, eos=151645)
    assert m.seq_len == 5 and m.first_token == 42 and m.eos == 151645


def test_pd_worker_syncs_sequence_block_size_before_setup(monkeypatch):
    class StopInitialization(Exception):
        pass

    config = SimpleNamespace(
        hf_config=SimpleNamespace(),
        kvcache_block_size=32,
        enforce_eager=True,
        attention_backend="triton",
        quantization=None,
    )

    def stop_initialization(self):
        raise StopInitialization

    monkeypatch.setattr(pd_engine, "set_attention_backend", lambda backend: None)
    monkeypatch.setattr(pd_engine, "set_quant_mode", lambda mode: None)
    monkeypatch.setattr(_PDWorkerBase, "_init_distributed", stop_initialization)
    previous_block_size = Sequence.block_size
    Sequence.block_size = 16
    try:
        with pytest.raises(StopInitialization):
            _PDWorkerBase(config, dist_url="unused")
        assert Sequence.block_size == 32
    finally:
        Sequence.block_size = previous_block_size


def test_pd_engine_rejects_distribution_filters_instead_of_dropping_them():
    shell = SimpleNamespace(tokenizer=SimpleNamespace(encode=lambda prompt: [1]), last_stats={})
    with pytest.raises(ValueError, match="PD engine"):
        PDEngine.generate(shell, ["prompt"], SamplingParams(top_p=0.8))
