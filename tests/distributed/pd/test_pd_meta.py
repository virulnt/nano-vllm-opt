from types import SimpleNamespace

import pytest

from myvllm.engine.pd_engine import KVMeta, PDEngine
from myvllm.sampling_params import SamplingParams


def test_kvmeta_fields():
    m = KVMeta(req_id=1, seq_len=5, first_token=42, temperature=0.0, max_tokens=8, ignore_eos=False, eos=151645)
    assert m.seq_len == 5 and m.first_token == 42 and m.eos == 151645


def test_pd_engine_rejects_distribution_filters_instead_of_dropping_them():
    shell = SimpleNamespace(tokenizer=SimpleNamespace(encode=lambda prompt: [1]), last_stats={})
    with pytest.raises(ValueError, match="PD engine"):
        PDEngine.generate(shell, ["prompt"], SamplingParams(top_p=0.8))
