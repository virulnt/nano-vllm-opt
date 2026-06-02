from myvllm.engine.pd_engine import KVMeta


def test_kvmeta_fields():
    m = KVMeta(req_id=1, seq_len=5, first_token=42,
               temperature=0.0, max_tokens=8, ignore_eos=False, eos=151645)
    assert m.seq_len == 5 and m.first_token == 42 and m.eos == 151645
