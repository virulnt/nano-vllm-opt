from types import SimpleNamespace
from myvllm.engine.pd_engine import kv_bytes, blocks_needed


def test_kv_bytes_matches_block_formula():
    hf = SimpleNamespace(num_hidden_layers=28, num_key_value_heads=8,
                         hidden_size=1024, num_attention_heads=16,
                         dtype=SimpleNamespace(itemsize=2))
    hf.head_dim = 128
    block_size = 256
    seq_len = 300
    nb = blocks_needed(seq_len, block_size)             # 2 块
    expect = 2 * 28 * nb * block_size * 8 * 128 * 2
    assert kv_bytes(hf, seq_len, block_size) == expect
