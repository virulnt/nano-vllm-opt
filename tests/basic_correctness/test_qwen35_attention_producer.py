"""检查完整 Attention forward 的 gate stride 和预量化 consumer 接线，不依赖 attention backend。"""

import pytest
import torch
from torch import nn

from myvllm.models.qwen3_5 import Qwen3_5Attention


@pytest.mark.parametrize("fused", [False, True])
def test_attention_forward_routes_gate_and_payload_without_requantizing(monkeypatch, fused):
    import operators.fused_quant.cuda as cuda_quant

    packed = torch.arange(2 * 3 * 8, dtype=torch.float32).view(2, 3, 8)
    readout = torch.ones(2, 3, 4)
    q = torch.ones(2, 3, 4, dtype=torch.float8_e4m3fn)
    scale = torch.ones(2)
    calls = []

    def producer(x, gate):
        calls.append("producer")
        assert x.data_ptr() == readout.data_ptr()
        assert gate.data_ptr() == packed[..., 4:].data_ptr()
        assert gate.stride() == packed[..., 4:].stride()
        return q, scale

    class Projection(nn.Module):
        def forward(self, x):
            assert not fused, "fused path must not requantize via Linear.forward"
            calls.append("regular")
            torch.testing.assert_close(x, (readout * packed[..., 4:].sigmoid()).flatten(1))
            return x

        def forward_quantized(self, payload, s):
            assert fused
            calls.append("consumer")
            assert payload.data_ptr() == q.data_ptr() and payload.shape == (2, 12)
            assert s is scale
            return payload

    attn = object.__new__(Qwen3_5Attention)
    nn.Module.__init__(attn)
    attn.num_heads, attn.num_kv_heads, attn.head_dim = 3, 1, 4
    attn.attention_fp8_fused = fused
    attn.q_proj = lambda x: packed.flatten(1)
    attn.k_proj = attn.v_proj = lambda x: torch.ones(2, 4)
    attn.q_norm = attn.k_norm = nn.Identity()
    attn.rotary_emb = lambda positions, q, k: (q, k)
    attn.attn = lambda q, k, v: readout
    attn.o_proj = Projection()
    monkeypatch.setattr(cuda_quant, "attention_gate_quantized_fp8", producer)

    result = attn(torch.arange(2), torch.ones(2, 12))
    assert result.shape == (2, 12)
    assert calls == (["producer", "consumer"] if fused else ["regular"])
