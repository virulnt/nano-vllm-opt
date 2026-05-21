import torch
from torch import nn

from tests.benchmarks.quality_utils import (
    collect_quant_linears,
    fingerprint_chunks,
    sequence_nll,
)


class _QuantLinear(nn.Linear):
    quantizable = True


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([nn.Module()])
        self.model.layers[0].self_attn = nn.Module()
        self.model.layers[0].self_attn.qkv_proj = _QuantLinear(4, 12)
        self.model.layers[0].mlp = nn.Module()
        self.model.layers[0].mlp.down_proj = _QuantLinear(8, 4)


def test_collect_quant_linears_keeps_projection_order():
    found = collect_quant_linears(_Model())

    assert [(layer, projection) for layer, projection, _ in found] == [
        (0, "qkv"),
        (0, "down"),
    ]


def test_sequence_nll_matches_cross_entropy():
    logits = torch.tensor([[1.0, 0.0], [0.5, 1.5], [2.0, -1.0]])
    ids = [0, 1, 0]

    actual = sequence_nll(logits, ids, row_block=1)
    expected = float(
        torch.nn.functional.cross_entropy(logits[:-1], torch.tensor(ids[1:]), reduction="sum")
    )

    assert actual == expected


def test_fingerprint_chunks_is_order_sensitive():
    chunks = [[1, 2], [3, 4]]

    assert fingerprint_chunks(chunks) != fingerprint_chunks(chunks[::-1])
