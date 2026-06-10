"""compressed-tensors 到 nano-vllm 内部布局的位精确验证。"""

import pytest
import torch
from torch import nn
from safetensors.torch import save_file

from myvllm.quant.compressed_tensors import (
    scale_to_internal,
    unpack_weight_packed,
    w4_packed_to_internal,
)
from myvllm.utils.loader import load_model


def _pack_signed(values: torch.Tensor, bits: int) -> torch.Tensor:
    unsigned = values.to(torch.int32) + (1 << (bits - 1))
    per_word = 32 // bits
    padded = torch.nn.functional.pad(
        unsigned, (0, (-unsigned.shape[1]) % per_word)
    )
    shifts = torch.arange(0, 32, bits, dtype=torch.int32)
    return (padded.reshape(values.shape[0], -1, per_word) << shifts).sum(-1).to(torch.int32)


@pytest.mark.parametrize("bits", [4, 8])
def test_unpack_standard_packed_is_bit_exact(bits):
    torch.manual_seed(bits)
    low, high = -(1 << (bits - 1)), (1 << (bits - 1))
    values = torch.randint(low, high, (13, 257), dtype=torch.int8)
    packed = _pack_signed(values, bits)
    assert torch.equal(unpack_weight_packed(packed, values.shape, bits), values)


def test_w4_layout_conversion_is_transpose_without_repacking():
    values = torch.randint(-8, 8, (64, 256), dtype=torch.int8)
    packed = _pack_signed(values, 4)
    internal = w4_packed_to_internal(packed, values.shape)
    assert torch.equal(internal, packed.T.contiguous())


def test_scale_layouts_cover_w4_and_w8():
    w4 = torch.randn(64, 2, dtype=torch.float16)
    assert torch.equal(scale_to_internal(w4, (2, 64)), w4.T.contiguous())
    w8 = torch.randn(64, 1, dtype=torch.float16)
    assert torch.equal(scale_to_internal(w8, (64,)), w8[:, 0])


class _W4Module(nn.Module):
    def __init__(self, n: int, k: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(k // 8, n, dtype=torch.int32), requires_grad=False)
        self.weight_scale = nn.Parameter(torch.empty(k // 128, n, dtype=torch.float16), requires_grad=False)


class _W8Module(nn.Module):
    def __init__(self, n: int, k: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n, k, dtype=torch.int8), requires_grad=False)
        self.register_buffer("weight_scale", torch.empty(n, dtype=torch.float16))


@pytest.mark.parametrize("bits", [4, 8])
def test_loader_consumes_standard_checkpoint_without_requantizing(tmp_path, bits):
    n, k = 64, 256
    low, high = -(1 << (bits - 1)), (1 << (bits - 1))
    values = torch.randint(low, high, (n, k), dtype=torch.int8)
    packed = _pack_signed(values, bits)
    if bits == 4:
        scale = torch.randn(n, k // 128, dtype=torch.float16)
        model = nn.Module()
        model.layer = _W4Module(n, k)
        expected_weight = packed.T.contiguous()
        expected_scale = scale.T.contiguous()
    else:
        scale = torch.randn(n, 1, dtype=torch.float16)
        model = nn.Module()
        model.layer = _W8Module(n, k)
        expected_weight = values
        expected_scale = scale[:, 0]
    save_file(
        {
            "layer.weight_packed": packed,
            "layer.weight_scale": scale,
            "layer.weight_shape": torch.tensor([n, k]),
        },
        tmp_path / "model.safetensors",
    )
    load_model(model, str(tmp_path))
    assert torch.equal(model.layer.weight, expected_weight)
    assert torch.equal(model.layer.weight_scale, expected_scale)
