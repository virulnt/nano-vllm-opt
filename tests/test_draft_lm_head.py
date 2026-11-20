"""Draft-only LM Head unit tests; CPU cases do not require a GPU or model weights."""

import pytest
import torch
import torch.nn.functional as F

from myvllm.engine.draft_lm_head import DraftLMHead


def test_bf16_full_vocab_keeps_target_weight_and_greedy_tokens():
    weight = torch.randn(64, 32, dtype=torch.bfloat16)
    hidden = torch.randn(3, 32, dtype=torch.bfloat16)
    head = DraftLMHead(weight, dtype="bf16")
    assert head.weight.data_ptr() == weight.data_ptr()
    torch.testing.assert_close(head.argmax(hidden), F.linear(hidden, weight).argmax(dim=-1))


def test_bf16_subset_preserves_original_token_ids():
    weight = torch.randn(64, 32, dtype=torch.bfloat16)
    ids = torch.tensor([3, 17, 8, 41], dtype=torch.int64)
    hidden = torch.randn(3, 32, dtype=torch.bfloat16)
    head = DraftLMHead(weight, dtype="bf16", vocab_ids=ids)
    expected = ids[F.linear(hidden, weight.index_select(0, ids)).argmax(dim=-1)]
    torch.testing.assert_close(head.argmax(hidden), expected)


def test_fp8_rowwise_quantization_and_subset_chunking():
    weight = torch.randn(1031, 32, dtype=torch.bfloat16) * 0.1
    weight[0].zero_()
    before = weight.clone()
    # Reverse selection checks correct row mapping across a quantization chunk boundary.
    ids = torch.arange(1030, -1, -1, dtype=torch.int64)
    head = DraftLMHead(weight, dtype="fp8", vocab_ids=ids)
    assert head.weight.shape == (1031, 32)
    assert head.weight.dtype == torch.float8_e4m3fn
    assert head.weight_scale.shape == (1031,)
    assert (head.weight_scale > 0).all().item()
    torch.testing.assert_close(weight, before, rtol=0, atol=0)
    expected = weight.index_select(0, ids).float()
    recovered = head.weight.float() * head.weight_scale[:, None]
    torch.testing.assert_close(recovered, expected, rtol=0.08, atol=0.015)


def test_invalid_dtype_is_rejected():
    with pytest.raises(ValueError):
        DraftLMHead(torch.empty(4, 16, dtype=torch.bfloat16), dtype="nvfp4")


@pytest.mark.gpu
def test_fp8_draft_argmax_returns_original_vocab_ids():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("requires SM89+ CUDA GPU")
    weight = torch.randn(256, 128, device="cuda", dtype=torch.bfloat16)
    ids = torch.arange(128, device="cuda", dtype=torch.int64)
    hidden = torch.randn(8, 128, device="cuda", dtype=torch.bfloat16)
    head = DraftLMHead(weight, dtype="fp8", vocab_ids=ids)
    tokens = head.argmax(hidden)
    assert tokens.shape == (8,)
    assert tokens.dtype == torch.int64
    assert torch.isin(tokens, ids).all().item()
