"""Qwen3 decode Q/K Norm + RoPE + 量化 KV store 原生融合核。"""

import pytest
import torch

from operators.kv_cache.cuda import fused_qk_norm_rope_quant_store
from operators.kv_cache.pytorch import scatter_fp8_reference, scatter_int8_reference
from tests.benchmarks.decode_qkv_fusion import INT8_MAX_LSB, QK_ATOL
from tests.helpers.qk_norm_rope_oracle import qk_norm_rope_oracle

pytestmark = pytest.mark.gpu

H_Q, H_KV, D, BLOCK = 32, 8, 128, 16
Q_SIZE, KV_SIZE = H_Q * D, H_KV * D


def _case(
    tokens: int,
    dtype: torch.dtype,
    *,
    with_padding: bool = True,
    payload_dtype: torch.dtype = torch.int8,
):
    torch.manual_seed(1000 + tokens)
    qkv = torch.randn(tokens, Q_SIZE + 2 * KV_SIZE, dtype=dtype, device="cuda")
    q_weight = torch.randn(D, dtype=dtype, device="cuda")
    k_weight = torch.randn(D, dtype=dtype, device="cuda")
    positions = torch.tensor(
        [0, 1, 15, 16, 1023, 4095, 17, 3][:tokens],
        dtype=torch.int64,
        device="cuda",
    )
    if tokens > 8:
        positions = torch.arange(tokens, dtype=torch.int64, device="cuda") % 4096
        positions[::7] = 15
    slots = torch.arange(tokens, dtype=torch.int32, device="cuda")
    if with_padding and tokens:
        slots[::5] = -1
    blocks = max(3, (tokens + BLOCK - 1) // BLOCK)
    shape = (blocks, BLOCK, H_KV, D)
    k_cache = torch.full(shape, 13, dtype=payload_dtype, device="cuda")
    v_cache = torch.full_like(k_cache, -17)
    k_scales = torch.full(shape[:-1], -2.0, dtype=torch.float32, device="cuda")
    v_scales = torch.full_like(k_scales, 3.0)
    max_position = 4096
    inv_freq = 1.0 / (
        1_000_000 ** (torch.arange(0, D, 2, dtype=torch.float32, device="cuda") / D)
    )
    freqs = torch.outer(torch.arange(max_position, device="cuda").float(), inv_freq)
    cos_sin = torch.cat((freqs.cos(), freqs.sin()), dim=-1).unsqueeze(1)
    return {
        "qkv": qkv,
        "positions": positions,
        "q_weight": q_weight,
        "k_weight": k_weight,
        "cos_sin": cos_sin,
        "slots": slots,
        "cache": (k_cache, v_cache, k_scales, v_scales),
    }


def _run(case, score_sum=None, *, layer_id=0):
    return fused_qk_norm_rope_quant_store(
        case["qkv"],
        case["positions"],
        case["q_weight"],
        case["k_weight"],
        1e-6,
        case["cos_sin"],
        case["slots"],
        *case["cache"],
        score_sum=score_sum,
        layer_id=layer_id,
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("tokens", [0, 1, 2, 8, 32, 128, 512])
def test_fused_int8_matches_independent_oracle(dtype, tokens):
    case = _case(tokens, dtype)
    original_qkv = case["qkv"].clone()
    expected_cache = tuple(tensor.clone() for tensor in case["cache"])
    q_raw, k_raw, v_raw = original_qkv.split((Q_SIZE, KV_SIZE, KV_SIZE), dim=-1)
    q_expected, k_expected = qk_norm_rope_oracle(
        q_raw.view(tokens, H_Q, D),
        k_raw.view(tokens, H_KV, D),
        case["q_weight"],
        case["k_weight"],
        1e-6,
        case["cos_sin"],
        case["positions"],
    )
    scatter_int8_reference(
        k_expected,
        v_raw.view(tokens, H_KV, D),
        case["slots"],
        *expected_cache,
    )

    query = _run(case)
    torch.cuda.synchronize()

    assert query.shape == (tokens, H_Q, D)
    assert query.dtype == dtype
    assert query.untyped_storage().data_ptr() == case["qkv"].untyped_storage().data_ptr()
    torch.testing.assert_close(query, q_expected, rtol=0.0, atol=QK_ATOL[dtype])
    assert torch.equal(case["qkv"][:, Q_SIZE:], original_qkv[:, Q_SIZE:])

    payload_diff = (
        case["cache"][0].to(torch.int16) - expected_cache[0].to(torch.int16)
    ).abs()
    assert int(payload_diff.max().item()) <= INT8_MAX_LSB
    assert torch.equal(case["cache"][1], expected_cache[1])
    torch.testing.assert_close(case["cache"][2], expected_cache[2], rtol=1e-6, atol=1e-7)
    assert torch.equal(case["cache"][3], expected_cache[3])


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fused_int8_boundary_inputs_cross_blocks_and_repeat_positions(dtype):
    case = _case(8, dtype, with_padding=False)
    case["positions"].copy_(torch.tensor([4095, 16, 16, 0, 1023, 15, 1, 4095], device="cuda"))
    case["slots"].copy_(torch.tensor([15, 16, 31, 32, -1, 7, 23, 1], dtype=torch.int32, device="cuda"))
    case["qkv"].zero_()
    case["qkv"][0].fill_(1.5)
    case["qkv"][1, Q_SIZE + 17] = torch.finfo(dtype).max
    case["qkv"][2, Q_SIZE + KV_SIZE + 31] = -torch.finfo(dtype).max
    case["qkv"][3, Q_SIZE + 63] = 1000.0
    original = case["qkv"].clone()
    expected_cache = tuple(tensor.clone() for tensor in case["cache"])
    q_raw, k_raw, v_raw = original.split((Q_SIZE, KV_SIZE, KV_SIZE), dim=-1)
    q_expected, k_expected = qk_norm_rope_oracle(
        q_raw.view(8, H_Q, D),
        k_raw.view(8, H_KV, D),
        case["q_weight"],
        case["k_weight"],
        1e-6,
        case["cos_sin"],
        case["positions"],
    )
    scatter_int8_reference(
        k_expected, v_raw.view(8, H_KV, D), case["slots"], *expected_cache
    )

    query = _run(case)
    torch.cuda.synchronize()

    torch.testing.assert_close(query, q_expected, rtol=0.0, atol=QK_ATOL[dtype])
    for actual, expected in zip(case["cache"], expected_cache):
        if actual.dtype == torch.int8:
            assert int((actual.to(torch.int16) - expected.to(torch.int16)).abs().max().item()) <= 1
        else:
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("payload_dtype", [torch.int8, torch.float8_e4m3fn])
@pytest.mark.parametrize(("target", "invalid"), [("k", float("nan")), ("v", float("inf"))])
def test_fused_nonfinite_sides_are_independent(payload_dtype, target, invalid):
    case = _case(1, torch.float16, with_padding=False, payload_dtype=payload_dtype)
    offset = Q_SIZE if target == "k" else Q_SIZE + KV_SIZE
    case["qkv"][0, offset] = invalid

    _run(case)
    torch.cuda.synchronize()

    payload = case["cache"][0 if target == "k" else 1][0, 0, 0]
    scale = case["cache"][2 if target == "k" else 3][0, 0, 0]
    other_payload = case["cache"][1 if target == "k" else 0][0, 0, 0]
    assert torch.equal(payload, torch.zeros_like(payload))
    assert scale.item() == 1.0
    assert torch.count_nonzero(other_payload).item() > 0


def test_fused_int8_is_one_launch_and_keeps_padding_sentinels():
    case = _case(8, torch.bfloat16)
    _run(case)
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as profile:
        _run(case)
    torch.cuda.synchronize()
    kernels = [
        event.name
        for event in profile.events()
        if event.device_type == torch.autograd.DeviceType.CUDA
    ]
    assert len(kernels) == 1, kernels

    padding_slots = torch.arange(8, device="cuda")[case["slots"] == -1]
    for slot in padding_slots.tolist():
        # slot_mapping=-1 不代表物理 slot=token；这些 token 没有任何目标地址。
        # 检查预填哨兵仍覆盖未被其它 token 命中的同号物理 slot。
        assert torch.all(case["cache"][0].view(-1, H_KV, D)[slot] == 13)
        assert torch.all(case["cache"][1].view(-1, H_KV, D)[slot] == -17)
        assert torch.all(case["cache"][2].view(-1, H_KV)[slot] == -2.0)
        assert torch.all(case["cache"][3].view(-1, H_KV)[slot] == 3.0)


def _ordered_fp8_codes(payload: torch.Tensor) -> torch.Tensor:
    bits = payload.view(torch.uint8).to(torch.int16)
    magnitude = bits & 0x7F
    return torch.where((bits & 0x80) != 0, 0x80 - magnitude, 0x80 + magnitude)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fused_fp8_payload_and_score_match_independent_oracle(dtype):
    case = _case(8, dtype, payload_dtype=torch.float8_e4m3fn)
    original = case["qkv"].clone()
    expected_cache = tuple(tensor.clone() for tensor in case["cache"])
    actual_score = torch.full_like(case["cache"][2], -3.0)
    expected_score = actual_score.clone()
    q_raw, k_raw, v_raw = original.split((Q_SIZE, KV_SIZE, KV_SIZE), dim=-1)
    _, k_expected = qk_norm_rope_oracle(
        q_raw.view(8, H_Q, D),
        k_raw.view(8, H_KV, D),
        case["q_weight"],
        case["k_weight"],
        1e-6,
        case["cos_sin"],
        case["positions"],
    )
    scatter_fp8_reference(
        k_expected,
        v_raw.view(8, H_KV, D),
        case["slots"],
        *expected_cache,
        score_sum=expected_score,
        layer_id=0,
    )

    _run(case, actual_score, layer_id=0)
    torch.cuda.synchronize()

    valid = case["slots"][case["slots"] != -1].long()
    for actual, expected, actual_scale, expected_scale in (
        (case["cache"][0], expected_cache[0], case["cache"][2], expected_cache[2]),
        (case["cache"][1], expected_cache[1], case["cache"][3], expected_cache[3]),
    ):
        actual_payload = actual.view(-1, H_KV, D)[valid]
        expected_payload = expected.view(-1, H_KV, D)[valid]
        ulp = (_ordered_fp8_codes(actual_payload) - _ordered_fp8_codes(expected_payload)).abs()
        mismatch = (actual_payload.view(torch.uint8) != expected_payload.view(torch.uint8)).float().mean()
        assert int(ulp.max().item()) <= 1
        assert float(mismatch.item()) <= 0.01
        torch.testing.assert_close(
            actual_scale.view(-1, H_KV)[valid],
            expected_scale.view(-1, H_KV)[valid],
            rtol=1e-5,
            atol=0.0,
        )
    torch.testing.assert_close(actual_score, expected_score, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("payload_dtype", [torch.int8, torch.float8_e4m3fn])
@pytest.mark.parametrize("layer_id", [0, 1])
def test_fused_score_saturates_when_finite_ratio_exceeds_fp32(payload_dtype, layer_id):
    case = _case(1, torch.bfloat16, with_padding=False, payload_dtype=payload_dtype)
    case["qkv"].zero_()
    case["qkv"][:, Q_SIZE + KV_SIZE :].fill_(torch.finfo(torch.bfloat16).max)
    maximum = torch.finfo(torch.float32).max
    initial = maximum * 0.75 if layer_id else -3.0
    score = torch.full_like(case["cache"][2], initial)

    _run(case, score, layer_id=layer_id)
    torch.cuda.synchronize()

    assert torch.isfinite(score).all()
    assert torch.all(score.view(-1, H_KV)[0] == maximum)


def test_fused_score_layer_zero_overwrites_and_later_layer_accumulates():
    case = _case(4, torch.bfloat16, with_padding=False)
    score = torch.full_like(case["cache"][2], -9.0)
    original = case["qkv"].clone()

    _run(case, score, layer_id=0)
    first = score.clone()
    case["qkv"].copy_(original)
    _run(case, score, layer_id=1)
    torch.cuda.synchronize()

    valid = case["slots"].long()
    actual = score.view(-1, H_KV)[valid]
    expected = first.view(-1, H_KV)[valid] * 2.0
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_fused_quantized_cuda_graph_replay_uses_new_inputs_and_slots():
    case = _case(4, torch.bfloat16, with_padding=False, payload_dtype=torch.float8_e4m3fn)
    score = torch.full_like(case["cache"][2], -5.0)
    _run(case, score, layer_id=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run(case, score, layer_id=0)

    replacement = _case(4, torch.bfloat16, with_padding=False, payload_dtype=torch.float8_e4m3fn)
    replacement["slots"].add_(8)
    case["qkv"].copy_(replacement["qkv"])
    case["positions"].copy_(replacement["positions"].flip(0))
    case["slots"].copy_(replacement["slots"])
    for target, value in zip(case["cache"], (13.0, -17.0, -2.0, 3.0)):
        target.fill_(value)
    score.fill_(-5.0)
    allocated_after_capture = torch.cuda.memory_allocated()
    for _ in range(10):
        graph.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() == allocated_after_capture

    expected_cache = tuple(tensor.clone() for tensor in case["cache"])
    for target, value in zip(expected_cache, (13.0, -17.0, -2.0, 3.0)):
        target.fill_(value)
    expected_score = torch.full_like(score, -5.0)
    q_raw, k_raw, v_raw = replacement["qkv"].split((Q_SIZE, KV_SIZE, KV_SIZE), dim=-1)
    _, k_expected = qk_norm_rope_oracle(
        q_raw.view(4, H_Q, D),
        k_raw.view(4, H_KV, D),
        case["q_weight"],
        case["k_weight"],
        1e-6,
        case["cos_sin"],
        case["positions"],
    )
    scatter_fp8_reference(
        k_expected,
        v_raw.view(4, H_KV, D),
        case["slots"],
        *expected_cache,
        score_sum=expected_score,
        layer_id=0,
    )
    valid = case["slots"].long()
    for actual, expected in zip(case["cache"], expected_cache):
        actual_valid = actual.view(-1, H_KV, *actual.shape[3:])[valid]
        expected_valid = expected.view(-1, H_KV, *expected.shape[3:])[valid]
        if actual.dtype == torch.float32:
            torch.testing.assert_close(actual_valid, expected_valid, rtol=1e-5, atol=0.0)
        else:
            ulp = (_ordered_fp8_codes(actual_valid) - _ordered_fp8_codes(expected_valid)).abs()
            assert int(ulp.max().item()) <= 1
    torch.testing.assert_close(score, expected_score, rtol=1e-4, atol=1e-5)


def test_fused_quantized_rejects_non_frozen_geometry_and_score_layout():
    case = _case(1, torch.float16, with_padding=False)
    with pytest.raises(ValueError, match="score_sum"):
        _run(case, torch.zeros(1, 16, 7, dtype=torch.float32, device="cuda"))

    with pytest.raises(RuntimeError, match=r"\[M,6144\]"):
        _run({**case, "qkv": case["qkv"][:, :-1].contiguous()})
