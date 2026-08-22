"""QuantizedLinear 的权重存储、weight loader 量化与 forward 数值正确性测试。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import os

import pytest
import torch
import torch.distributed as dist

# 本文件每个用例都要真实 CUDA（Triton kernel / CUDA graph / 设备张量），
# 由根 conftest 的 gpu marker 钩子统一在无卡环境跳过。
pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module", autouse=True)
def _dist():
    if not dist.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "localhost")
        os.environ.setdefault("MASTER_PORT", "29599")
        dist.init_process_group("gloo", world_size=1, rank=0)
    torch.set_default_device("cuda")
    torch.set_default_dtype(torch.float16)  # 对齐引擎：模型在 hf_config.dtype(fp16) 下构建
    yield
    # 必须还原：默认设备/dtype 是进程级全局状态，不还原会泄漏给之后所有测试，
    # 让整个套件的结果依赖执行顺序（例如 CPU 张量比较会撞上 cuda 默认设备）
    torch.set_default_device("cpu")
    torch.set_default_dtype(torch.float32)


def test_row_parallel_int8_matches_fp16():
    from myvllm.layers.linear import RowParallelLinear, set_quant_mode

    torch.manual_seed(0)
    N, K = 512, 1024
    w = torch.randn(N, K, dtype=torch.float16) * 0.1

    set_quant_mode(None)
    fp = RowParallelLinear(K, N)
    fp.weight_loader(fp.weight, w.clone())

    set_quant_mode("int8")
    q = RowParallelLinear(K, N)
    assert q.weight.dtype == torch.int8
    assert hasattr(q, "weight_scale")
    q.weight_loader(q.weight, w.clone())

    x = torch.randn(8, K, dtype=torch.float16) * 0.5
    ref = fp(x)
    out = q(x)
    rel = (out.float() - ref.float()).norm() / ref.float().norm()
    assert rel < 0.05, f"rel {rel:.4f}"
    set_quant_mode(None)


def test_qkv_int8_fused_shards():
    from myvllm.layers.linear import QKVParallelLinear, set_quant_mode
    from myvllm.layers.quant import quant_per_channel

    torch.manual_seed(1)
    hidden, head_dim, nh, nkv = 1024, 128, 8, 8
    set_quant_mode("int8")
    q = QKVParallelLinear(hidden, head_dim, nh, nkv)
    assert q.weight.dtype == torch.int8
    weights = [
        torch.randn(nh * head_dim, hidden, dtype=torch.float16) * 0.1,
        torch.randn(nkv * head_dim, hidden, dtype=torch.float16) * 0.1,
        torch.randn(nkv * head_dim, hidden, dtype=torch.float16) * 0.1,
    ]
    for shard_id, weight in zip(("q", "k", "v"), weights, strict=True):
        q.weight_loader(q.weight, weight, shard_id)
    expected = [quant_per_channel(weight) for weight in weights]

    assert torch.equal(q.weight, torch.cat([item[0] for item in expected]))
    assert torch.equal(q.weight_scale, torch.cat([item[1] for item in expected]))
    set_quant_mode(None)


def test_merged_int8_loader_preserves_output_offsets():
    from myvllm.layers.linear import MergedColumnParallelLinear, set_quant_mode
    from myvllm.layers.quant import quant_per_channel

    torch.manual_seed(2)
    set_quant_mode("int8")
    linear = MergedColumnParallelLinear(256, [128, 256])
    weights = [torch.randn(128, 256), torch.randn(256, 256)]
    for shard_id, weight in enumerate(weights):
        linear.weight_loader(linear.weight, weight, shard_id)
    expected = [quant_per_channel(weight) for weight in weights]

    assert torch.equal(linear.weight, torch.cat([item[0] for item in expected]))
    assert torch.equal(linear.weight_scale, torch.cat([item[1] for item in expected]))
    set_quant_mode(None)


def test_default_off_is_fp16():
    from myvllm.layers.linear import RowParallelLinear, set_quant_mode

    set_quant_mode(None)
    lin = RowParallelLinear(256, 128)
    assert lin.weight.dtype == torch.get_default_dtype()
    assert lin.weight_scale is None


def _make_quantized_linear(kind):
    from myvllm.layers.linear import (
        ColumnParallelLinear,
        MergedColumnParallelLinear,
        QKVParallelLinear,
        RowParallelLinear,
    )

    if kind == "column":
        return ColumnParallelLinear(256, 384, bias=True)
    if kind == "merged":
        return MergedColumnParallelLinear(256, [128, 256], bias=True)
    if kind == "qkv":
        return QKVParallelLinear(256, 64, 4, 2, bias=True)
    if kind == "row":
        return RowParallelLinear(256, 384, bias=True)
    raise AssertionError(kind)


@pytest.mark.parametrize("kind", ["column", "merged", "qkv", "row"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_forward_quantized_matches_dynamic_forward_without_requantizing(kind, dtype, monkeypatch):
    from myvllm.layers import linear as linear_module
    from myvllm.layers.linear import set_quant_mode
    from myvllm.layers.quant import quant_per_token

    torch.manual_seed(20260722)
    set_quant_mode("w8a8_int8")
    old_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        linear = _make_quantized_linear(kind)
        linear.weight.data.random_(-127, 128)
        linear.weight_scale.copy_(torch.rand_like(linear.weight_scale) * 0.01 + 1e-3)
        linear.bias.data.normal_()
        x = torch.randn(8, 256, dtype=dtype)
        x_q, x_scale = quant_per_token(x)

        expected = linear(x)
        monkeypatch.setattr(
            linear_module,
            "quant_per_token",
            lambda _x: pytest.fail("forward_quantized 不得重复量化输入"),
        )
        actual = linear.forward_quantized(x_q, x_scale)

        assert torch.equal(actual, expected)
        assert actual.dtype == dtype
    finally:
        torch.set_default_dtype(old_dtype)
        set_quant_mode(None)


def test_forward_quantized_rejects_non_w8a8_modes():
    from myvllm.layers.linear import ColumnParallelLinear, set_quant_mode

    set_quant_mode(None)
    try:
        linear = ColumnParallelLinear(256, 128)
        with pytest.raises(RuntimeError, match="W8A8"):
            linear.forward_quantized(
                torch.zeros(1, 256, dtype=torch.int8),
                torch.ones(1, dtype=torch.float32),
            )
    finally:
        set_quant_mode(None)


@pytest.mark.parametrize("problem", ["activation_dtype", "scale_dtype", "scale_shape", "k_shape"])
def test_forward_quantized_validates_input_contract(problem):
    from myvllm.layers.linear import ColumnParallelLinear, set_quant_mode

    set_quant_mode("w8a8_int8")
    try:
        linear = ColumnParallelLinear(256, 128)
        x_q = torch.zeros(2, 256, dtype=torch.int8)
        x_scale = torch.ones(2, dtype=torch.float32)
        if problem == "activation_dtype":
            x_q = x_q.to(torch.float16)
        elif problem == "scale_dtype":
            x_scale = x_scale.to(torch.float16)
        elif problem == "scale_shape":
            x_scale = x_scale[:, None]
        else:
            x_q = torch.zeros(2, 128, dtype=torch.int8)

        with pytest.raises((TypeError, ValueError)):
            linear.forward_quantized(x_q, x_scale)
    finally:
        set_quant_mode(None)
