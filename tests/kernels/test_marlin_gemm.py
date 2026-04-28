"""W4A16 Triton/Marlin 双后端数值一致性测试。"""

import pytest
import torch
from types import SimpleNamespace

from myvllm.kernels.triton_w4a16 import w4a16_gemm as triton_gemm
from myvllm.quant.rtn import dequant_gptq_sym, pack_int4_gptq, quantize_group_sym

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")


def test_marlin_wrapper_uses_kernel_hub_contract(monkeypatch):
    """无需下载二进制即可锁定 Kernel Hub 的 Marlin Python 调用契约。"""
    import myvllm.kernels.marlin_gemm as module

    calls = {}

    class FakeKernel:
        scalar_types = SimpleNamespace(uint4b8=object())

        @staticmethod
        def gptq_marlin_repack(qweight, perm, size_k, size_n, num_bits):
            calls["repack"] = (qweight.shape, perm.numel(), size_k, size_n, num_bits)
            return qweight

        @staticmethod
        def gptq_marlin_gemm(*args):
            calls["gemm"] = args
            return torch.zeros((args[10], args[11]), dtype=args[0].dtype)

    module._CACHE.clear()
    monkeypatch.setattr(module, "_load_quantization_kernel", lambda: FakeKernel())
    x = torch.randn(2, 256, dtype=torch.float16)
    qweight = torch.zeros((32, 128), dtype=torch.int32)
    scales = torch.ones((2, 128), dtype=torch.float16)

    out = module.marlin_gemm(x, qweight, scales, 128)

    assert out.shape == (2, 128)
    assert calls["repack"] == (torch.Size([32, 128]), 0, 256, 128, 4)
    args = calls["gemm"]
    assert len(args) == 17
    assert args[1] is None
    assert args[4:8] == (None, None, None, None)
    assert args[10:13] == (2, 128, 256)
    assert args[13:] == (True, False, True, False)


def _weights(n: int, k: int, group_size: int):
    weight = torch.randn(n, k, dtype=torch.float16) * 0.1
    q, scales = quantize_group_sym(weight, group_size)
    packed = pack_int4_gptq(q)
    dense = dequant_gptq_sym(packed, scales, group_size)
    return packed.cuda(), scales.cuda(), dense.cuda()


@cuda
@pytest.mark.parametrize("m,n,k", [(1, 256, 512), (16, 512, 1024)])
def test_triton_w4a16_matches_dense(m, n, k):
    torch.manual_seed(0)
    x = torch.randn(m, k, device="cuda", dtype=torch.float16) * 0.5
    packed, scales, dense = _weights(n, k, 128)
    out = triton_gemm(x, packed, scales, 128)
    ref = x @ dense.t()
    rel = (out.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-6)
    assert rel < 0.03


@cuda
def test_precompiled_marlin_matches_dense():
    pytest.importorskip("kernels", reason="需要 marlin extra")
    from myvllm.kernels.marlin_gemm import marlin_available, marlin_gemm

    if not marlin_available():
        pytest.skip("当前环境没有匹配的预编译 Marlin kernel")
    torch.manual_seed(1)
    m, n, k = 16, 512, 1024
    x = torch.randn(m, k, device="cuda", dtype=torch.float16) * 0.5
    packed, scales, dense = _weights(n, k, 128)
    out = marlin_gemm(x, packed, scales, 128)
    ref = x @ dense.t()
    rel = (out.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-6)
    assert rel < 0.03
