"""QuantizedLinear：量化开关下权重存储、weight_loader 量化、forward 数值正确性。
单进程 world_size=1。运行: pytest tests/test_quantized_linear.py (需 CUDA)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import os
import torch
import torch.distributed as dist
import pytest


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
    torch.manual_seed(1)
    hidden, head_dim, nh, nkv = 1024, 128, 8, 8
    set_quant_mode("int8")
    q = QKVParallelLinear(hidden, head_dim, nh, nkv)
    assert q.weight.dtype == torch.int8
    # 三段各自加载并量化，不报错、scale 全部被写入(>0)
    wq = torch.randn(nh * head_dim, hidden, dtype=torch.float16) * 0.1
    wk = torch.randn(nkv * head_dim, hidden, dtype=torch.float16) * 0.1
    wv = torch.randn(nkv * head_dim, hidden, dtype=torch.float16) * 0.1
    q.weight_loader(q.weight, wq, "q")
    q.weight_loader(q.weight, wk, "k")
    q.weight_loader(q.weight, wv, "v")
    assert (q.weight_scale > 0).all()
    set_quant_mode(None)


def test_default_off_is_fp16():
    from myvllm.layers.linear import RowParallelLinear, set_quant_mode
    set_quant_mode(None)
    lin = RowParallelLinear(256, 128)
    assert lin.weight.dtype == torch.get_default_dtype()
    assert lin.weight_scale is None
