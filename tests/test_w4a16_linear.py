"""w4a16 量化模式插桩：权重存储形状（GPTQ 原生 packed int4 + group scale）。

GPTQ 原生 layout：沿输入维 K 每 8 个 int4 打包进一个 int32，输出维 N 在 dim 1，
故 weight 形状 (K//8, N)、weight_scale 形状 (K//g, N)。

运行: pytest tests/test_w4a16_linear.py -v
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.distributed as dist

from myvllm.layers.linear import set_quant_mode, ColumnParallelLinear, RowParallelLinear


def _ensure_pg():
    if not dist.is_initialized():
        dist.init_process_group("gloo", init_method="tcp://127.0.0.1:29555", rank=0, world_size=1)


def test_w4a16_weight_shapes():
    _ensure_pg()
    set_quant_mode("w4a16")
    try:
        lin = ColumnParallelLinear(512, 256)               # K=512, N=256
        assert lin.weight.dtype == torch.int32             # packed
        assert lin.weight.shape == (512 // 8, 256)         # (K//8, N)：沿 K 打包
        assert lin.weight_scale.shape == (512 // 128, 256)  # (K//g, N), g128
        assert lin.g_size == 128
    finally:
        set_quant_mode(None)


def test_w4a16_rowparallel_shapes():
    _ensure_pg()
    set_quant_mode("w4a16")
    try:
        lin = RowParallelLinear(1024, 128)                 # K=1024, N=128
        assert lin.weight.shape == (1024 // 8, 128)         # (K//8, N)
        assert lin.weight_scale.shape == (1024 // 128, 128)  # (K//g, N)
    finally:
        set_quant_mode(None)


def test_fp16_mode_unchanged():
    _ensure_pg()
    set_quant_mode(None)
    lin = ColumnParallelLinear(512, 256)
    assert lin.weight.dtype == torch.float32 or lin.weight.dtype == torch.float16
    assert lin.weight.shape == (256, 512)
    assert lin.weight_scale is None
