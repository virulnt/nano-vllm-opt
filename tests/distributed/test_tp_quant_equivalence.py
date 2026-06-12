"""坑2 验证：TP row-parallel 下 W8A8 的 per-rank 独立量化 + fp16 求和，
数学上等价于全量 fp16（在量化误差内），无需跨 rank 协调 scale。

单卡起不了 tp>1（model_runner 会 set_device(rank=1) 失败），故单进程模拟：
沿 K(输入维) 切 tp 份，每份用自己的 per-token/per-channel scale 独立 int8_gemm，
出 fp16 部分积再相加 —— 这正是 RowParallelLinear.forward 在 tp>1 下做的事
（int8_gemm 出 fp16 -> dist.all_reduce 求和）。
运行: pytest tests/test_tp_quant_equivalence.py (需 CUDA)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn.functional as F
import pytest

from myvllm.kernels.triton_int8_gemm import int8_gemm
from myvllm.layers.quant import quant_per_token, quant_per_channel

# 本文件每个用例都要真实 CUDA（Triton kernel / CUDA graph / 设备张量），
# 由根 conftest 的 gpu marker 钩子统一在无卡环境跳过。
pytestmark = pytest.mark.gpu


def _quant_matmul(x, w):
    """单 rank：per-token 量化 x、per-channel 量化 w，int8 gemm 反量化回 x.dtype。"""
    x_q, x_s = quant_per_token(x)
    w_q, w_s = quant_per_channel(w)
    # 两条 scale 契约不同且不得混用：激活 FP32（运行期动态算）、权重 FP16（落盘 dtype）。
    # int8_gemm 的 epilogue 把两者都提升到 FP32 再乘，所以这里混错了不会报错、只会
    # 悄悄掉精度——必须在调用点断言。
    assert x_s.dtype == torch.float32, "激活 scale 契约是 FP32"
    assert w_s.dtype == torch.float16, "权重 scale 契约是 FP16"
    return int8_gemm(x_q, w_q, x_s, w_s, out_dtype=x.dtype)


@pytest.mark.parametrize("tp", [2, 4])
def test_row_parallel_tp_split_equivalence(tp):
    torch.manual_seed(0)
    M, N, K = 32, 512, 2048
    x = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.5
    w = torch.randn(N, K, device="cuda", dtype=torch.float16) * 0.1

    ref = F.linear(x, w)  # 全量 fp16 参考

    # tp=1 量化基线：衡量纯量化误差
    single = _quant_matmul(x, w)
    rel_single = (single.float() - ref.float()).norm() / ref.float().norm()

    # 模拟 tp: 沿 K 切 tp 份，每份独立量化(各自 scale)，各自 int8_gemm 出 fp16
    # 部分积，再 fp16 相加（等价 all_reduce）。各 rank 之间不共享任何 scale。
    Ksplit = K // tp
    acc = torch.zeros(M, N, device="cuda", dtype=torch.float16)
    for r in range(tp):
        xr = x[:, r * Ksplit:(r + 1) * Ksplit].contiguous()
        wr = w[:, r * Ksplit:(r + 1) * Ksplit].contiguous()
        acc = acc + _quant_matmul(xr, wr)
    rel_tp = (acc.float() - ref.float()).norm() / ref.float().norm()

    print(f"\ntp={tp}: rel_single={rel_single:.4%}  rel_tp={rel_tp:.4%}")
    # 关键断言：per-rank 独立 scale + fp16 求和后，误差仍在量化量级（不爆炸）。
    assert rel_tp < 0.03, f"tp 切分误差 {rel_tp:.4%} 超量化量级，per-rank 独立 scale 不成立"
