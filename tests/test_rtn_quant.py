"""RTN 量化与内部 W4 打包格式验证。

这些纯函数作为 compressed-tensors loader 与 W4 kernel 的数值 oracle；生产量化统一
由 llm-compressor 完成。

运行: pytest tests/test_rtn_quant.py -v
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import pytest

from myvllm.quant.rtn import (
    GPTQ_ZERO_POINT,
    GPTQ_V1_STORED_ZERO,
    PACK_FACTOR,
    dequant_gptq_sym,
    make_g_idx,
    make_qzeros_v1_sym,
    pack_int4_gptq,
    quantize_group_sym,
    unpack_int4_gptq,
)


@pytest.mark.parametrize("k,n", [(128, 64), (256, 8), (2560, 4096), (1024, 128)])
def test_pack_unpack_roundtrip_bit_exact(k, n):
    """随机 nibble 打包再解包，必须逐元素位精确还原。"""
    torch.manual_seed(0)
    q = torch.randint(0, 16, (k, n), dtype=torch.uint8)
    packed = pack_int4_gptq(q)
    assert packed.shape == (k // PACK_FACTOR, n)
    assert packed.dtype == torch.int32
    assert torch.equal(unpack_int4_gptq(packed), q)


def test_pack_handles_high_nibble_without_overflow():
    """最高位那个 nibble 取 15 时会走 15 << 28，必须不溢出丢位。"""
    q = torch.full((8, 4), 15, dtype=torch.uint8)
    packed = pack_int4_gptq(q)
    assert torch.equal(unpack_int4_gptq(packed), q)


@pytest.mark.parametrize("n,k", [(64, 128), (512, 256), (128, 1024)])
def test_quantize_dequantize_error_matches_theory(n, k):
    """g128 对称 4bit 的相对误差应落在理论值附近。

    理论推导（高斯权重）：一个 128 元素的 group，absmax 期望约 2.87σ，故量化步长
    step = absmax / 7 ≈ 0.41σ；舍入误差在 ±step/2 上近似均匀，RMS = step/√12
    ≈ 0.118σ。权重本身的 RMS 是 σ，所以相对误差 ≈ 0.118——4bit 就是这个量级。

    用双侧带而非单侧上界：下界能挡住"测试退化成自己跟自己比"这类假绿。
    注意别把这个数与 test_marlin_gemm.py 的 3e-2 混淆——那是 GEMM 输出的误差，
    沿 K 累加会把舍入噪声平均掉，自然远小于逐权重误差。
    """
    torch.manual_seed(0)
    g_size = 128
    w = torch.randn(n, k, dtype=torch.float32)
    q, scales = quantize_group_sym(w, g_size)
    assert q.shape == (k, n) and q.dtype == torch.uint8
    assert scales.shape == (k // g_size, n) and scales.dtype == torch.float16
    assert int(q.min()) >= 0 and int(q.max()) <= 15

    dq = dequant_gptq_sym(pack_int4_gptq(q), scales, g_size)
    assert dq.shape == (n, k)
    rel = (dq.float() - w).norm() / w.norm()
    assert 0.08 < rel < 0.15, f"相对误差 {rel:.4f} 偏离 4bit 理论值 0.118"


def test_zero_point_constants():
    """v1 存 7、真实零点 8——两者分开命名，防止魔数混用。"""
    assert GPTQ_ZERO_POINT == 8
    assert GPTQ_V1_STORED_ZERO == 7


def test_make_qzeros_and_g_idx():
    g_size = 128
    k, n = 512, 64
    qz = make_qzeros_v1_sym(k, n, g_size)
    assert qz.shape == (k // g_size, n // PACK_FACTOR)
    assert qz.dtype == torch.int32
    # 每个 int32 的 8 个 nibble 都是 v1 的存储值 7
    assert torch.all(qz == 0x77777777)

    gi = make_g_idx(k, g_size)
    assert gi.dtype == torch.int32
    assert torch.equal(gi, torch.arange(k, dtype=torch.int32, device=gi.device) // g_size)

