"""激活/权重量化：Triton per-token A8 与 PyTorch 参考的数值等价、边界与 graph 兼容。

两条 scale 契约在这里被分别钉死，防止被混为一谈：

    激活 scale = FP32（Stage 3 的有意升级：旧实现落 FP16，1e-8 下界直接下溢成 0）
    权重 scale = FP16（不随激活一起改，artifact 的 weight_scale 就是 FP16）

运行: pytest tests/test_quant.py -v (需 CUDA)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest
import torch

from operators.fused_quant.triton import quant_per_token as quant_per_token_triton
from myvllm.layers.quant import (
    quant_per_channel,
    quant_per_token,
    quant_per_token_reference,
)

# 本文件每个用例都要真实 CUDA（Triton kernel / CUDA graph / 设备张量），
# 由根 conftest 的 gpu marker 钩子统一在无卡环境跳过。
pytestmark = pytest.mark.gpu

# 真实 Qwen3-4B 会遇到的形状：hidden=2560、o_proj 输入 4096、down_proj 输入 9728；
# M 覆盖 decode(1)、小批(8)、非 2 次幂(33/257) 与 prefill 量级(128)
SHAPES = [(1, 2560), (8, 2560), (33, 4096), (128, 9728), (257, 9728)]
DTYPES = [torch.float16, torch.bfloat16]


def _make_input(kind: str, m: int, k: int, dtype: torch.dtype) -> torch.Tensor:
    torch.manual_seed(0)
    if kind == "normal":
        return (torch.randn(m, k, device="cuda", dtype=torch.float32) * 0.5).to(dtype)
    if kind == "zero":
        return torch.zeros(m, k, device="cuda", dtype=dtype)
    if kind == "tiny":
        # fp16 的最小非规格数约 6e-8：这一档专门打旧实现 `clamp(min=1e-8)` 再转 fp16
        # 归零的坑——scale 一旦变成 0，整行会静默变成 NaN/Inf
        return (torch.rand(m, k, device="cuda", dtype=torch.float32) * 1e-7).to(dtype)
    if kind == "single-outlier":
        x = (torch.randn(m, k, device="cuda", dtype=torch.float32) * 0.1)
        x[:, k // 3] = 40.0  # 单通道离群：per-token scale 会被它整体拉大
        return x.to(dtype)
    raise ValueError(kind)


# --- 数值等价 ------------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("m,k", SHAPES)
@pytest.mark.parametrize("kind", ["normal", "zero", "tiny", "single-outlier"])
def test_triton_matches_fp32_reference_within_1_lsb(kind, m, k, dtype):
    """Triton 量化值与 FP32 参考最多差 1 LSB；scale 因为都在 FP32 上算，必须逐位相等。"""
    x = _make_input(kind, m, k, dtype)
    q_ref, s_ref = quant_per_token_reference(x)
    q_tri, s_tri = quant_per_token_triton(x)

    assert q_tri.dtype == torch.int8 and q_tri.shape == (m, k)
    assert s_tri.dtype == torch.float32 and s_tri.shape == (m,)
    assert torch.equal(s_tri, s_ref), "scale 全程 FP32 计算，不应有任何偏差"
    diff = (q_tri.to(torch.int16) - q_ref.to(torch.int16)).abs().max().item()
    assert diff <= 1, f"{kind} {m}x{k} {dtype}: 量化值差 {diff} LSB"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("m,k", SHAPES)
def test_scale_is_finite_and_positive(m, k, dtype):
    """scale 必须恒为有限正数：它马上要当除数用，0 或 Inf 会静默污染整行激活。"""
    for kind in ("normal", "zero", "tiny", "single-outlier"):
        _, scale = quant_per_token_triton(_make_input(kind, m, k, dtype))
        assert torch.isfinite(scale).all(), f"{kind}: scale 出现非有限值"
        assert (scale > 0).all(), f"{kind}: scale 出现非正值"


@pytest.mark.parametrize("dtype", DTYPES)
def test_all_zero_row_gives_zero_q_and_unit_scale(dtype):
    """全零行的契约是 q=0、scale=1.0——不是 1e-8。

    取 1e-8 的旧写法在 FP16 下会下溢成 0，反量化时 0*0 看着没事，但只要有任何
    下游除以 scale 的路径就会炸；而 1.0 让整行退化成一个无害的恒等映射。
    """
    x = torch.randn(4, 512, device="cuda", dtype=dtype)
    x[1] = 0.0
    q, scale = quant_per_token_triton(x)
    assert scale[1].item() == 1.0
    assert (q[1] == 0).all()
    assert scale[0].item() != 1.0  # 非零行不受影响


@pytest.mark.parametrize("dtype", DTYPES)
def test_roundtrip_error_is_within_quantization_magnitude(dtype):
    x = (torch.randn(64, 1024, device="cuda", dtype=torch.float32) * 0.5).to(dtype)
    q, scale = quant_per_token_triton(x)
    recon = q.float() * scale[:, None]
    rel = (recon - x.float()).norm() / x.float().norm()
    assert rel < 0.02, f"rel {rel:.4f}"


# --- 契约：两种 scale 的 dtype 不同 ---------------------------------------------


def test_activation_scale_is_fp32():
    """热路径入口 quant_per_token 也必须给 FP32 scale，而不只是 triton 直调时给。"""
    x = torch.randn(8, 256, device="cuda", dtype=torch.float16)
    q, scale = quant_per_token(x)
    assert q.dtype == torch.int8
    assert scale.dtype == torch.float32, "激活 scale 契约是 FP32"


def test_weight_scale_stays_fp16():
    """权重 scale 不随激活一起升 FP32：artifact 里落盘的就是 FP16。"""
    w = torch.randn(896, 2048, device="cuda", dtype=torch.float16) * 0.1
    w_q, w_scale = quant_per_channel(w)
    assert w_q.dtype == torch.int8 and w_q.shape == (896, 2048)
    assert w_scale.dtype == torch.float16, "权重 scale 契约是 FP16"
    recon = w_q.float() * w_scale.float()[:, None]
    rel = (recon - w.float()).norm() / w.float().norm()
    assert rel < 0.02, f"rel {rel:.4f}"


# --- 形状与错误处理 ------------------------------------------------------------


def test_supports_arbitrary_leading_dims():
    """RMSNorm/独立测试会喂 [B, S, K]；q 恢复原 shape，scale 是前导维。"""
    x = torch.randn(2, 5, 512, device="cuda", dtype=torch.float16)
    q, scale = quant_per_token_triton(x)
    assert q.shape == (2, 5, 512)
    assert scale.shape == (2, 5)
    q_flat, s_flat = quant_per_token_triton(x.reshape(10, 512))
    assert torch.equal(q.reshape(10, 512), q_flat)
    assert torch.equal(scale.reshape(10), s_flat)


def test_non_contiguous_last_dim_is_rejected():
    """K 维不连续时按行读会取到错误元素，必须显式报错而不是算出垃圾。"""
    x = torch.randn(8, 512, device="cuda", dtype=torch.float16).t()
    assert x.stride(-1) != 1
    with pytest.raises(AssertionError):
        quant_per_token_triton(x)


def test_rejects_fp32_input():
    """只承诺 FP16/BF16：FP32 激活不在 W8A8 数据流里，静默接受会掩盖上游 dtype 错误。"""
    x = torch.randn(8, 512, device="cuda", dtype=torch.float32)
    with pytest.raises(AssertionError):
        quant_per_token_triton(x)


# --- CUDA graph ---------------------------------------------------------------


def test_no_host_sync():
    x = torch.randn(8, 256, device="cuda", dtype=torch.float16)
    q, scale = quant_per_token(x)
    assert q.is_cuda and scale.is_cuda


def test_cuda_graph_capture_and_replay_is_stable():
    """真实捕获/重放：换静态输入后 replay 必须与 eager 逐位一致，且可反复 replay。

    这是正确性契约而非性能测试——kernel 里一旦有 host 同步或动态分配，capture 会直接
    失败；而地址不稳定则表现为 replay 结果与 eager 不符。
    """
    torch.manual_seed(0)
    static_in = torch.randn(16, 2560, device="cuda", dtype=torch.float16)

    # JIT/autotune 必须在 capture 之外完成，否则捕获到的是编译期行为
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            quant_per_token_triton(static_in)
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_q, static_scale = quant_per_token_triton(static_in)

    for seed in range(3):
        torch.manual_seed(seed + 1)
        new_in = torch.randn(16, 2560, device="cuda", dtype=torch.float16)
        static_in.copy_(new_in)
        graph.replay()
        torch.cuda.synchronize()
        q_eager, s_eager = quant_per_token_triton(new_in)
        assert torch.equal(static_q, q_eager), f"seed={seed} replay 与 eager 不一致"
        assert torch.equal(static_scale, s_eager)
