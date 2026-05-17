"""RTN 量化与 GPTQ v1 打包格式验证。

分层：合成往返与量化误差（纯 CPU 无依赖）；真 checkpoint 的格式断言、位精确往返
与反向反量化（硬门，零依赖）；与 GPTQModel 7.3.1 的对照（软门）。

运行: pytest tests/test_rtn_quant.py -v
"""
import json
import os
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


# ---- 真 checkpoint 验证（第零、二、四 a 层）----
#
# 参照物是 Stage 1 用的 GPTQ checkpoint。它由旧版 GPTQModel 产出，但格式与 7.3.1
# 的默认输出（FORMAT.GPTQ，即 v1）一致——这一点不当默认前提，由下面的第零层显式断言。

REF_CKPT = os.path.expanduser("~/huggingface/Qwen3-4B-gptq-w4a16")
# 我们自己的产物，由 scripts/rtn_quant.py 生成
RTN_CKPT = os.path.expanduser("~/huggingface/Qwen3-4B-rtn-w4a16")
REF_G_SIZE = 128
# 挑三层覆盖不同形状：方阵、GQA 的窄输出、MLP 的宽输入
REF_LAYERS = [
    "model.layers.0.self_attn.q_proj",
    "model.layers.0.self_attn.k_proj",
    "model.layers.0.mlp.down_proj",
]

needs_ref = pytest.mark.skipif(
    not os.path.isdir(REF_CKPT), reason=f"缺参照 checkpoint {REF_CKPT}"
)
needs_rtn = pytest.mark.skipif(
    not os.path.isdir(RTN_CKPT), reason=f"缺 RTN 产物 {RTN_CKPT}"
)


def _load_ref_layer(name: str, ckpt: str = REF_CKPT) -> dict[str, torch.Tensor]:
    """从 checkpoint 读一层的四个张量。"""
    from glob import glob

    from safetensors import safe_open

    want = {f"{name}.{s}" for s in ("qweight", "scales", "qzeros", "g_idx")}
    out: dict[str, torch.Tensor] = {}
    for shard in sorted(glob(os.path.join(ckpt, "*.safetensors"))):
        with safe_open(shard, "pt", "cpu") as f:
            for key in f.keys():
                if key in want:
                    out[key.rsplit(".", 1)[1]] = f.get_tensor(key)
    assert want == {f"{name}.{s}" for s in out}, f"{name} 在 {ckpt} 里不完整"
    return out


def _unpack_qzeros_along_n(qzeros: torch.Tensor) -> torch.Tensor:
    """qzeros 沿 N 打包，与 qweight 沿 K 打包方向不同，故单独一条解包路径。

    只服务测试——nano-vllm 运行时不读 qzeros，所以它不进 rtn.py 的公开接口。
    """
    rows, packed_n = qzeros.shape
    shifts = 4 * torch.arange(PACK_FACTOR, dtype=torch.int32, device=qzeros.device)
    z = (qzeros.unsqueeze(-1) >> shifts.view(1, 1, PACK_FACTOR)) & 0xF
    return z.reshape(rows, packed_n * PACK_FACTOR)


@pytest.mark.parametrize(
    "ckpt",
    [
        pytest.param(REF_CKPT, marks=needs_ref, id="gptq-ref"),
        pytest.param(RTN_CKPT, marks=needs_rtn, id="rtn-ours"),
    ],
)
def test_checkpoint_is_gptq_v1_sym(ckpt):
    """第零层：checkpoint 必须符合 v1 对称格式。

    两个都验：参照物过了，后面几层拿它当基准才有意义；我们自己的产物过了，才说明
    量化脚本落盘的东西和函数级测试验的是同一种格式——之前这一层只盯着参照物，
    产物本身（形状、g_idx、配置文件）是没有任何断言的。
    """
    with open(os.path.join(ckpt, "quantize_config.json")) as f:
        cfg = json.load(f)
    assert cfg["checkpoint_format"] == "gptq", f"{ckpt} 不是 v1 格式"
    assert cfg["bits"] == 4 and cfg["group_size"] == REF_G_SIZE
    assert cfg["sym"] is True and cfg["desc_act"] is False

    # 量化配置要落两处：GPTQModel 认 quantize_config.json，transformers 只认
    # config.json 里的这个字段，缺了就会把模型当 fp16 加载
    with open(os.path.join(ckpt, "config.json")) as f:
        model_cfg = json.load(f)
    assert model_cfg.get("quantization_config") == cfg, (
        f"{ckpt} 的 config.json 缺 quantization_config 或与 quantize_config.json 不一致"
    )

    t = _load_ref_layer(REF_LAYERS[0], ckpt)
    k = t["qweight"].shape[0] * PACK_FACTOR
    n = t["qweight"].shape[1]
    assert t["scales"].shape == (k // REF_G_SIZE, n)
    assert t["qzeros"].shape == (k // REF_G_SIZE, n // PACK_FACTOR)
    # v1 对称：每个 nibble 存 7
    assert torch.all(t["qzeros"] == 0x77777777), "qzeros 不是 v1 对称约定"
    assert torch.equal(
        t["g_idx"],
        torch.arange(k, dtype=torch.int32, device=t["g_idx"].device) // REF_G_SIZE,
    )


@needs_ref
@pytest.mark.parametrize("layer", REF_LAYERS)
def test_ref_checkpoint_repack_bit_exact(layer):
    """第二层：真实 qweight 解包再打包，必须与原 int32 逐位相等。

    这条证明我们的打包约定与 GPTQModel 完全一致，而不是自己跟自己一致。
    """
    qweight = _load_ref_layer(layer)["qweight"]
    assert torch.equal(pack_int4_gptq(unpack_int4_gptq(qweight)), qweight)


@needs_ref
@pytest.mark.parametrize("layer", REF_LAYERS)
def test_ref_checkpoint_dequant_matches_v1_formula(layer):
    """第四层 a：与 GPTQ v1 通用反量化公式逐元素比对（零依赖硬门）。

    守两个 nano-vllm 赖以生存的假设：v1 存 7 加 1 后确实是 8；desc_act=False 下
    g_idx 确实是顺序的。任一漂移都会让 Marlin 路径静默掉精度，这里让它显式炸掉。
    """
    t = _load_ref_layer(layer)
    q = unpack_int4_gptq(t["qweight"]).to(torch.float32)          # (K, N)
    g_idx = t["g_idx"].long()
    zeros = (_unpack_qzeros_along_n(t["qzeros"]) + 1).to(torch.float32)  # v1 +1 还原
    ref = t["scales"].float()[g_idx] * (q - zeros[g_idx])          # (K, N)

    ours = dequant_gptq_sym(t["qweight"], t["scales"], REF_G_SIZE)    # (N, K) fp16
    # 两边都是 float32 下"先减后乘"，浮点结果应位相同
    assert torch.equal(ours, ref.t().contiguous().to(torch.float16))


FP16_MODEL = os.path.expanduser("~/huggingface/Qwen3-4B")

needs_fp16 = pytest.mark.skipif(
    not os.path.isdir(FP16_MODEL), reason=f"缺 fp16 模型 {FP16_MODEL}"
)


def _load_fp16_weight(layer: str) -> torch.Tensor:
    from glob import glob

    from safetensors import safe_open

    key = f"{layer}.weight"
    for shard in sorted(glob(os.path.join(FP16_MODEL, "*.safetensors"))):
        with safe_open(shard, "pt", "cpu") as f:
            if key in f.keys():
                return f.get_tensor(key).float()
    raise AssertionError(f"{key} 不在 {FP16_MODEL}")


@needs_ref
@needs_fp16
@pytest.mark.parametrize("layer", REF_LAYERS)
def test_rtn_weight_error_has_correct_signature(layer):
    """在真实权重上验证 RTN 的两个特征——比 PPL 护栏紧得多，且不需要 GPU。

    其一，逐权重相对误差应落在 4bit 理论值 0.118 附近（真实权重峰度约 4，略高于
    高斯的 3，故实测约 0.12~0.13）。

    其二，也是更有判别力的一条：RTN 的逐权重误差必须 **小于** GPTQ 的。RTN 就是
    逐权重误差的最小化器；GPTQ 反而故意放大逐权重误差，去换 Hessian 加权后的输出
    误差最小。所以"我们的误差比 GPTQ 小"是正确 RTN 的签名——一旦这个不等号翻转，
    说明我们的量化实现坏了，而不是精度差一点。

    这条也解释了为什么 RTN 的 PPL 明显高于 GPTQ：那是补偿算法的价值，不是 bug。
    """
    w = _load_fp16_weight(layer)                                   # (N, K)
    q, scales = quantize_group_sym(w, REF_G_SIZE)
    ours = dequant_gptq_sym(pack_int4_gptq(q), scales, REF_G_SIZE).float()

    t = _load_ref_layer(layer)
    theirs = dequant_gptq_sym(t["qweight"], t["scales"], REF_G_SIZE).float()

    norm = w.norm()
    rel_rtn = ((ours - w).norm() / norm).item()
    rel_gptq = ((theirs - w).norm() / norm).item()

    assert 0.10 < rel_rtn < 0.15, f"RTN 逐权重误差 {rel_rtn:.4f} 偏离 4bit 理论值"
    assert rel_rtn < rel_gptq, (
        f"RTN 逐权重误差 {rel_rtn:.4f} 不应大于 GPTQ 的 {rel_gptq:.4f}——"
        "RTN 是该指标的最小化器，不等号翻转说明量化实现有问题"
    )


@needs_ref
def test_ref_dequant_matches_gptqmodel_torch_linear():
    """第四层 b（软门）：与 GPTQModel 7.3.1 的 TorchLinear.dequantize_weight() 对照。

    TorchLinear.REQUIRES_FORMAT_V2 = True，所以必须先做 v1→v2 转换（每 nibble +1）
    再 dequant；跳过这步结果会恰好差一个零点单位——那是格式代差，不是我们写错了。

    整体包在异常捕获里转 skip：7.3.1 已经改过一次类名（TorchQuantLinear →
    TorchLinear）与内核入口（pybind → torch.ops），这类上游漂移不该阻塞硬门。
    """
    pytest.importorskip("gptqmodel", reason="需要 GPTQModel 提供 TorchLinear 参考实现")
    from gptqmodel.nn_modules.qlinear.torch import TorchLinear
    from gptqmodel.utils.model import convert_gptq_v1_to_v2_format_module

    t = _load_ref_layer(REF_LAYERS[0])
    k = t["qweight"].shape[0] * PACK_FACTOR
    n = t["qweight"].shape[1]

    try:
        lin = TorchLinear(
            bits=4,
            group_size=REF_G_SIZE,
            sym=True,
            desc_act=False,
            in_features=k,
            out_features=n,
            bias=False,
            pack_dtype=torch.int32,
        )
        lin.qweight.data = t["qweight"].clone()
        lin.qzeros.data = t["qzeros"].clone()
        lin.scales.data = t["scales"].clone().to(lin.scales.dtype)
        lin.g_idx.data = t["g_idx"].clone()
        # post_init 建立 wf_unsqueeze_* 位移 buffer，dequantize_weight 依赖它们；
        # 必须在权重赋值之后调用——buffer 的 device 是从 qweight/g_idx 推出来的。
        lin.post_init()
        convert_gptq_v1_to_v2_format_module(lin, bits=4, pack_dtype=torch.int32)
        lin.eval()
        ref = lin.dequantize_weight()          # (K, N)
    except Exception as e:                      # 上游 API 漂移 → 跳过而非红
        pytest.skip(f"GPTQModel TorchLinear 参考路径不可用：{e}")

    ours = dequant_gptq_sym(t["qweight"], t["scales"], REF_G_SIZE)   # (N, K) fp16
    ref_nk = ref.float().t().contiguous()
    rel = (ours.float() - ref_nk).norm() / ref_nk.norm().clamp(min=1e-6)
    assert rel < 1e-3, f"与 TorchLinear 的相对误差 {rel:.2e} 过大"
