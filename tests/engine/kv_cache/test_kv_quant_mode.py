"""`KVQuantMode` 与 `kvcache_dtype` 的命名兼容层测试。`"int8"` 保留为 `int8_per_token_head` 的输入别名，二者行为必须一致。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import os
from types import SimpleNamespace

import pytest
import torch

from myvllm.engine.kv_layout import build_kv_cache, kv_block_bytes
from operators.kv_cache.contracts import (
    KVQuantMode as OperatorKVQuantMode,
    has_scale_cache as operator_has_scale_cache,
    payload_dtype as operator_payload_dtype,
    quant_bounds as operator_quant_bounds,
)
from myvllm.engine.kv_quant import (
    CANONICAL_KVCACHE_DTYPES,
    KVQuantMode,
    get_kv_quant_mode,
    normalize_kvcache_dtype,
)

INT8 = "int8_per_token_head"
FP8 = "fp8_per_token_head"


def make_hf():
    # 与 test_kv_layout.py 同一份近似形状，便于两个文件的数字互相对照
    return SimpleNamespace(
        num_hidden_layers=28,
        num_key_value_heads=8,
        num_attention_heads=32,
        hidden_size=4096,
        head_dim=128,
        dtype=torch.float16,
    )


def local_model_or_skip() -> str:
    model = os.environ.get("MYVLLM_TEST_MODEL_4B", os.path.expanduser("~/huggingface/Qwen3-4B"))
    if not os.path.isdir(model):
        pytest.skip("需要本地模型目录")
    return model


def test_engine_kv_quant_reexports_operator_contract_identity():
    from myvllm.engine.kv_quant import has_scale_cache, payload_dtype, quant_bounds

    assert KVQuantMode is OperatorKVQuantMode
    assert payload_dtype is operator_payload_dtype
    assert quant_bounds is operator_quant_bounds
    assert has_scale_cache is operator_has_scale_cache


def test_canonical_names_are_the_three_documented_ones():
    assert CANONICAL_KVCACHE_DTYPES == ("fp16", INT8, FP8)


@pytest.mark.parametrize(
    "name, expected",
    [
        ("fp16", KVQuantMode.NONE),
        (INT8, KVQuantMode.INT8_PER_TOKEN_HEAD),
        (FP8, KVQuantMode.FP8_PER_TOKEN_HEAD),
        ("int8", KVQuantMode.INT8_PER_TOKEN_HEAD),  # 历史别名
    ],
)
def test_get_kv_quant_mode_maps_names_and_alias(name, expected):
    assert get_kv_quant_mode(name) is expected


def test_alias_normalizes_to_canonical_name():
    assert normalize_kvcache_dtype("int8") == INT8
    # 规范名自身必须是不动点，否则 Config 会反复改写字段
    for name in CANONICAL_KVCACHE_DTYPES:
        assert normalize_kvcache_dtype(name) == name


@pytest.mark.parametrize("name", ["fp8", "int4", "INT8", "", "uint8"])
def test_unknown_name_raises_value_error(name):
    with pytest.raises(ValueError, match="未知 kvcache_dtype"):
        get_kv_quant_mode(name)


def test_alias_and_canonical_give_identical_block_bytes():
    hf = make_hf()
    alias = kv_block_bytes(hf, 16, "int8")
    canonical = kv_block_bytes(hf, 16, INT8)
    assert alias == canonical, f"别名 {alias} != 规范名 {canonical}"


def test_alias_and_canonical_build_identical_cache_tensors():
    hf = make_hf()
    built = [
        build_kv_cache(hf, num_blocks=4, block_size=16, kvcache_dtype=name, device="cpu") for name in ("int8", INT8)
    ]
    for alias_tensor, canonical_tensor in zip(*built):
        assert alias_tensor.shape == canonical_tensor.shape
        assert alias_tensor.dtype == canonical_tensor.dtype


def test_fp8_layout_uses_the_same_scale_only_footprint_as_int8():
    hf = make_hf()
    # FP8 与 INT8 都是 1 B payload + FP32 scale，必须是干净的等足迹对照。
    assert kv_block_bytes(hf, 16, FP8) == kv_block_bytes(hf, 16, INT8)
    payload, scales, score_sum = build_kv_cache(hf, num_blocks=4, block_size=16, kvcache_dtype=FP8, device="cpu")
    assert payload.dtype == torch.float8_e4m3fn
    assert scales is not None and scales.dtype == torch.float32
    assert score_sum is not None and score_sum.dtype == torch.float32


def test_config_normalizes_alias_in_place():
    from myvllm.config import Config

    model = local_model_or_skip()
    config = Config(model, kvcache_dtype="int8")
    assert config.kvcache_dtype == INT8
    assert get_kv_quant_mode(config.kvcache_dtype) is KVQuantMode.INT8_PER_TOKEN_HEAD


def test_config_rejects_unknown_kvcache_dtype():
    from myvllm.config import Config

    model = local_model_or_skip()
    with pytest.raises(ValueError, match="未知 kvcache_dtype"):
        Config(model, kvcache_dtype="fp8")


def test_active_eviction_accepts_all_supported_kv_payload_modes():
    from myvllm.config import Config

    model = local_model_or_skip()
    for name, canonical in (("fp16", "fp16"), ("int8", INT8), (INT8, INT8), (FP8, FP8)):
        config = Config(model, kvcache_dtype=name, kv_eviction_min_retained_tokens=2048)
        assert config.kvcache_dtype == canonical


def test_config_accepts_cuda_attention_backend_with_int8_kv():
    """T13a：attention_backend 允许显式 "cuda"，也允许显式 "triton"。

    默认值不在这里断言：`operator_backend` 默认 "cutlass" 时
    `attention_backend` 解析为 "cuda"，见
    `tests/quantization/test_quant_dispatch.py` 的 operator_backend 系列用例。
    """
    from myvllm.config import Config

    model = local_model_or_skip()
    config = Config(model, kvcache_dtype="int8", attention_backend="cuda")
    assert config.attention_backend == "cuda"
    assert Config(model, attention_backend="triton").attention_backend == "triton"


def test_config_accepts_cuda_attention_backend_with_fp16_kv():
    """原精度 CUDA store/prefill/decode 已接线，可显式选择。"""
    from myvllm.config import Config

    model = local_model_or_skip()
    config = Config(model, kvcache_dtype="fp16", attention_backend="cuda")
    assert config.attention_backend == "cuda"


def test_config_accepts_cuda_attention_backend_with_fp8_kv():
    """FP8 CUDA decode 是显式 native 路径；Config 不得把它误拒在构造期。"""
    from myvllm.config import Config

    model = local_model_or_skip()
    config = Config(model, kvcache_dtype=FP8, attention_backend="cuda")
    assert config.attention_backend == "cuda"


def test_build_kv_backend_dispatches_by_mode():
    from myvllm.engine.kv_backend import build_kv_backend

    assert build_kv_backend("int8") is build_kv_backend(INT8)
    assert build_kv_backend("fp16") is not build_kv_backend(INT8)
    with pytest.raises(ValueError, match="不支持 flash_attn"):
        build_kv_backend(INT8, attention_backend="flash_attn")
    fp8_backend = build_kv_backend(FP8)
    assert fp8_backend is not build_kv_backend(INT8)
    assert fp8_backend.payload_dtype == torch.float8_e4m3fn
    with pytest.raises(ValueError, match="不支持 flash_attn"):
        build_kv_backend(FP8, attention_backend="flash_attn")
    with pytest.raises(ValueError, match="未知 kvcache_dtype"):
        build_kv_backend("int4")
