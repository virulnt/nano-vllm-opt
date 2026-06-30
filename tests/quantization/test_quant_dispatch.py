"""W8A8 operator backend 配置解析测试。"""

from types import SimpleNamespace

import pytest


def test_config_accepts_explicit_cuda_int8_producer_backend(tmp_path, monkeypatch):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        "myvllm.config.inspect_quant_artifact",
        lambda *args, **kwargs: SimpleNamespace(path=str(model), execution_plan="w8a8_int8"),
    )
    monkeypatch.setattr(
        "myvllm.config.AutoConfig.from_pretrained",
        lambda _path: SimpleNamespace(max_position_embeddings=1024),
    )
    from myvllm.config import Config

    config = Config(
        str(model), quantization="w8a8_int8", w8a8_int8_producer_backend="cuda"
    )
    assert config.w8a8_int8_producer_backend == "cuda"


def test_config_rejects_cuda_int8_producer_backend_for_non_int8(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    from myvllm.config import Config

    with pytest.raises(ValueError, match="只能与 quantization='w8a8_int8'"):
        Config(str(model), w8a8_int8_producer_backend="cuda")


@pytest.mark.parametrize("backend", ["cuda", "cutlass"])
def test_config_accepts_explicit_int8_gemm_backend(backend, tmp_path, monkeypatch):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        "myvllm.config.inspect_quant_artifact",
        lambda *args, **kwargs: SimpleNamespace(path=str(model), execution_plan="w8a8_int8"),
    )
    monkeypatch.setattr(
        "myvllm.config.AutoConfig.from_pretrained",
        lambda _path: SimpleNamespace(max_position_embeddings=1024),
    )
    from myvllm.config import Config

    config = Config(str(model), quantization="w8a8_int8", w8a8_int8_gemm_backend=backend)
    assert config.w8a8_int8_gemm_backend == backend


def test_config_defaults_int8_gemm_backend_to_triton(tmp_path, monkeypatch):
    """默认值必须保持 triton：本次迁移不改变既有复现路径。"""
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        "myvllm.config.AutoConfig.from_pretrained",
        lambda _path: SimpleNamespace(max_position_embeddings=1024),
    )
    from myvllm.config import Config

    assert Config(str(model)).w8a8_int8_gemm_backend == "triton"


def test_config_rejects_int8_gemm_backend_for_non_int8(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    from myvllm.config import Config

    with pytest.raises(ValueError, match="只能与 quantization='w8a8_int8'"):
        Config(str(model), w8a8_int8_gemm_backend="cutlass")


def test_config_rejects_unknown_int8_gemm_backend(tmp_path):
    """未知取值在 __post_init__ 就被拒，不留到构造 Linear 层才失败。"""
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    from myvllm.config import Config

    with pytest.raises(ValueError, match="w8a8_int8_gemm_backend"):
        Config(str(model), w8a8_int8_gemm_backend="cute")


def test_config_accepts_explicit_cuda_fp8_producer_backend(tmp_path, monkeypatch):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        "myvllm.config.inspect_quant_artifact",
        lambda *args, **kwargs: SimpleNamespace(path=str(model), execution_plan="w8a8_fp8"),
    )
    monkeypatch.setattr(
        "myvllm.config.AutoConfig.from_pretrained",
        lambda _path: SimpleNamespace(max_position_embeddings=1024),
    )
    from myvllm.config import Config

    config = Config(str(model), quantization="w8a8_fp8", w8a8_fp8_producer_backend="cuda")
    assert config.w8a8_fp8_producer_backend == "cuda"


def test_config_rejects_cuda_fp8_producer_backend_for_non_fp8(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    from myvllm.config import Config

    with pytest.raises(ValueError, match="只能与 quantization='w8a8_fp8'"):
        Config(str(model), w8a8_fp8_producer_backend="cuda")


def test_config_rejects_unknown_fp8_producer_backend(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    from myvllm.config import Config

    with pytest.raises(ValueError, match="w8a8_fp8_producer_backend"):
        Config(str(model), w8a8_fp8_producer_backend="cutlass")


# --- operator_backend 主开关（P6） -------------------------------------------


def _config_for_backend(tmp_path, monkeypatch, **kwargs):
    model = tmp_path / "model"
    model.mkdir(exist_ok=True)
    (model / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        "myvllm.config.inspect_quant_artifact",
        lambda *a, **k: SimpleNamespace(
            path=str(model), execution_plan=kwargs.get("quantization")
        ),
    )
    monkeypatch.setattr(
        "myvllm.config.AutoConfig.from_pretrained",
        lambda _p: SimpleNamespace(max_position_embeddings=1024),
    )
    from myvllm.config import Config

    return Config(str(model), **kwargs)


_BACKEND_FIELDS = (
    "attention_backend",
    "w8a8_int8_producer_backend",
    "w8a8_fp8_producer_backend",
    "w8a8_int8_gemm_backend",
    "w8a8_fp8_gemm_backend",
)


def test_operator_backend_default_is_cutlass(tmp_path, monkeypatch):
    """未显式传 operator_backend 时走当前默认 "cutlass"（用户在迁移完成后的决定）。

    不覆盖 quantization 时 GEMM/producer 字段不生效（见量化作用域用例），
    这里只断言与 quantization 无关的 attention_backend 确实解析为 cuda。
    """
    config = _config_for_backend(tmp_path, monkeypatch)
    assert config.operator_backend == "cutlass"
    assert config.attention_backend == "cuda"


def test_explicit_operator_backend_triton_restores_historical_defaults(
    tmp_path, monkeypatch
):
    """显式传 "triton" 必须逐字段还原历史默认值——这是保留旧复现路径的唯一方式。"""
    config = _config_for_backend(tmp_path, monkeypatch, operator_backend="triton")
    assert {f: getattr(config, f) for f in _BACKEND_FIELDS} == {
        "attention_backend": "triton",
        "w8a8_int8_producer_backend": "triton",
        "w8a8_fp8_producer_backend": "triton",
        "w8a8_int8_gemm_backend": "triton",
        "w8a8_fp8_gemm_backend": "auto_probe",
    }


def test_operator_backend_cutlass_routes_gemm_to_cutlass_and_rest_to_cuda(
    tmp_path, monkeypatch
):
    """cutlass 只对有 CUTLASS 实现的 GEMM 生效，其余算子族解析为 cuda。"""
    config = _config_for_backend(
        tmp_path, monkeypatch, quantization="w8a8_int8", operator_backend="cutlass"
    )
    assert config.attention_backend == "cuda"
    assert config.w8a8_int8_producer_backend == "cuda"
    assert config.w8a8_int8_gemm_backend == "cutlass"


def test_operator_backend_cuda_routes_gemm_to_cutlass(tmp_path, monkeypatch):
    """主开关表达性能取向而非实现来源：GEMM 两种实现都有时取实测更快的 CUTLASS。

    手写 CUDA 的两个 GEMM 是数值对拍基线（dp4a 走 CUDA core、FP8 是每线程一个输出
    元素的 V1），只能由显式子字段选中，见
    `test_explicit_subfield_selects_handwritten_cuda_gemm`。
    """
    config = _config_for_backend(
        tmp_path, monkeypatch, quantization="w8a8_fp8", operator_backend="cuda"
    )
    assert config.attention_backend == "cuda"
    assert config.w8a8_fp8_producer_backend == "cuda"
    assert config.w8a8_fp8_gemm_backend == "cutlass"


def test_operator_backend_cuda_and_cutlass_resolve_identically(tmp_path, monkeypatch):
    """两个性能取向值当前逐字段相同；不相同时说明有算子族的实测排序变了。"""
    as_cuda = _config_for_backend(
        tmp_path, monkeypatch, quantization="w8a8_int8", operator_backend="cuda"
    )
    as_cutlass = _config_for_backend(
        tmp_path, monkeypatch, quantization="w8a8_int8", operator_backend="cutlass"
    )
    assert {f: getattr(as_cuda, f) for f in _BACKEND_FIELDS} == {
        f: getattr(as_cutlass, f) for f in _BACKEND_FIELDS
    }


def test_explicit_subfield_selects_handwritten_cuda_gemm(tmp_path, monkeypatch):
    """对拍基线仍然可达：主开关不再选中手写 CUDA GEMM，显式子字段必须能选中。"""
    config = _config_for_backend(
        tmp_path,
        monkeypatch,
        quantization="w8a8_int8",
        operator_backend="cuda",
        w8a8_int8_gemm_backend="cuda",
    )
    assert config.w8a8_int8_gemm_backend == "cuda"
    # 未显式指定的字段仍按主开关解析。
    assert config.w8a8_int8_producer_backend == "cuda"


def test_explicit_subfield_wins_over_operator_backend(tmp_path, monkeypatch):
    """显式子字段必须压过主开关——这正是子字段默认值取 None 而非 'triton' 的理由。

    若默认值是 "triton"，就无法区分「用户显式要 Triton」与「用户没传」，
    `operator_backend="cutlass"` 会静默覆盖前者，属于禁止的隐式路径切换。
    """
    config = _config_for_backend(
        tmp_path,
        monkeypatch,
        quantization="w8a8_int8",
        operator_backend="cutlass",
        w8a8_int8_gemm_backend="triton",
    )
    assert config.w8a8_int8_gemm_backend == "triton"
    # 未显式指定的字段仍按主开关解析。
    assert config.attention_backend == "cuda"


def test_operator_backend_leaves_quant_scoped_fields_at_default_when_mode_mismatches(
    tmp_path, monkeypatch
):
    """未量化模型上 operator_backend='cutlass' 不得把 GEMM 字段填成 cutlass。

    那些字段的既有断言要求非默认值必须搭配对应的 quantization；填了就会让主开关在
    普通 FP16 模型上直接构造失败。
    """
    config = _config_for_backend(tmp_path, monkeypatch, operator_backend="cutlass")
    assert config.quantization is None
    assert config.w8a8_int8_gemm_backend == "triton"
    assert config.w8a8_fp8_gemm_backend == "auto_probe"
    # 与量化无关的 attention 仍然生效。
    assert config.attention_backend == "cuda"


def test_operator_backend_rejects_unknown_value(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="operator_backend"):
        _config_for_backend(tmp_path, monkeypatch, operator_backend="cute")
