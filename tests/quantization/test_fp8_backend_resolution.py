"""`myvllm/quant/backend.py` 的 FP8 GEMM backend 解析与 auto-probe 选路测试。"""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from myvllm.quant.artifact import (
    ARTIFACT_MANIFEST_FILENAME,
    ArtifactManifest,
    build_artifact_files,
    dump_canonical_json,
)
from myvllm.quant.backend import resolve_linear_backend
from myvllm.quant.scheme import ExecutionPlan


@pytest.fixture
def isolated_probe_cache(tmp_path, monkeypatch):
    """auto_probe 的磁盘缓存默认落在 `~/.cache/nano-vllm-opt/`；测试必须重定向到
    `tmp_path`，否则会污染用户真实缓存，也会被上一次测试跑残留的缓存污染
    （见 Commit 6："跨进程持久化"实现后的必然测试隔离要求）。"""
    monkeypatch.setenv("NANO_VLLM_FP8_AUTO_PROBE_CACHE", str(tmp_path / "fp8_gemm_auto_probe.json"))
    import myvllm.quant.backend as backend_module

    backend_module._auto_probe_cache.clear()
    yield
    backend_module._auto_probe_cache.clear()


def test_int8_plan_resolves_to_int8_gemm():
    from operators.gemm.triton import int8_gemm

    assert resolve_linear_backend(ExecutionPlan.W8A8_INT8) is int8_gemm


def test_fp8_plan_explicit_scaled_mm():
    from operators.quant_fp8.pytorch import fp8_gemm_scaled_mm

    fn = resolve_linear_backend(ExecutionPlan.W8A8_FP8, fp8_gemm_backend="scaled_mm")
    assert fn is fp8_gemm_scaled_mm


def test_fp8_plan_explicit_triton_epilogue():
    from operators.quant_fp8.triton import fp8_gemm_triton_epilogue

    fn = resolve_linear_backend(ExecutionPlan.W8A8_FP8, fp8_gemm_backend="triton_epilogue")
    assert fn is fp8_gemm_triton_epilogue


def test_fp8_plan_rejects_unknown_backend_name():
    with pytest.raises(ValueError):
        resolve_linear_backend(ExecutionPlan.W8A8_FP8, fp8_gemm_backend="not_a_backend")


def test_auto_probe_requires_shape_and_dtype():
    with pytest.raises(ValueError):
        resolve_linear_backend(ExecutionPlan.W8A8_FP8, fp8_gemm_backend="auto_probe")


@pytest.mark.gpu
def test_auto_probe_returns_working_callable_and_matches_oracle(isolated_probe_cache):
    from operators.quant_fp8.pytorch import reference_fp8_gemm

    gemm = resolve_linear_backend(
        ExecutionPlan.W8A8_FP8,
        n=256,
        k=512,
        output_dtype=torch.bfloat16,
        fp8_gemm_backend="auto_probe",
    )
    torch.manual_seed(0)
    m = 64
    a = (torch.randn(m, 512, device="cuda", dtype=torch.bfloat16) * 2).to(torch.float8_e4m3fn)
    b = (torch.randn(256, 512, device="cuda", dtype=torch.bfloat16) * 2).to(torch.float8_e4m3fn)
    a_scale = torch.rand(m, device="cuda") * 0.02 + 1e-3
    b_scale = torch.rand(256, device="cuda") * 0.02 + 1e-3

    out = gemm(a, b, a_scale, b_scale, out_dtype=torch.bfloat16)
    ref = reference_fp8_gemm(a, b, a_scale, b_scale, out_dtype=torch.bfloat16)
    signal = ref.double().pow(2).sum()
    noise = (out.double() - ref.double()).pow(2).sum()
    sqnr = float(10.0 * torch.log10(signal / noise)) if noise > 0 else float("inf")
    assert sqnr >= 20.0, f"SQNR {sqnr:.1f} dB 过低"


@pytest.mark.gpu
def test_auto_probe_caches_measurement_per_shape(monkeypatch, isolated_probe_cache):
    import myvllm.quant.backend as backend_module

    calls = []
    original = backend_module._measure_and_pick

    def counting(n, k, output_dtype):
        calls.append((n, k, output_dtype))
        return original(n, k, output_dtype)

    monkeypatch.setattr(backend_module, "_measure_and_pick", counting)

    resolve_linear_backend(
        ExecutionPlan.W8A8_FP8, n=128, k=256, output_dtype=torch.bfloat16, fp8_gemm_backend="auto_probe"
    )
    resolve_linear_backend(
        ExecutionPlan.W8A8_FP8, n=128, k=256, output_dtype=torch.bfloat16, fp8_gemm_backend="auto_probe"
    )
    assert len(calls) == 1, "同一 (N,K,out_dtype) 第二次解析不应重新实测"


@pytest.mark.gpu
def test_auto_probe_skips_scaled_mm_measurement_for_fp16_output(monkeypatch, isolated_probe_cache):
    """scaled_mm 只验证过 bf16 输出；fp16 输出时 auto_probe 不该去测它。"""
    import myvllm.quant.backend as backend_module

    scaled_mm_calls = []
    original = backend_module._time_gemm_ms

    def spy(fn, *args, **kwargs):
        if fn.__name__ == "fp8_gemm_scaled_mm":
            scaled_mm_calls.append(1)
        return original(fn, *args, **kwargs)

    monkeypatch.setattr(backend_module, "_time_gemm_ms", spy)

    resolve_linear_backend(
        ExecutionPlan.W8A8_FP8, n=128, k=256, output_dtype=torch.float16, fp8_gemm_backend="auto_probe"
    )
    assert scaled_mm_calls == [], "fp16 输出不该测 scaled_mm（它只验证过 bf16）"


@pytest.mark.gpu
def test_auto_probe_skips_scaled_mm_measurement_for_shape_not_divisible_by_16(monkeypatch, isolated_probe_cache):
    """cuBLASLt 要求 K、N 都整除 16（见 operators/quant_fp8/pytorch/baseline.py 的
    Commit 6 记录）；K/N 不整除 16 时 auto_probe 必须直接跳过 scaled_mm 测量，不能
    让测量本身因为 cuBLASLt 报错而崩溃。"""
    import myvllm.quant.backend as backend_module

    scaled_mm_calls = []
    original = backend_module._time_gemm_ms

    def spy(fn, *args, **kwargs):
        if fn.__name__ == "fp8_gemm_scaled_mm":
            scaled_mm_calls.append(1)
        return original(fn, *args, **kwargs)

    monkeypatch.setattr(backend_module, "_time_gemm_ms", spy)

    resolve_linear_backend(
        ExecutionPlan.W8A8_FP8, n=192, k=300, output_dtype=torch.bfloat16, fp8_gemm_backend="auto_probe"
    )
    assert scaled_mm_calls == [], "K 不整除 16 时不该测 scaled_mm"


@pytest.mark.gpu
def test_auto_probe_persists_measurement_across_process_cache_reset(isolated_probe_cache, monkeypatch):
    """Commit 6 核心行为：清空进程内缓存（模拟新进程）后，只要磁盘缓存文件还在，
    第二次解析必须直接命中磁盘、不重新实测。"""
    import myvllm.quant.backend as backend_module

    calls = []
    original = backend_module._measure_and_pick

    def counting(n, k, output_dtype):
        calls.append((n, k, output_dtype))
        return original(n, k, output_dtype)

    monkeypatch.setattr(backend_module, "_measure_and_pick", counting)

    resolve_linear_backend(
        ExecutionPlan.W8A8_FP8, n=128, k=256, output_dtype=torch.bfloat16, fp8_gemm_backend="auto_probe"
    )
    assert len(calls) == 1
    cache_path = backend_module._probe_cache_path()
    assert cache_path.is_file(), "首次测量后必须落盘"

    # 模拟新进程：只清空进程内缓存，磁盘文件保留。
    backend_module._auto_probe_cache.clear()
    resolve_linear_backend(
        ExecutionPlan.W8A8_FP8, n=128, k=256, output_dtype=torch.bfloat16, fp8_gemm_backend="auto_probe"
    )
    assert len(calls) == 1, "磁盘缓存命中时不应重新调用 _measure_and_pick"


@pytest.mark.gpu
def test_auto_probe_cache_miss_on_signature_mismatch(isolated_probe_cache, monkeypatch):
    """签名不匹配（GPU/torch/triton/probe 版本任一变化）必须当 cache miss 处理，
    不能拿旧签名下测出的 decisions 去消费当前环境。"""
    import myvllm.quant.backend as backend_module

    resolve_linear_backend(
        ExecutionPlan.W8A8_FP8, n=192, k=256, output_dtype=torch.bfloat16, fp8_gemm_backend="auto_probe"
    )
    cache_path = backend_module._probe_cache_path()
    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    assert len(payload["entries"]) == 1
    payload["entries"][0]["signature"]["torch_version"] = "not-the-real-version"
    cache_path.write_text(json.dumps(payload), encoding="utf-8")

    loaded = backend_module._load_cached_decisions(192, 256, torch.bfloat16)
    assert loaded is None, "签名不匹配必须视为 cache miss，不能返回不匹配环境测出的结果"


def test_auto_probe_corrupt_cache_file_degrades_to_miss_not_error(
    isolated_probe_cache,
):
    """磁盘缓存文件损坏时只应退化为 cache miss（记日志），不应抛异常向上传播——
    这是纯性能优化的软缓存，不属于 CLAUDE.md 禁止 silent fallback 的执行路径选择。"""
    import myvllm.quant.backend as backend_module

    cache_path = backend_module._probe_cache_path()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text("{not valid json", encoding="utf-8")

    assert backend_module._load_cached_decisions(1, 2, torch.bfloat16) is None


def test_auto_probe_partial_or_unknown_decisions_degrade_to_cache_miss(isolated_probe_cache, monkeypatch):
    """语法合法但缺 M 点或带未知 backend 的缓存也不能被当作命中。

    否则 dispatch 会在真实 M 点访问缺失 key，或把缓存中的任意字符串当成 backend，
    把可安全重测的软缓存损坏升级成运行期 KeyError。
    """
    import myvllm.quant.backend as backend_module

    signature = {"test": "signature"}
    monkeypatch.setattr(backend_module, "_probe_signature", lambda: signature)
    cache_path = backend_module._probe_cache_path()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    for decisions in ({"1": "scaled_mm"}, {str(m): "unknown" for m in backend_module._AUTO_PROBE_M_POINTS}):
        cache_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "entries": [
                        {
                            "signature": signature,
                            "n": 256,
                            "k": 512,
                            "out_dtype": str(torch.bfloat16),
                            "decisions": decisions,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        assert backend_module._load_cached_decisions(256, 512, torch.bfloat16) is None


def _minimal_fp8_artifact(root: Path) -> Path:
    """最小 FP8_DYNAMIC 产物：单层 down_proj，只为触发 Config 的自动探测与校验。"""
    root.mkdir()
    quant_config = {
        "quant_method": "compressed-tensors",
        "format": "float-quantized",
        "quantization_status": "compressed",
        "ignore": ["lm_head"],
        "config_groups": {
            "group_0": {
                "format": "float-quantized",
                "targets": ["Linear"],
                "weights": {
                    "num_bits": 8,
                    "type": "float",
                    "symmetric": True,
                    "strategy": "channel",
                    "dynamic": False,
                },
                "input_activations": {
                    "num_bits": 8,
                    "type": "float",
                    "symmetric": True,
                    "strategy": "token",
                    "dynamic": True,
                },
            }
        },
    }
    model_config = {
        "architectures": ["Qwen3ForCausalLM"],
        "hidden_size": 4,
        "intermediate_size": 8,
        "num_attention_heads": 3,
        "num_key_value_heads": 1,
        "head_dim": 2,
        "num_hidden_layers": 1,
        "vocab_size": 16,
        "tie_word_embeddings": True,
        "quantization_config": quant_config,
    }
    (root / "config.json").write_text(json.dumps(model_config), encoding="utf-8")
    shapes = {
        "model.layers.0.self_attn.q_proj": (6, 4),
        "model.layers.0.self_attn.k_proj": (2, 4),
        "model.layers.0.self_attn.v_proj": (2, 4),
        "model.layers.0.self_attn.o_proj": (4, 6),
        "model.layers.0.mlp.gate_proj": (8, 4),
        "model.layers.0.mlp.up_proj": (8, 4),
        "model.layers.0.mlp.down_proj": (4, 8),
    }
    tensors = {
        "model.embed_tokens.weight": torch.randn(16, 4, dtype=torch.bfloat16),
        "model.layers.0.input_layernorm.weight": torch.randn(4, dtype=torch.bfloat16),
        "model.layers.0.post_attention_layernorm.weight": torch.randn(4, dtype=torch.bfloat16),
        "model.layers.0.self_attn.q_norm.weight": torch.randn(2, dtype=torch.bfloat16),
        "model.layers.0.self_attn.k_norm.weight": torch.randn(2, dtype=torch.bfloat16),
        "model.norm.weight": torch.randn(4, dtype=torch.bfloat16),
    }
    for index, (prefix, shape) in enumerate(shapes.items(), start=1):
        tensors[f"{prefix}.weight"] = torch.full(shape, float(index), dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        tensors[f"{prefix}.weight_scale"] = torch.full((shape[0], 1), index / 10, dtype=torch.bfloat16)
    save_file(tensors, root / "model.safetensors")
    manifest = ArtifactManifest(
        model_version="Qwen-test@revision",
        quant_version="compressed-tensors-test",
        kernel_version="nano-vllm-opt-test",
        source_model="Qwen-test",
        source_revision="revision",
        created_at="2026-09-08T00:00:00+00:00",
        files=build_artifact_files(root, ("config.json", "model.safetensors")),
    )
    dump_canonical_json(manifest.to_json(), root / ARTIFACT_MANIFEST_FILENAME)
    return root


def test_config_accepts_fp8_with_default_producer_fusion(tmp_path, monkeypatch):
    """quantization='w8a8_fp8' 默认 w8a8_producer_fusion=True 现在可以直接构造
    Config——RMSNorm/SiLU 的 FP8 融合量化核已在 Commit 5 落地，不再需要显式关闭。"""
    from types import SimpleNamespace

    from myvllm.config import Config

    artifact = _minimal_fp8_artifact(tmp_path / "artifact")
    monkeypatch.setattr(
        "myvllm.config.AutoConfig.from_pretrained",
        lambda _path: SimpleNamespace(max_position_embeddings=128),
    )
    config = Config(str(artifact))
    assert config.quantization == "w8a8_fp8"
    assert config.w8a8_producer_fusion is True


def test_config_accepts_fp8_with_producer_fusion_disabled(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from myvllm.config import Config

    artifact = _minimal_fp8_artifact(tmp_path / "artifact")
    monkeypatch.setattr(
        "myvllm.config.AutoConfig.from_pretrained",
        lambda _path: SimpleNamespace(max_position_embeddings=128),
    )
    config = Config(str(artifact), w8a8_producer_fusion=False)
    assert config.quantization == "w8a8_fp8"


def test_linear_base_accepts_fp8_producer_fusion_at_construction(monkeypatch):
    """Config 之外直接摆弄模块级开关（如现有 set_quant_mode 测试的写法）时，
    LinearBase 现在应正常构造出 producer_fused=True 的 FP8 层，不再拒绝该组合
    （Commit 5：RMSNorm/SiLU 的 FP8 融合量化核已落地）。

    显式指定 ``fp8_gemm_backend="triton_epilogue"`` 而不是默认的 ``auto_probe``：
    后者需要真实 CUDA 实测吞吐才能选路，这里只验证构造期不再报错，不需要 GPU。
    """
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    from myvllm.layers.linear import (
        ColumnParallelLinear,
        set_quant_mode,
        set_w8a8_fp8_gemm_backend,
        set_w8a8_producer_fusion,
    )
    from myvllm.quant.scheme import ExecutionPlan

    set_quant_mode("w8a8_fp8")
    set_w8a8_producer_fusion(True)
    set_w8a8_fp8_gemm_backend("triton_epilogue")
    try:
        layer = ColumnParallelLinear(256, 128)
        assert layer.producer_fused is True
        assert layer.execution_plan is ExecutionPlan.W8A8_FP8
    finally:
        set_w8a8_producer_fusion(True)
        set_w8a8_fp8_gemm_backend("auto_probe")
        set_quant_mode(None)


# --- INT8 GEMM 后端解析 -------------------------------------------------------


def test_int8_plan_defaults_to_triton():
    """默认值不变：不传 int8_gemm_backend 时仍解析到 Triton 实现。"""
    from operators.gemm.triton import int8_gemm

    assert resolve_linear_backend(ExecutionPlan.W8A8_INT8) is int8_gemm


def test_int8_plan_explicit_cuda():
    from operators.gemm.cuda import int8_gemm as int8_gemm_cuda

    fn = resolve_linear_backend(ExecutionPlan.W8A8_INT8, int8_gemm_backend="cuda")
    assert fn is int8_gemm_cuda


def test_int8_plan_explicit_cutlass():
    from operators.gemm.cutlass import int8_gemm as int8_gemm_cutlass

    fn = resolve_linear_backend(ExecutionPlan.W8A8_INT8, int8_gemm_backend="cutlass")
    assert fn is int8_gemm_cutlass


def test_int8_plan_rejects_unknown_backend_name():
    """未知后端名必须显式报错，不得回落到默认 Triton。"""
    with pytest.raises(ValueError, match="w8a8_int8_gemm_backend"):
        resolve_linear_backend(ExecutionPlan.W8A8_INT8, int8_gemm_backend="cute")


def test_int8_backend_choice_does_not_leak_into_fp8_plan():
    """两条执行方案的后端字段互不影响：FP8 解析忽略 int8_gemm_backend。"""
    from operators.quant_fp8.triton import fp8_gemm_triton_epilogue

    fn = resolve_linear_backend(
        ExecutionPlan.W8A8_FP8,
        fp8_gemm_backend="triton_epilogue",
        int8_gemm_backend="cutlass",
    )
    assert fn is fp8_gemm_triton_epilogue


# --- FP8 GEMM 的 native 后端（显式选择，不参与 auto_probe） ---------------------


def test_fp8_plan_explicit_cutlass():
    from operators.quant_fp8.cutlass import fp8_gemm

    fn = resolve_linear_backend(ExecutionPlan.W8A8_FP8, fp8_gemm_backend="cutlass")
    assert fn is fp8_gemm


def test_fp8_plan_explicit_cuda():
    from operators.quant_fp8.cuda import fp8_gemm

    fn = resolve_linear_backend(ExecutionPlan.W8A8_FP8, fp8_gemm_backend="cuda")
    assert fn is fp8_gemm


def test_native_fp8_backends_need_no_shape_hints():
    """显式后端不做实测选路，因此不像 auto_probe 那样要求 n/k/output_dtype。"""
    for name in ("cutlass", "cuda"):
        assert resolve_linear_backend(ExecutionPlan.W8A8_FP8, fp8_gemm_backend=name) is not None


def test_auto_probe_candidates_exclude_native_backends():
    """cutlass/cuda 是合法配置值，但不得混进 auto_probe 的探测候选。

    探测候选一旦扩大，磁盘缓存里 decisions 的取值域随之改变，必须同步升
    FP8_AUTO_PROBE_VERSION；这条断言让"扩了候选却忘了升版本"直接失败。
    """
    import myvllm.quant.backend as backend_module

    assert backend_module._FP8_AUTO_PROBE_CANDIDATES == ("scaled_mm", "triton_epilogue")
    assert set(backend_module._FP8_AUTO_PROBE_CANDIDATES) < set(backend_module._FP8_GEMM_BACKENDS)


def test_probe_cache_rejects_decisions_naming_non_probe_backend(tmp_path, isolated_probe_cache):
    """手改或损坏的缓存把 cutlass 写进 decisions 时必须判为 miss，不能直接采信。"""
    import myvllm.quant.backend as backend_module

    path = Path(tmp_path / "fp8_gemm_auto_probe.json")
    entry = {
        "signature": backend_module._probe_signature(),
        "n": 64,
        "k": 128,
        "out_dtype": str(torch.bfloat16),
        "decisions": {str(m): "cutlass" for m in backend_module._AUTO_PROBE_M_POINTS},
    }
    path.write_text(json.dumps({"schema_version": 1, "entries": [entry]}), encoding="utf-8")
    assert backend_module._load_cached_decisions(64, 128, torch.bfloat16) is None, (
        "含非探测后端的 decisions 必须被判为 cache miss"
    )
