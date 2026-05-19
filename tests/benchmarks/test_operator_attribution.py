import json
import subprocess
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

import benchmarks.operator_replay as replay_module
import benchmarks.operator_attribution as attribution_module
from benchmarks.operator_attribution import (
    OPERATOR_RESULT_PREFIX,
    ChildProtocolError,
    ChildRunResult,
    build_replay_cases,
    filter_replay_cases,
    parse_child_process,
    run_child_command,
    select_labels,
)
from benchmarks.operator_replay import (
    FAMILY_ORDER,
    OperatorInvocation,
    Qwen3ReplayAdapter,
    ReplayCase,
    run_dependency_replay,
)
from benchmarks.timing import AttributionRow
from benchmarks.timing import TimingStats
from benchmarks.protocol import load_operator_attribution_config


def _ok_row() -> AttributionRow:
    return AttributionRow(
        schema_version=1,
        case_id="prefill-m32",
        phase="prefill",
        workload_path="fresh_prefill",
        execution_mode="eager",
        baseline_label="w8a8_fp16kv",
        family="projection",
        subfamily="qkv",
        layer_count=36,
        dispatch_count=36,
        shape_signature={"m": 32, "k": 2560, "n": 2560, "layout": "packed_qkv"},
        input_dtype="float16",
        weight_dtype="int8",
        kv_dtype="float16",
        backend="compressed-tensors",
        warmup=5,
        repeats=3,
        samples_us=(1.0, 2.0, 3.0),
        median_us=2.0,
        p90_us=3.0,
        share=0.5,
        attributed_total_us=4.0,
        status="ok",
        error=None,
    )


def test_ok_row_requires_real_finite_timing_and_no_error() -> None:
    row = _ok_row()

    assert row.samples_us == (1.0, 2.0, 3.0)

    with pytest.raises(ValueError, match="samples_us"):
        replace(row, samples_us=())
    with pytest.raises(ValueError, match="median_us"):
        replace(row, median_us=float("nan"))
    with pytest.raises(ValueError, match="p90_us"):
        replace(row, p90_us=float("inf"))
    with pytest.raises(ValueError, match="error"):
        replace(row, error="unexpected")


def test_failed_row_preserves_error_without_fabricating_timing() -> None:
    row = replace(
        _ok_row(),
        samples_us=(),
        median_us=None,
        p90_us=None,
        share=None,
        attributed_total_us=None,
        status="failed",
        error="CUDA out of memory",
    )

    assert row.error == "CUDA out of memory"
    assert row.samples_us == ()


def test_not_covered_row_rejects_timing_samples() -> None:
    with pytest.raises(ValueError, match="samples_us"):
        replace(
            _ok_row(),
            median_us=None,
            p90_us=None,
            share=None,
            attributed_total_us=None,
            status="not_covered",
            error="CUDA graph has no family timing",
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("case_id", ""),
        ("family", "unknown"),
        ("dispatch_count", -1),
        ("shape_signature", "m=32"),
    ],
)
def test_row_rejects_invalid_identity_fields(field: str, value: object) -> None:
    with pytest.raises(ValueError, match=field):
        replace(_ok_row(), **{field: value})


class _FakeAdapter:
    def __init__(
        self,
        *,
        fail_family: str | None = None,
        projection_order: tuple[str, ...] = ("qkv", "o", "gate_up", "down"),
    ) -> None:
        self.fail_family = fail_family
        self.calls: list[str] = []
        self.invocations = [
            OperatorInvocation(
                family=family,
                subfamily=None,
                layer_index=None,
                shape_signature={"rows": 1},
                input_dtype="float16",
                weight_dtype="int8",
                kv_dtype="float16",
                backend="fake",
            )
            for family in FAMILY_ORDER
            if family != "projection"
        ]
        projection_index = FAMILY_ORDER.index("projection")
        self.invocations[projection_index:projection_index] = [
            OperatorInvocation(
                family="projection",
                subfamily=subfamily,
                layer_index=0,
                shape_signature={"rows": 1, "projection": subfamily},
                input_dtype="float16",
                weight_dtype="int8",
                kv_dtype="float16",
                backend="fake",
            )
            for subfamily in projection_order
        ]

    def describe(self, case: ReplayCase) -> list[OperatorInvocation]:
        return list(self.invocations)

    def run_family(self, family: str, case: ReplayCase) -> None:
        self.calls.append(family)
        if family == self.fail_family:
            raise RuntimeError(f"{family} failed")


def _case(*, execution_mode: str = "eager") -> ReplayCase:
    return ReplayCase(
        case_id="decode-b1-c2048",
        phase="decode",
        batch_size=1,
        query_tokens=1,
        context_tokens=2048,
        baseline_label="w8a8_fp16kv",
        execution_mode=execution_mode,
    )


def _install_cpu_timer(monkeypatch) -> None:
    def measure(operation, *, warmup: int, repeats: int) -> TimingStats:
        operation()
        samples = tuple(float(index + 1) for index in range(repeats))
        return TimingStats(samples_us=samples, median_us=1.5, p90_us=float(repeats))

    monkeypatch.setattr(replay_module, "measure_cuda_us", measure)


def test_dependency_replay_preserves_family_and_projection_order(monkeypatch) -> None:
    _install_cpu_timer(monkeypatch)
    adapter = _FakeAdapter()

    rows = run_dependency_replay(adapter, _case(), warmup=2, repeats=2)

    assert [row.family for row in rows] == list(FAMILY_ORDER)
    assert adapter.calls == list(FAMILY_ORDER)


def test_dependency_replay_rejects_projection_subtype_reordering(monkeypatch) -> None:
    _install_cpu_timer(monkeypatch)
    adapter = _FakeAdapter(projection_order=("qkv", "gate_up", "o", "down"))

    with pytest.raises(ValueError, match="projection"):
        run_dependency_replay(adapter, _case(), warmup=2, repeats=2)


def test_dispatch_count_comes_from_described_invocations(monkeypatch) -> None:
    _install_cpu_timer(monkeypatch)

    rows = run_dependency_replay(_FakeAdapter(), _case(), warmup=2, repeats=2)

    projection = next(row for row in rows if row.family == "projection")
    assert projection.dispatch_count == 4
    assert projection.layer_count == 1


def test_failed_family_keeps_failure_row_and_later_families(monkeypatch) -> None:
    _install_cpu_timer(monkeypatch)

    rows = run_dependency_replay(
        _FakeAdapter(fail_family="attention"),
        _case(),
        warmup=2,
        repeats=2,
    )

    attention = next(row for row in rows if row.family == "attention")
    sampling = next(row for row in rows if row.family == "sampling")
    assert attention.status == "failed"
    assert attention.error == "attention failed"
    assert sampling.status == "ok"
    assert sum(row.share or 0.0 for row in rows) == pytest.approx(1.0)


def test_cuda_graph_does_not_emit_family_timing_or_share(monkeypatch) -> None:
    def fail_if_called(*args, **kwargs):
        raise AssertionError("CUDA graph family timing must not run")

    monkeypatch.setattr(replay_module, "measure_cuda_us", fail_if_called)

    rows = run_dependency_replay(
        _FakeAdapter(),
        _case(execution_mode="cuda_graph"),
        warmup=2,
        repeats=2,
    )

    assert [row.family for row in rows] == list(FAMILY_ORDER)
    assert all(row.status == "not_covered" for row in rows)
    assert all(row.samples_us == () and row.share is None for row in rows)


def _fake_linear(k: int, n: int, *, fused: bool) -> SimpleNamespace:
    return SimpleNamespace(
        weight=torch.empty(n, k, dtype=torch.int8),
        offline_w8a8=True,
        producer_fused=fused,
    )


def _fake_qwen3_engine(kv_dtype: str = "int8") -> SimpleNamespace:
    attention = SimpleNamespace(
        qkv_proj=_fake_linear(8, 16, fused=True),
        o_proj=_fake_linear(12, 8, fused=False),
        q_norm=SimpleNamespace(),
        k_norm=SimpleNamespace(),
        rotary_emb=SimpleNamespace(),
        num_heads=3,
        num_kv_heads=1,
        head_dim=4,
        q_size=12,
        kv_size=4,
    )
    mlp = SimpleNamespace(
        gate_up_proj=_fake_linear(8, 24, fused=True),
        down_proj=_fake_linear(12, 8, fused=True),
        act_fn=SimpleNamespace(),
    )
    layer = SimpleNamespace(
        self_attn=attention,
        mlp=mlp,
        input_layernorm=SimpleNamespace(),
        post_attention_layernorm=SimpleNamespace(),
        w8a8=True,
    )
    model = SimpleNamespace(
        model=SimpleNamespace(
            embed_tokens=SimpleNamespace(
                weight=torch.empty(32, 8, dtype=torch.float16)
            ),
            layers=[layer],
        ),
        lm_head=SimpleNamespace(weight=torch.empty(32, 8, dtype=torch.float16)),
    )
    runner = SimpleNamespace(
        model=model,
        sampler=SimpleNamespace(),
        config=SimpleNamespace(
            quantization="w8a8_int8",
            kvcache_dtype=kv_dtype,
            attention_backend="triton",
        ),
        w8a8_producer_fusion=True,
        get_w8a8_path_metrics=lambda: {
            "unfused": {"calls": 0, "token_rows": 0},
            "fused": {"calls": 0, "token_rows": 0},
        },
    )
    return SimpleNamespace(model_runner=runner)


def test_qwen3_adapter_describes_packed_dispatches_and_serving_logits_rows() -> None:
    adapter = Qwen3ReplayAdapter.from_engine(_fake_qwen3_engine(), seed=0)
    case = ReplayCase(
        case_id="prefill-m32",
        phase="prefill",
        batch_size=1,
        query_tokens=32,
        context_tokens=0,
        baseline_label="w8a8_int8kv",
        execution_mode="eager",
    )

    invocations = adapter.describe(case)

    projections = [item for item in invocations if item.family == "projection"]
    assert [item.subfamily for item in projections] == ["qkv", "o", "gate_up", "down"]
    assert [item.shape_signature["n"] for item in projections] == [16, 8, 24, 8]
    assert all(item.weight_dtype == "int8" for item in projections)
    assert projections[0].backend == "compressed-tensors"
    attention = next(item for item in invocations if item.family == "attention")
    kv_store = next(item for item in invocations if item.family == "kv_store")
    lm_head = next(item for item in invocations if item.family == "lm_head")
    assert attention.kv_dtype == "float16"
    assert kv_store.kv_dtype == "int8"   # scale-only 对称契约的 payload dtype
    assert lm_head.shape_signature["rows"] == 1
    assert adapter.path_identity()["producer_fusion"] == 1


@pytest.mark.parametrize(
    ("kv_dtype", "baseline_label", "expected_consumer"),
    [
        ("fp16", "w8a8_fp16kv", "float16"),
        ("int8", "w8a8_int8kv", "int8"),
        ("int8_per_token_head", "w8a8_int8kv", "int8"),
    ],
)
def test_qwen3_adapter_decode_identity_matches_configured_kv_path(
    kv_dtype: str,
    baseline_label: str,
    expected_consumer: str,
) -> None:
    adapter = Qwen3ReplayAdapter.from_engine(
        _fake_qwen3_engine(kv_dtype),
        seed=0,
    )
    case = ReplayCase(
        case_id="decode-b1-c2048",
        phase="decode",
        batch_size=1,
        query_tokens=1,
        context_tokens=2048,
        baseline_label=baseline_label,
        execution_mode="eager",
    )

    attention = next(
        item for item in adapter.describe(case) if item.family == "attention"
    )

    assert attention.kv_dtype == expected_consumer


def test_qwen3_adapter_refuses_fp8_replay_instead_of_decoding_as_fp16() -> None:
    adapter = Qwen3ReplayAdapter.from_engine(
        _fake_qwen3_engine("fp8_per_token_head"),
        seed=0,
    )
    case = ReplayCase(
        case_id="decode-b1-c2048",
        phase="decode",
        batch_size=1,
        query_tokens=1,
        context_tokens=2048,
        baseline_label="w8a8_fp8kv",
        execution_mode="eager",
    )

    with pytest.raises(ValueError, match="does not support FP8 KV"):
        adapter.describe(case)


def _child_result(row: AttributionRow | None = None) -> ChildRunResult:
    return ChildRunResult(
        schema_version=1,
        baseline_label="w8a8_fp16kv",
        rows=(row or _ok_row(),),
        path_identity={
            "quantization": "w8a8",
            "kv_dtype": "fp16",
            "producer_fusion": 1,
        },
    )


def _completed(
    *,
    stdout: str,
    stderr: str = "",
    returncode: int = 0,
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(
        args=["python", "-m", "benchmarks.operator_attribution"],
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
    )


def test_child_parser_accepts_exactly_one_prefixed_result() -> None:
    expected = _child_result()
    proc = _completed(
        stdout=OPERATOR_RESULT_PREFIX + json.dumps(expected.to_json()) + "\n"
    )

    assert parse_child_process(proc, label="w8a8_fp16kv") == expected


@pytest.mark.parametrize(
    ("proc", "needle"),
    [
        (_completed(stdout="", stderr="boom", returncode=2), "退出码 2"),
        (_completed(stdout="ordinary log\n"), "未产出"),
        (
            _completed(
                stdout=(
                    OPERATOR_RESULT_PREFIX
                    + "{}\n"
                    + OPERATOR_RESULT_PREFIX
                    + "{}\n"
                )
            ),
            "多行",
        ),
        (_completed(stdout=OPERATOR_RESULT_PREFIX + "{bad json}\n"), "JSON"),
    ],
)
def test_child_parser_rejects_broken_process_protocol(
    proc: subprocess.CompletedProcess[str],
    needle: str,
) -> None:
    with pytest.raises(ChildProtocolError, match=needle):
        parse_child_process(proc, label="w8a8_fp16kv")


def test_child_command_reports_timeout_with_diagnostics(monkeypatch) -> None:
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd=["python"], timeout=3, stderr="stuck")

    monkeypatch.setattr(attribution_module.subprocess, "run", timeout)

    with pytest.raises(ChildProtocolError, match="超时"):
        run_child_command(
            ["python", "-m", "benchmarks.operator_attribution"],
            env={},
            timeout_s=3,
            label="w8a8_fp16kv",
        )


def test_child_result_roundtrips_structured_failure_row() -> None:
    failed = replace(
        _ok_row(),
        samples_us=(),
        median_us=None,
        p90_us=None,
        share=None,
        attributed_total_us=None,
        status="failed",
        error="CUDA out of memory",
    )

    parsed = ChildRunResult.from_json(_child_result(failed).to_json())

    assert parsed.rows[0].status == "failed"
    assert parsed.rows[0].error == "CUDA out of memory"


def test_matrix_filters_only_shrink_configured_cases_and_labels() -> None:
    # 只关心矩阵展开与筛选，不需要本机存在 checkpoint（CPU-only CI 上没有）。
    config = load_operator_attribution_config(require_model=False)
    cases = build_replay_cases(config, "w8a8_fp16kv")

    selected = filter_replay_cases(cases, "decode-b1-c2048")

    assert {case.execution_mode for case in selected} == {"eager", "cuda_graph"}
    assert select_labels(config, "w8a8_int8kv") == ("w8a8_int8kv",)
    with pytest.raises(ValueError, match="case"):
        filter_replay_cases(cases, "decode-b3-c2048")
    with pytest.raises(ValueError, match="label"):
        select_labels(config, "w8a8_fp8kv")
