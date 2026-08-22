"""`serving_common.py` 基础设施的纯函数验证：不建引擎、不碰 GPU。"""

import argparse
from types import SimpleNamespace

import pytest

from tests.benchmarks.serving_common import (
    _DEFAULT_MAX_NUM_BATCHED_TOKENS,
    _DEFAULT_MAX_NUM_SEQS,
    StageSpec,
    _cell,
    _engine_kwargs_for_stage,
    _resolved_backend_fields,
    _ServingProbe,
    _utilization_fields,
    _worker_failure_status,
    capacity_consistency,
    classify_bottleneck,
    make_revisit_documents,
    make_revisit_prompt,
    parse_float_list,
    parse_int_list,
    parse_seed_list,
    parse_stage_spec,
    resolve_engine_knobs,
    resolve_workload,
)

_DEFAULTS = StageSpec(
    label="default",
    model="/ckpt/base",
    quantization="none",
    kvcache_dtype="fp16",
    attention_backend="triton",
    operator_backend="cutlass",
    kv_eviction_min_retained_tokens=None,
    kv_eviction_recent_window=32,
)


def _args(**overrides) -> argparse.Namespace:
    base = {
        "workload": None,
        "prompt_tokens": 512,
        "output_tokens": 256,
        "max_num_seqs": None,
        "max_num_batched_tokens": None,
        "max_model_len": None,
        "kvcache_block_size": 16,
    }
    base.update(overrides)
    return argparse.Namespace(**base)


def _ok(concurrency, **extra):
    return {"concurrency": concurrency, "status": "ok", **extra}


# --- 引擎旋钮与 workload 解析 -----------------------------------------------------


def test_engine_knobs_stay_fixed_regardless_of_workload_prompt_length():
    knobs = resolve_engine_knobs(_args())
    assert knobs["max_num_batched_tokens"] == _DEFAULT_MAX_NUM_BATCHED_TOKENS
    assert knobs["max_num_seqs"] == _DEFAULT_MAX_NUM_SEQS


def test_engine_knobs_track_workload_length_only_through_max_model_len():
    short = resolve_engine_knobs(_args(prompt_tokens=512, output_tokens=256))
    long = resolve_engine_knobs(_args(prompt_tokens=4096, output_tokens=256))
    assert short["max_model_len"] == 512 + 256 + 16
    assert long["max_model_len"] == 4096 + 256 + 16
    assert short["max_num_batched_tokens"] == long["max_num_batched_tokens"]


def test_engine_knobs_reject_max_model_len_that_cannot_hold_the_workload():
    with pytest.raises(SystemExit, match="装不下"):
        resolve_engine_knobs(_args(prompt_tokens=4096, output_tokens=256, max_model_len=1024))


def test_engine_knobs_refuse_unresolved_workload():
    with pytest.raises(SystemExit, match="resolve_workload"):
        resolve_engine_knobs(_args(prompt_tokens=None, output_tokens=None))


def test_workload_presets_and_custom_labels():
    assert resolve_workload(_args(prompt_tokens=None, output_tokens=None)) == ("short", 512, 256)
    assert resolve_workload(_args(workload="long", prompt_tokens=None, output_tokens=None)) == ("long", 4096, 256)
    assert resolve_workload(_args(prompt_tokens=4096, output_tokens=256)) == ("long", 4096, 256)
    assert resolve_workload(_args(prompt_tokens=1024, output_tokens=None)) == ("custom", 1024, 256)


def test_revisit_prompt_cycles_shared_prefix_and_keeps_a_unique_tail():
    docs = make_revisit_documents(7, docs=2, prefix_tokens=16)
    first = make_revisit_prompt(7, 0, documents=docs, prompt_tokens=24)
    third = make_revisit_prompt(7, 2, documents=docs, prompt_tokens=24)
    second = make_revisit_prompt(7, 1, documents=docs, prompt_tokens=24)
    assert first[:16] == third[:16] == docs[0]
    assert second[:16] == docs[1]
    assert first[16:] != third[16:]
    with pytest.raises(ValueError, match="唯一尾部"):
        make_revisit_prompt(7, 0, documents=docs, prompt_tokens=16)


def test_workload_preset_and_explicit_lengths_are_mutually_exclusive():
    with pytest.raises(SystemExit, match="互斥"):
        resolve_workload(_args(workload="long", prompt_tokens=512))


# --- 列表解析 ---------------------------------------------------------------------


def test_parse_int_list_rejects_duplicates_and_nonpositive():
    assert parse_int_list("1,4,8", name="x") == [1, 4, 8]
    with pytest.raises(argparse.ArgumentTypeError):
        parse_int_list("1,1", name="x")
    with pytest.raises(argparse.ArgumentTypeError):
        parse_int_list("0,1", name="x")


def test_parse_seed_list_accepts_zero_but_rejects_duplicates_and_negative_values():
    assert parse_seed_list("0,1,7") == [0, 1, 7]
    with pytest.raises(argparse.ArgumentTypeError):
        parse_seed_list("0,0")
    with pytest.raises(argparse.ArgumentTypeError):
        parse_seed_list("-1")


def test_parse_float_list_rejects_duplicates_and_nonpositive():
    assert parse_float_list("1,2.5,4", name="x") == [1.0, 2.5, 4.0]
    with pytest.raises(argparse.ArgumentTypeError):
        parse_float_list("1,1", name="x")
    with pytest.raises(argparse.ArgumentTypeError):
        parse_float_list("-1", name="x")


# --- stage 解析 --------------------------------------------------------------------


def test_stage_inherits_unspecified_keys():
    stage = parse_stage_spec("+W8A8:model=/ckpt/w8a8,quant=w8a8", _DEFAULTS)
    assert stage.label == "+W8A8"
    assert stage.model == "/ckpt/w8a8"
    assert stage.quantization == "w8a8"
    assert stage.kvcache_dtype == _DEFAULTS.kvcache_dtype
    assert stage.operator_backend == _DEFAULTS.operator_backend


def test_stage_engine_kwargs_always_include_requested_backends():
    assert _engine_kwargs_for_stage(_DEFAULTS) == {
        "attention_backend": "triton",
        "operator_backend": "cutlass",
        "preemption_recovery": "recompute",
        "hybrid_swap_max_checkpoints": 1,
        "hybrid_state_host_bytes": 0,
        "hybrid_state_host_staging_slots": 2,
        "hybrid_state_host_lookup": True,
        "hybrid_state_host_sync_restore": False,
        "hybrid_state_cache_slots": 8,
        "hybrid_state_cache_interval": 4096,
    }


def test_recovery_stage_carries_only_the_ablation_axis():
    """stage kwargs 只带抢占恢复轴；共享设置由顶层 CLI 合入。"""
    from dataclasses import replace

    stage = replace(_DEFAULTS, preemption_recovery="hybrid_swap", hybrid_swap_max_checkpoints=4)
    kwargs = _engine_kwargs_for_stage(stage)
    assert kwargs["preemption_recovery"] == "hybrid_swap"
    assert kwargs["hybrid_swap_max_checkpoints"] == 4
    # prefix cache 是跨级共享设置（Qwen3.5 两档都要求关闭），不能挂成某一档的副作用，
    # 否则两级相差两个变量。
    assert "enable_prefix_cache" not in kwargs
    assert "enable_prefix_cache" not in _engine_kwargs_for_stage(_DEFAULTS)


def test_stage_parses_host_prefix_controls_as_explicit_measurement_axes():
    stage = parse_stage_spec(
        "D:host_bytes=2147483648,host_staging_slots=2,host_lookup=1,host_sync_restore=0", _DEFAULTS
    )
    assert stage.hybrid_state_host_bytes == 2 * 2**30
    assert stage.hybrid_state_host_staging_slots == 2
    assert stage.hybrid_state_host_lookup is True
    assert stage.hybrid_state_host_sync_restore is False
    with pytest.raises(argparse.ArgumentTypeError, match="0 或 1"):
        parse_stage_spec("bad:host_lookup=yes", _DEFAULTS)


def test_host_budget_reaches_the_engine_only_when_set():
    """stage 不伪造预算；hybrid_swap 缺值由 Config 明确拒绝。"""
    from dataclasses import replace

    assert "hybrid_swap_host_bytes" not in _engine_kwargs_for_stage(_DEFAULTS)
    stage = replace(_DEFAULTS, preemption_recovery="hybrid_swap", hybrid_swap_host_bytes=2 * 2**30)
    assert _engine_kwargs_for_stage(stage)["hybrid_swap_host_bytes"] == 2 * 2**30


def test_recovery_axis_is_settable_per_stage_and_rejects_unknown_values():
    stage = parse_stage_spec(
        "+swap:recovery=hybrid_swap,swap_checkpoints=8,swap_host_bytes=2147483648", _DEFAULTS
    )
    assert stage.preemption_recovery == "hybrid_swap"
    assert stage.hybrid_swap_max_checkpoints == 8
    assert stage.hybrid_swap_host_bytes == 2147483648
    with pytest.raises(argparse.ArgumentTypeError, match="recovery"):
        parse_stage_spec("+bad:recovery=swap", _DEFAULTS)


def test_resolved_backend_fields_come_from_actual_config():
    config = SimpleNamespace(
        attention_backend="triton",
        operator_backend="cutlass",
        w8a8_int8_gemm_backend="cutlass",
        w8a8_int8_producer_backend="cuda",
        w8a8_fp8_gemm_backend="triton",
        w8a8_fp8_producer_backend="triton",
        decode_qkv_preprocess_backend="cuda",
        quantization="w8a8_int8",
    )
    fields = _resolved_backend_fields(config, requested_attention_backend="triton", requested_operator_backend="cutlass")
    assert fields["attention_backend"] == "triton"
    assert fields["w8a8_int8_gemm_backend"] == "cutlass"
    assert fields["resolved_quantization"] == "w8a8_int8"
    assert "w8a8_fp8_gemm_backend" not in fields

    assert (
        _resolved_backend_fields(config, requested_attention_backend="triton", requested_operator_backend="cuda")[
            "operator_backend"
        ]
        == "cutlass"
    )

    config.attention_backend = "cuda"
    with pytest.raises(RuntimeError, match="请求与实际 Config 后端不一致"):
        _resolved_backend_fields(config, requested_attention_backend="triton", requested_operator_backend="cutlass")


def test_stage_parses_eviction_ints_and_explicit_none():
    stage = parse_stage_spec("+驱逐:evict=4096,evict_window=64", _DEFAULTS)
    assert stage.kv_eviction_min_retained_tokens == 4096
    assert stage.kv_eviction_recent_window == 64
    assert parse_stage_spec("关驱逐:evict=none", stage).kv_eviction_min_retained_tokens is None


@pytest.mark.parametrize(
    "text",
    [
        "缺冒号 quant=w8a8",
        ":quant=w8a8",
        "级:kvcache=int8",
        "级:quant=w9a9",
        "级:evict=abc",
    ],
)
def test_stage_rejects_malformed_spec(text):
    with pytest.raises(argparse.ArgumentTypeError):
        parse_stage_spec(text, _DEFAULTS)


# --- 瓶颈判定与利用率 --------------------------------------------------------------


def test_utilization_fields_use_the_real_pool_and_budget_as_denominator():
    row = {"max_used_blocks": 450, "max_total_scheduled_tokens": 8192}
    fields = _utilization_fields(row, kv_blocks=600, max_num_batched_tokens=8192)
    assert fields["kv_utilization_peak"] == pytest.approx(0.75)
    assert fields["token_budget_utilization_peak"] == pytest.approx(1.0)


def test_utilization_fields_stay_missing_without_telemetry():
    assert _utilization_fields({}, kv_blocks=600, max_num_batched_tokens=8192) == {
        "kv_utilization_peak": None,
        "token_budget_utilization_peak": None,
    }


@pytest.mark.parametrize(
    "row, expected",
    [
        ({"kv_utilization_peak": 0.35, "token_budget_utilization_peak": 1.0, "preemptions": 0}, "token_budget_bound"),
        ({"kv_utilization_peak": 0.99, "token_budget_utilization_peak": 0.2, "preemptions": 0}, "kv_bound"),
        ({"kv_utilization_peak": 0.4, "token_budget_utilization_peak": 0.2, "preemptions": 7}, "kv_bound"),
        (
            {"kv_utilization_peak": 0.95, "token_budget_utilization_peak": 0.98, "preemptions": 0},
            "kv_and_token_budget_bound",
        ),
        ({"kv_utilization_peak": 0.3, "token_budget_utilization_peak": 0.2, "preemptions": 0}, "unsaturated"),
        ({"kv_utilization_peak": 0.3}, "unknown"),
        ({}, "unknown"),
    ],
)
def test_classify_bottleneck_is_mechanical(row, expected):
    assert classify_bottleneck(row) == expected


# --- 跨格 KV 池一致性 ---------------------------------------------------------------


def test_capacity_consistency_tolerates_measurement_noise():
    noisy = [_ok(1, kv_tokens_capacity=77536), _ok(2, kv_tokens_capacity=77744)]
    result = capacity_consistency(noisy)
    assert result["consistent"] is True
    assert result["relative_spread"] == pytest.approx(208 / 77744)


def test_capacity_consistency_flags_drifting_kv_pools():
    drifted = [
        _ok(1, kv_tokens_capacity=34832, env_occupied_bytes=1_000_000_000),
        _ok(8, kv_tokens_capacity=33000, env_occupied_bytes=2_800_000_000),
    ]
    result = capacity_consistency(drifted)
    assert result["consistent"] is False
    assert result["env_occupied_spread_bytes"] == 1_800_000_000
    assert capacity_consistency([{"concurrency": 1, "status": "engine_failed:x"}])["consistent"] is True


# --- worker 失败诊断 ----------------------------------------------------------------


def test_worker_failure_status_keeps_the_tail_where_the_exception_is():
    error = RuntimeError(
        "worker 失败 rc=1\n--- STDOUT ---\n" + "启动噪声 " * 200 + "\n--- STDERR ---\nValueError: 真正的原因"
    )
    status = _worker_failure_status(error)
    assert status.startswith("worker_failed:...")
    assert status.endswith("ValueError: 真正的原因")
    assert len(status) <= len("worker_failed:...") + 300


def test_worker_failure_status_keeps_short_messages_whole():
    assert _worker_failure_status(RuntimeError("worker 失败 rc=1")) == "worker_failed:worker 失败 rc=1"


def test_cell_formats_missing_as_em_dash():
    assert _cell(None, "{:.1f}") == "—"
    assert _cell(1.5, "{:.1f}") == "1.5"
    assert _cell(2.0, "{:.0f}", 1000) == "2000"


# --- 调度压力探针 -------------------------------------------------------------------


def test_serving_probe_records_mixed_shape_and_eviction_deltas():
    class Scheduler:
        def __init__(self):
            self.waiting = [1, 2]
            self.running = [1]
            self.block_manager = SimpleNamespace(
                used_block_ids={3, 4},
                stats=SimpleNamespace(
                    prefix_cached_blocks_reused=2,
                    prefix_cached_blocks_overwritten=3,
                    pure_free_blocks_allocated=4,
                ),
            )
            self.stats = SimpleNamespace(
                evicted_blocks=3,
                freed_blocks=2,
                critical_entries=1,
                critical_steps=2,
                lossy_reclaim_attempts=2,
                lossy_reclaim_successes=1,
                preemptions=4,
                recomputed_prefill_tokens=768,
                preemptions_avoided=1,
                max_kv_utilization=0.97,
                swap_preemptions=2,
                swap_out_bytes=1024,
                swap_in_bytes=1024,
                swap_overflow_recompute=1,
                swap_failures=0,
            )
            self.calls = 0

        def schedule(self):
            self.calls += 1
            if self.calls == 1:
                return [SimpleNamespace(is_prefill=True, num_scheduled_tokens=512) for _ in range(8)], True
            return [
                SimpleNamespace(is_prefill=False, num_scheduled_tokens=1, num_cached_tokens=768),
                SimpleNamespace(is_prefill=True, num_scheduled_tokens=7),
            ], True

    scheduler = Scheduler()
    stats = scheduler.stats
    engine = SimpleNamespace(scheduler=scheduler, eviction=SimpleNamespace(stats=stats))
    with _ServingProbe(engine) as probe:
        engine.scheduler.schedule()
        engine.scheduler.schedule()
        stats.evicted_blocks += 2
        stats.preemptions += 1
        stats.recomputed_prefill_tokens += 768

    result = probe.to_json()
    assert result["mixed_prefill_steps"] == 1
    assert result["max_mixed_prefill_seqs"] == 1
    assert result["max_mixed_decode_seqs"] == 1
    assert result["max_mixed_total_query_tokens"] == 8
    assert result["max_mixed_query_lengths"] == [1, 7]
    assert result["preemptions"] == 1
    assert result["max_total_scheduled_tokens"] == 4096  # 纯 prefill 步（8×512）必须计入峰值
    assert result["recomputed_prefill_tokens"] == 768
    assert result["evicted_blocks"] == 2
