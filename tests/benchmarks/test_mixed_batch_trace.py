"""mixed_batch_trace 的工作负载构造、step 探针与汇总口径（纯 CPU，假引擎桩）。

假引擎实现了一个最小但语义等价的调度器：decode 优先、剩余 budget 做 chunked
prefill、只允许本步首个 prefill 序列分块。探针和 trace 循环的正确性依赖这些语义，
用固定脚本回放测不出来。
"""

import json
from collections import deque
from dataclasses import replace

import pytest

from benchmarks.mixed_batch_trace import (
    KV_VARIANTS,
    _is_transient_bind_failure,
    assert_port_free,
    RequestRecord,
    RequestSpec,
    StepRecord,
    TraceRun,
    build_workload,
    format_report,
    _gross_us_per_prefill_token,
    _marginal_us_per_prefill_token,
    max_decode_gap,
    prefill_cost_profile,
    median_over_repeats,
    pareto_front,
    run_trace,
    summarize_trace,
)
from benchmarks.protocol import (
    MIXED_BATCH_TRACE_CONFIG_PATH,
    load_mixed_batch_trace_config,
)
from myvllm.quant.artifact import QuantConfigError


# --- 假引擎 -------------------------------------------------------------------


class FakeSeq:
    def __init__(self, seq_id: int, prompt_tokens: int, output_tokens: int):
        self.seq_id = seq_id
        self.prompt_tokens = prompt_tokens
        self.output_tokens = output_tokens
        self.num_cached_tokens = 0
        self.num_scheduled_tokens = 0
        self.is_prefill = True
        self.draft_tokens: list[int] = []
        self.num_emitted = 0


class FakeScheduler:
    """decode 优先 + 单序列分块 prefill，与真实 Scheduler 的预算语义一致。"""

    def __init__(self, budget: int, max_num_seqs: int = 32):
        self.waiting: deque[FakeSeq] = deque()
        self.running: deque[FakeSeq] = deque()
        self.budget = budget
        self.max_num_seqs = max_num_seqs

    def schedule(self):
        scheduled: list[FakeSeq] = []
        used = 0
        for seq in list(self.running):
            if used >= self.budget or len(scheduled) >= self.max_num_seqs:
                break
            seq.is_prefill = False
            seq.num_scheduled_tokens = 1
            used += 1
            scheduled.append(seq)
        num_prefill = 0
        while self.waiting and len(scheduled) < self.max_num_seqs:
            remaining = self.budget - used
            if remaining == 0:
                break
            seq = self.waiting[0]
            need = seq.prompt_tokens - seq.num_cached_tokens
            if remaining < need and num_prefill > 0:
                break
            seq.is_prefill = True
            seq.num_scheduled_tokens = min(need, remaining)
            used += seq.num_scheduled_tokens
            scheduled.append(seq)
            num_prefill += 1
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.prompt_tokens:
                self.waiting.popleft()
                self.running.append(seq)
        assert scheduled
        return scheduled, num_prefill > 0


class FakeEngine:
    def __init__(self, budget: int, max_num_seqs: int = 32):
        self.scheduler = FakeScheduler(budget, max_num_seqs)
        self._next_id = 0

    def add_request(self, prompt, sampling_params):
        seq = FakeSeq(self._next_id, len(prompt), sampling_params)
        self._next_id += 1
        self.scheduler.waiting.append(seq)

    def is_finished(self) -> bool:
        return not self.scheduler.waiting and not self.scheduler.running

    def step(self):
        seqs, _ = self.scheduler.schedule()
        outputs = []
        prefill_tokens = decode_tokens = 0
        for seq in seqs:
            if seq.is_prefill:
                prefill_tokens += seq.num_scheduled_tokens
                seq.num_cached_tokens += seq.num_scheduled_tokens
                seq.num_scheduled_tokens = 0
                if seq.num_cached_tokens < seq.prompt_tokens:
                    continue  # 分块未收口，本步不出 token
            else:
                decode_tokens += 1
                seq.num_scheduled_tokens = 0
            seq.num_emitted += 1
            done = seq.num_emitted >= seq.output_tokens
            outputs.append((seq.seq_id, [0], "length" if done else None))
            if done:
                self.scheduler.running.remove(seq)
        return outputs, prefill_tokens, decode_tokens


class AutoClock:
    """每次调用推进固定步长的假时钟。"""

    def __init__(self, dt: float = 1.0):
        self.dt = dt
        self.now = 0.0

    def __call__(self) -> float:
        value = self.now
        self.now += self.dt
        return value


def _prompt(spec, index):
    # 每条请求独立 token；本桩只关心长度，用 index 做区分标记。
    return [index] * spec.prompt_tokens


def _params(spec):
    return spec.output_tokens


# --- 工作负载 -----------------------------------------------------------------


def test_build_workload_places_initial_concurrency_then_periodic_refills():
    specs = build_workload(
        {
            "concurrency": 2,
            "prompt_tokens": 8,
            "output_tokens": 4,
            "total_requests": 4,
            "arrival_period_steps": 10,
        },
        [{"at_step": 5, "prompt_tokens": 64, "output_tokens": 3}],
    )
    assert [s.at_step for s in specs] == [0, 0, 5, 10, 20]
    assert [s.label for s in specs] == [
        "stream", "stream", "inject-64", "stream", "stream",
    ]
    assert specs[2].prompt_tokens == 64 and specs[2].output_tokens == 3


def test_build_workload_is_sorted_stably_so_stream_precedes_same_step_injection():
    specs = build_workload(
        {
            "concurrency": 1,
            "prompt_tokens": 8,
            "output_tokens": 4,
            "total_requests": 1,
            "arrival_period_steps": 10,
        },
        [
            {"at_step": 0, "prompt_tokens": 64, "output_tokens": 3},
            {"at_step": 0, "prompt_tokens": 32, "output_tokens": 3},
        ],
    )
    # 同步注入按配置书写顺序落地；背景流（at_step=0，先构造）排在最前。
    assert [s.label for s in specs] == ["stream", "inject-64", "inject-32"]


# --- trace 循环 ---------------------------------------------------------------


def test_injection_is_anchored_to_executed_step_index():
    specs = (
        RequestSpec("stream", 0, 2, 6),
        RequestSpec("inject-8", 3, 8, 1),
    )
    run = run_trace(FakeEngine(budget=64), specs, _prompt, _params, clock=AutoClock())
    submits = {r.label: r.submit_step for r in run.requests}
    assert submits["stream"] == 0
    assert submits["inject-8"] == 3
    # 注入在第 3 步之前提交，故第 3 步的批次里必然出现 prefill 序列。
    assert run.steps[3].num_prefill_seqs == 1


def test_idle_engine_skips_to_next_arrival_without_fabricating_steps():
    specs = (
        RequestSpec("stream", 0, 2, 1),
        RequestSpec("stream", 50, 2, 1),
    )
    run = run_trace(FakeEngine(budget=64), specs, _prompt, _params, clock=AutoClock())
    # 两条请求各一步就跑完；中间 48 步空档不得凭空造出 step 记录。
    assert len(run.steps) == 2
    assert [s.step_index for s in run.steps] == [0, 50]
    assert run.requests[1].submit_step == 50


def test_prefill_chunk_count_follows_actual_scheduler_splits():
    specs = (RequestSpec("inject-16", 0, 16, 1),)
    run = run_trace(FakeEngine(budget=4), specs, _prompt, _params, clock=AutoClock())
    record = run.requests[0]
    assert record.num_prefill_chunks == 4          # 16 / 4
    assert len(run.steps) == 4
    assert [s.batched_tokens for s in run.steps] == [4, 4, 4, 4]
    assert all(s.decode_tokens == 0 for s in run.steps)


def test_decode_priority_shows_up_as_decode_tokens_before_prefill_tokens():
    # 背景流先起，长 prompt 在第 2 步插队：该步既有 decode 又有分块 prefill。
    specs = (
        RequestSpec("stream", 0, 1, 8),
        RequestSpec("stream", 0, 1, 8),
        RequestSpec("inject-32", 2, 32, 1),
    )
    run = run_trace(FakeEngine(budget=8), specs, _prompt, _params, clock=AutoClock())
    mixed = [s for s in run.steps if s.num_prefill_seqs and s.num_decode_seqs]
    assert mixed, "应当出现 decode 与 prefill 同批的步"
    step = mixed[0]
    assert step.decode_tokens == 2
    assert step.prefill_tokens == 6                # budget 8 扣掉两条 decode
    assert step.batched_tokens == 8


def test_queue_lengths_are_sampled_before_schedule():
    specs = (
        RequestSpec("stream", 0, 1, 2),
        RequestSpec("stream", 0, 1, 2),
        RequestSpec("stream", 0, 1, 2),
    )
    run = run_trace(FakeEngine(budget=64), specs, _prompt, _params, clock=AutoClock())
    # 第一步 schedule 之前三条全在 waiting；schedule 后才搬进 running。
    assert run.steps[0].waiting_before == 3
    assert run.steps[0].running_before == 0
    assert run.steps[1].running_before == 3


def test_probe_restores_original_schedule_after_run():
    engine = FakeEngine(budget=64)
    original = engine.scheduler.schedule
    run_trace(
        engine, (RequestSpec("stream", 0, 2, 1),), _prompt, _params, clock=AutoClock()
    )
    assert engine.scheduler.schedule == original


# --- 汇总 ---------------------------------------------------------------------


def _record(label: str, intervals: list[float], **kwargs) -> RequestRecord:
    defaults = dict(
        seq_id=0,
        label=label,
        prompt_tokens=8,
        submit_step=0,
        ttft_s=0.1,
        intervals_s=tuple(intervals),
        num_output_tokens=len(intervals) + 1,
        num_prefill_chunks=1,
        finish_reason="length",
    )
    defaults.update(kwargs)
    return RequestRecord(**defaults)


def _step(index: int, decode_tokens: int, duration_s: float = 0.01) -> StepRecord:
    return StepRecord(
        step_index=index,
        end_t=float(index),
        duration_s=duration_s,
        waiting_before=0,
        running_before=1,
        num_seqs=1,
        num_decode_seqs=1 if decode_tokens else 0,
        num_prefill_seqs=0 if decode_tokens else 1,
        decode_tokens=decode_tokens,
        prefill_tokens=0 if decode_tokens else 16,
        batched_tokens=decode_tokens or 16,
    )


def test_prefill_cost_profile_splits_gross_and_marginal():
    """毛成本不做扣减，边际成本扣掉纯 decode 基线。"""
    steps = [_step(i, 1, 0.020) for i in range(10)]          # 纯 decode 20ms
    steps += [_step(10, 0, 0.045), _step(11, 0, 0.045)]      # 含 prefill，每步 16 token
    profile = prefill_cost_profile(steps)
    assert profile["prefill_chunk_tokens_mean"] == pytest.approx(16.0)
    # 毛：45ms / 16 token
    assert profile["gross_us_per_prefill_token"] == pytest.approx(45_000 / 16)
    # 边际：(45-20)ms / 16 token
    assert profile["marginal_us_per_prefill_token"] == pytest.approx(25_000 / 16)


def test_prefill_cost_profile_refuses_negative_marginal_cost():
    """并发起伏时 decode 基线会超过 prefill 步均值；负成本是假设失效，不是免费。"""
    steps = [_step(i, 1, 0.200) for i in range(10)]          # 纯 decode 步反而更贵
    steps += [_step(10, 0, 0.050)]
    profile = prefill_cost_profile(steps)
    assert profile["marginal_us_per_prefill_token"] is None
    # 毛成本不依赖基线假设，仍然可用。
    assert profile["gross_us_per_prefill_token"] == pytest.approx(50_000 / 16)


def test_prefill_cost_profile_without_decode_only_steps_reports_no_baseline():
    profile = prefill_cost_profile([_step(0, 0, 0.05)])
    assert profile["decode_only_step_ms_mean"] is None
    assert profile["marginal_us_per_prefill_token"] is None
    assert profile["gross_us_per_prefill_token"] is not None


def test_legacy_negative_marginal_is_suppressed_when_rendering():
    """引入判定前的结果文件里存着负值，渲染必须挡掉而不是显示负成本。"""
    assert _marginal_us_per_prefill_token({"marginal_us_per_prefill_token": -2.3}) is None
    assert _marginal_us_per_prefill_token({"marginal_us_per_prefill_token": 0.0}) is None
    assert _marginal_us_per_prefill_token({"marginal_us_per_prefill_token": 84.0}) == 84.0
    assert _marginal_us_per_prefill_token({}) is None


def test_gross_cost_is_recovered_from_legacy_rows_without_the_field():
    """老结果文件没有 gross 字段时由步时长与块大小反推，不必重跑 GPU。"""
    legacy = {"prefill_step_ms_mean": 45.0, "prefill_chunk_tokens_mean": 16.0}
    assert _gross_us_per_prefill_token(legacy) == pytest.approx(45_000 / 16)
    fresh = {"gross_us_per_prefill_token": 7.0, "prefill_step_ms_mean": 45.0,
             "prefill_chunk_tokens_mean": 16.0}
    assert _gross_us_per_prefill_token(fresh) == 7.0
    assert _gross_us_per_prefill_token({"prefill_step_ms_mean": None}) is None


def test_max_decode_gap_returns_longest_run_of_zero_decode_steps():
    steps = [
        _step(0, 1), _step(1, 0, 0.5), _step(2, 0, 0.5),
        _step(3, 2), _step(4, 0, 0.2), _step(5, 1),
    ]
    assert max_decode_gap(steps) == (2, pytest.approx(1.0))


def test_max_decode_gap_is_zero_when_every_step_decodes():
    assert max_decode_gap([_step(0, 1), _step(1, 3)]) == (0, 0.0)


def test_itl_percentiles_use_raw_intervals_not_per_request_means():
    """跨请求分位数在全体间隔上求：先按请求求均值会把尾部抹平。"""
    fast = _record("stream", [0.01] * 98)
    slow = _record("stream", [1.0, 1.0])
    run = TraceRun(requests=[fast, slow], steps=[_step(0, 1)], wall_s=10.0)

    cell = summarize_trace(run, budget=64)

    assert cell["itl_samples"] == 100
    assert cell["itl_max_s"] == pytest.approx(1.0)
    assert cell["itl_p99_s"] == pytest.approx(1.0)   # 最近秩：第 99 个样本
    # 若按「每条请求先取均值」再求分位，p99 会塌到 1.0 与 0.01 的量级之间，
    # 而不是真实存在过的 1.0；这里顺带钉住两者不相等。
    assert cell["itl_mean_s"] != pytest.approx((0.01 + 1.0) / 2)


def test_summary_splits_metrics_by_label():
    run = TraceRun(
        requests=[
            _record("stream", [0.01, 0.01]),
            _record("inject-8192", [0.5], ttft_s=4.0, num_prefill_chunks=8),
        ],
        steps=[_step(0, 1), _step(1, 0)],
        wall_s=8.0,
    )
    cell = summarize_trace(run, budget=64)

    assert set(cell["by_label"]) == {"stream", "inject-8192"}
    assert cell["by_label"]["inject-8192"]["ttft_mean_s"] == pytest.approx(4.0)
    assert cell["by_label"]["inject-8192"]["max_prefill_chunks"] == 8
    assert cell["by_label"]["stream"]["itl_max_s"] == pytest.approx(0.01)
    assert cell["max_prefill_chunks"] == 8


def test_summary_reports_budget_utilization_and_queue_extremes():
    steps = [replace(_step(0, 4), waiting_before=7), _step(1, 0)]
    run = TraceRun(requests=[_record("stream", [0.01])], steps=steps, wall_s=2.0)

    cell = summarize_trace(run, budget=32)

    assert cell["waiting_max"] == 7
    assert cell["batched_tokens_mean"] == pytest.approx((4 + 16) / 2)
    assert cell["budget_utilization_mean"] == pytest.approx(20 / (2 * 32))
    assert cell["prefill_steps"] == 1
    assert cell["output_tok_s"] == pytest.approx(2 / 2.0)
    assert cell["request_s"] == pytest.approx(1 / 2.0)


def test_prefill_coverage_exposes_prompts_served_from_prefix_cache():
    """自检指标：prompt 全量走过 prefill 时为 1，被缓存吃掉时显著小于 1。"""
    run = TraceRun(
        requests=[_record("stream", [0.01], prompt_tokens=32)],
        steps=[_step(0, 0), _step(1, 0)],   # 每个 prefill 步 16 token
        wall_s=1.0,
    )
    assert summarize_trace(run, budget=64)["prefill_coverage"] == pytest.approx(1.0)

    cached = TraceRun(
        requests=[_record("stream", [0.01], prompt_tokens=32)],
        steps=[_step(0, 0)],                # 只跑了一半，另一半命中前缀缓存
        wall_s=1.0,
    )
    assert summarize_trace(cached, budget=64)["prefill_coverage"] == pytest.approx(0.5)


def test_prefill_coverage_is_measured_end_to_end_by_the_fake_scheduler():
    specs = (RequestSpec("inject-16", 0, 16, 1),)
    run = run_trace(FakeEngine(budget=4), specs, _prompt, _params, clock=AutoClock())
    cell = summarize_trace(run, budget=4)
    assert cell["prompt_tokens_total"] == 16
    assert cell["prefill_tokens_total"] == 16
    assert cell["prefill_coverage"] == pytest.approx(1.0)


def test_summary_of_empty_trace_reports_none_instead_of_zero():
    cell = summarize_trace(TraceRun(), budget=64)
    assert cell["num_steps"] == 0
    assert cell["itl_p99_s"] is None
    assert cell["budget_utilization_mean"] is None
    assert cell["prefill_coverage"] is None
    assert cell["waiting_max"] == 0


# --- Pareto 与重复聚合 ---------------------------------------------------------


def _row(variant: str, budget: int, itl: float | None, tok_s: float | None, **kwargs):
    row = {
        "variant": variant,
        "budget": budget,
        "repeat_index": 0,
        "status": "ok",
        "itl_p99_s": itl,
        "output_tok_s": tok_s,
    }
    row.update(kwargs)
    return row


def test_pareto_front_drops_dominated_cells_and_sorts_by_throughput():
    rows = [
        _row("a", 512, 0.05, 100.0),    # 被 (0.04, 120) 全面压制
        _row("a", 1024, 0.04, 120.0),
        _row("a", 2048, 0.02, 90.0),    # 吞吐低但最公平，保留
        _row("a", 4096, 0.10, 200.0),   # 最不公平但吞吐最高，保留
    ]
    front = pareto_front(rows)
    assert [r["budget"] for r in front] == [2048, 1024, 4096]


def test_pareto_front_keeps_coincident_points():
    rows = [_row("a", 512, 0.05, 100.0), _row("b", 512, 0.05, 100.0)]
    assert len(pareto_front(rows)) == 2


def test_pareto_front_excludes_failed_and_missing_metric_cells():
    rows = [
        _row("a", 512, 0.05, 100.0),
        _row("a", 1024, None, 500.0),
        {"variant": "a", "budget": 2048, "status": "oom", "itl_p99_s": 0.001,
         "output_tok_s": 999.0},
    ]
    assert [r["budget"] for r in pareto_front(rows)] == [512]


def test_pareto_front_accepts_alternative_fairness_key():
    rows = [
        _row("a", 512, 0.05, 100.0, max_decode_gap_s=0.9),
        _row("a", 1024, 0.04, 120.0, max_decode_gap_s=2.0),
    ]
    front = pareto_front(rows, fairness_key="max_decode_gap_s")
    assert [r["budget"] for r in front] == [512, 1024]


def test_median_over_repeats_collapses_scalars_and_drops_repeat_index():
    rows = [
        _row("a", 512, 0.05, 100.0),
        {**_row("a", 512, 0.01, 300.0), "repeat_index": 1},
        {**_row("a", 512, 0.03, 200.0), "repeat_index": 2},
    ]
    merged = median_over_repeats(rows)
    assert len(merged) == 1
    assert merged[0]["itl_p99_s"] == pytest.approx(0.03)
    assert merged[0]["output_tok_s"] == pytest.approx(200.0)
    assert merged[0]["repeats"] == 3
    assert "repeat_index" not in merged[0]


def test_median_over_repeats_surfaces_any_failure_instead_of_hiding_it():
    rows = [
        _row("a", 512, 0.05, 100.0),
        {"variant": "a", "budget": 512, "repeat_index": 1, "status": "oom:boom"},
    ]
    merged = median_over_repeats(rows)
    assert merged[0]["status"] == "oom:boom"
    assert merged[0]["itl_p99_s"] == pytest.approx(0.05)


def test_median_over_repeats_keeps_all_failed_group_as_failure():
    rows = [{"variant": "a", "budget": 512, "repeat_index": 0, "status": "oom:boom"}]
    assert median_over_repeats(rows)[0]["status"] == "oom:boom"


def test_median_over_repeats_backfills_identity_on_legacy_rows():
    """老结果文件没有 execution_mode 字段，也不能让失败格把整份报告炸掉。"""
    rows = [{"variant": "a", "budget": 512, "repeat_index": 0, "status": "oom"}]
    merged = median_over_repeats(rows)
    assert merged[0]["execution_mode"] == "eager"
    assert merged[0]["status"] == "oom"


def test_execution_mode_separates_groups():
    rows = [
        _row("a", 512, 0.05, 100.0, execution_mode="eager"),
        _row("a", 512, 0.02, 200.0, execution_mode="cuda_graph"),
    ]
    merged = median_over_repeats(rows)
    assert len(merged) == 2
    assert {r["execution_mode"] for r in merged} == {"eager", "cuda_graph"}


def test_assert_port_free_rejects_a_busy_engine_port():
    """并发跑会争显存把 KV 池压小，测出来的时延不可信，必须开跑前就拒绝。"""
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        busy_port = server.getsockname()[1]
        with pytest.raises(SystemExit, match=str(busy_port)):
            assert_port_free(busy_port)


def test_assert_port_free_passes_on_a_free_port():
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        free_port = probe.getsockname()[1]
    assert_port_free(free_port)  # 端口已释放，不应抛异常


def test_transient_bind_failure_is_distinguished_from_real_failures():
    """端口未释放要重试；OOM 之类的真失败必须原样记录，不能被重试掩盖。"""
    assert _is_transient_bind_failure(
        [{"status": "engine_failed:DistNetworkError('... EADDRINUSE ...')"}]
    )
    assert _is_transient_bind_failure(
        [{"status": "worker_failed: address already in use"}]
    )
    assert not _is_transient_bind_failure([{"status": "engine_failed:OutOfMemoryError"}])
    assert not _is_transient_bind_failure([{"status": "ok"}])
    assert not _is_transient_bind_failure([])


def test_format_report_renders_failed_cells_without_dropping_them():
    rows = [
        _row("w8a8_int8kv", 512, 0.05, 100.0, request_s=0.5, itl_mean_s=0.01,
             itl_p95_s=0.03, itl_max_s=0.2, max_decode_gap_steps=3,
             max_decode_gap_s=0.4, waiting_max=2, budget_utilization_mean=0.8,
             by_label={"stream": {"count": 2, "ttft_mean_s": 0.1,
                                  "ttft_p95_s": 0.2, "max_prefill_chunks": 1}}),
        {"variant": "w8a8_fp16kv", "budget": 8192, "repeat_index": 0,
         "status": "oom:cuda"},
    ]
    report = format_report(rows, ["stream"])
    assert "oom:cuda" in report
    # 最坏停顿排在 p99 之前：p99 会因分块变少而假性变好（见 format_report 注释）。
    assert report.index("ITL max") < report.index("ITL p99 ↓")
    # 每一行的单元格数必须与表头一致，否则 Markdown 表会错列。
    for line in report.splitlines():
        if line.startswith("|") and "---" not in line:
            assert line.count("|") in (6, 10, 11, 16), line


# --- 配置 ---------------------------------------------------------------------


def test_shipped_config_passes_schema_validation():
    config = load_mixed_batch_trace_config(
        MIXED_BATCH_TRACE_CONFIG_PATH, require_model=False
    )
    assert config.schema_version == 1
    assert set(config.kv_variants) <= set(KV_VARIANTS)
    assert config.decode_stream["total_requests"] >= config.decode_stream["concurrency"]
    # 配置能直接喂进负载构造，不需要中间转换层。
    specs = build_workload(config.decode_stream, config.injections)
    assert len(specs) == config.decode_stream["total_requests"] + len(config.injections)
    assert sorted({s.prompt_tokens for s in specs if s.label != "stream"}) == [
        2048, 8192, 16384
    ]


def test_shipped_config_round_trips_through_to_json():
    config = load_mixed_batch_trace_config(
        MIXED_BATCH_TRACE_CONFIG_PATH, require_model=False
    )
    raw = json.loads(MIXED_BATCH_TRACE_CONFIG_PATH.read_text(encoding="utf-8"))
    payload = config.to_json()
    assert payload["budgets"] == raw["budgets"]
    assert payload["decode_stream"] == raw["decode_stream"]
    assert payload["injections"] == raw["injections"]


def _write_config(tmp_path, **overrides):
    raw = json.loads(MIXED_BATCH_TRACE_CONFIG_PATH.read_text(encoding="utf-8"))
    raw.update(overrides)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


def test_unknown_config_key_is_rejected(tmp_path):
    path = _write_config(tmp_path, chunk_budget=512)
    with pytest.raises(QuantConfigError, match="chunk_budget"):
        load_mixed_batch_trace_config(path, require_model=False)


def test_stream_total_requests_below_concurrency_is_rejected(tmp_path):
    path = _write_config(
        tmp_path,
        decode_stream={
            "concurrency": 8,
            "prompt_tokens": 256,
            "output_tokens": 384,
            "total_requests": 4,
            "arrival_period_steps": 40,
        },
    )
    with pytest.raises(QuantConfigError, match="total_requests"):
        load_mixed_batch_trace_config(path, require_model=False)


def test_unknown_kv_variant_is_rejected(tmp_path):
    path = _write_config(tmp_path, kv_variants=["w8a8_int8kv", "fp16_fp16kv"])
    with pytest.raises(QuantConfigError, match="fp16_fp16kv"):
        load_mixed_batch_trace_config(path, require_model=False)


def test_zero_budget_is_rejected(tmp_path):
    path = _write_config(tmp_path, budgets=[0, 512])
    with pytest.raises(QuantConfigError, match="budgets"):
        load_mixed_batch_trace_config(path, require_model=False)


def test_injection_missing_field_is_rejected(tmp_path):
    path = _write_config(
        tmp_path, injections=[{"prompt_tokens": 2048, "output_tokens": 32}]
    )
    with pytest.raises(QuantConfigError, match="at_step"):
        load_mixed_batch_trace_config(path, require_model=False)


def test_missing_model_directory_is_rejected_by_default(tmp_path):
    path = _write_config(tmp_path, model=str(tmp_path / "no-such-checkpoint"))
    with pytest.raises(QuantConfigError, match="路径不存在"):
        load_mixed_batch_trace_config(path)
