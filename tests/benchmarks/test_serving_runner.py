"""`serving_runner.py` 的假时钟/假引擎测试：入场排队、阶段归属、drain 超时与
timeline 守恒。假引擎只实现 `serving_runner` 模块 docstring 声明的最小接口。
"""

from types import SimpleNamespace

import pytest

from tests.benchmarks.serving_metrics import ttft_s
from tests.benchmarks.serving_runner import (
    PlannedRequest,
    build_open_loop_plan,
    plan_open_loop_arrivals,
    run_open_loop_session,
)


class FakeClock:
    """手动推进的假时钟；`step_duration` 之外的推进只来自显式 `sleep()`。"""

    def __init__(self):
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, dt: float) -> None:
        self.now += dt


class _FakeBlockManager:
    def __init__(self):
        self.used_block_ids: list[int] = []
        self.free_block_ids: list[int] = list(range(64))


class _FakeStats:
    def __init__(self):
        self.preemptions = 0
        self.recomputed_prefill_tokens = 0
        self.swap_preemptions = 0
        self.swap_overflow_recompute = 0


class _FakeScheduler:
    def __init__(self):
        self.waiting: list[SimpleNamespace] = []
        self.running: list[SimpleNamespace] = []
        # 真实 Scheduler 无条件建这四个 transient 队列，与 preemption_recovery、
        # hybrid_state_host_bytes 都无关。
        self.swapping_out: list[SimpleNamespace] = []
        self.swapped: list[SimpleNamespace] = []
        self.restoring: list[SimpleNamespace] = []
        self.prefix_restoring: list[SimpleNamespace] = []
        self.block_manager = _FakeBlockManager()
        self.stats = _FakeStats()


class FakeEngine:
    """决定性的假引擎：每次 `step()` 把 clock 推进 `step_duration`，容量无限。

    `sampling_params` 约定为一个 int：目标输出 token 数。默认每步产出 1 个 token；
    传 `tokens_per_step` 可让某个请求在单步内交付多个 token，用来测「同 step 多
    token 使用同一交付时刻」。传 `finish_without_token=True` 的请求在最后一步只
    交付 finish 标记、不带新 token，用来测 finish-only 输出。
    """

    def __init__(self, clock: FakeClock, *, step_duration: float = 0.02):
        self.clock = clock
        self.step_duration = step_duration
        self.scheduler = _FakeScheduler()
        self._next_id = 0
        self._remaining: dict[int, int] = {}
        self._tokens_per_step: dict[int, int] = {}
        self._finish_without_token: dict[int, bool] = {}

    def add_request(self, prompt, sampling_params) -> None:
        seq_id = self._next_id
        self._next_id += 1
        spec = sampling_params if isinstance(sampling_params, dict) else {"max_tokens": sampling_params}
        self._remaining[seq_id] = spec.get("max_tokens", 3)
        self._tokens_per_step[seq_id] = spec.get("tokens_per_step", 1)
        self._finish_without_token[seq_id] = spec.get("finish_without_token", False)
        self.scheduler.waiting.append(SimpleNamespace(seq_id=seq_id, prompt=prompt))

    def is_finished(self) -> bool:
        return not self.scheduler.waiting and not self.scheduler.running

    def step(self):
        self.clock.sleep(self.step_duration)
        while self.scheduler.waiting:
            self.scheduler.running.append(self.scheduler.waiting.pop(0))

        outputs = []
        still_running = []
        decode_tokens = 0
        for seq in self.scheduler.running:
            seq_id = seq.seq_id
            remaining = self._remaining[seq_id]
            per_step = min(self._tokens_per_step[seq_id], remaining)
            finish_without_token = self._finish_without_token[seq_id] and remaining <= per_step

            if finish_without_token:
                # 只交付 finish 标记，不带新 token（finish-only 输出）。
                outputs.append((seq_id, [], "stop"))
                continue

            delta = [1] * per_step
            remaining -= per_step
            decode_tokens += per_step
            self._remaining[seq_id] = remaining
            finish = "stop" if remaining <= 0 else None
            outputs.append((seq_id, delta, finish))
            if finish is None:
                still_running.append(seq)
        self.scheduler.running = still_running
        return outputs, 0, decode_tokens


def _request_factory(index: int):
    return [7, 7, 7], 3  # 固定 3 token 输出


# --- 1. TTFT 从计划到达而非 add_request 时刻开始 ---------------------------------


def test_ttft_uses_planned_arrival_not_admission_time():
    clock = FakeClock()
    engine = FakeEngine(clock, step_duration=0.02)
    planned = [
        PlannedRequest(request_id=0, planned_arrival_s=0.0, prompt=[1], sampling_params=5),
        # 落在第一个 step 的执行区间 [0, 0.02) 内，只能等该 step 结束才被接纳。
        PlannedRequest(request_id=1, planned_arrival_s=0.005, prompt=[2], sampling_params=1),
    ]
    trace = run_open_loop_session(
        engine, planned, warmup_duration_s=0.0, measurement_duration_s=1.0, drain_timeout_s=1.0, clock=clock, sleep=clock.sleep
    )
    record1 = next(r for r in trace.records if r["request_id"] == 1)
    assert record1["admitted_at_s"] == pytest.approx(0.02)  # 被迟到第一个 step 结束才接纳
    assert record1["first_token_at_s"] == pytest.approx(0.04)  # 接纳它的那个 step 里就出首字
    # TTFT 必须以计划到达为起点，含入场排队延迟，而不是从实际接纳时刻算起。
    assert ttft_s(record1) == pytest.approx(0.04 - 0.005)
    assert ttft_s(record1) != pytest.approx(0.04 - 0.02)


# --- 2. traffic warmup 与 measurement 连续，measurement cohort 归属正确 -----------


def test_warmup_and_measurement_share_one_continuous_arrival_process():
    planned = build_open_loop_plan(
        rate_req_s=20.0, warmup_duration_s=0.5, measurement_duration_s=0.5, seed=0, request_factory=_request_factory
    )
    direct_offsets = plan_open_loop_arrivals(20.0, 1.0, seed=0)
    assert [p.planned_arrival_s for p in planned] == pytest.approx(direct_offsets)
    assert any(p.planned_arrival_s < 0.5 for p in planned)
    assert any(p.planned_arrival_s >= 0.5 for p in planned)


def test_measurement_cohort_only_includes_measurement_phase_arrivals():
    clock = FakeClock()
    engine = FakeEngine(clock, step_duration=0.01)
    planned = [
        PlannedRequest(request_id=0, planned_arrival_s=0.0, prompt=[1], sampling_params=1),  # warmup
        PlannedRequest(request_id=1, planned_arrival_s=0.3, prompt=[2], sampling_params=1),  # measurement
    ]
    trace = run_open_loop_session(
        engine, planned, warmup_duration_s=0.2, measurement_duration_s=0.5, drain_timeout_s=1.0, clock=clock, sleep=clock.sleep
    )
    cohort = trace.measurement_records()
    assert [r["request_id"] for r in cohort] == [1]
    assert trace.records[0]["phase"] == "warmup"


# --- 3. 所有计划到达都被接纳或明确 timeout ----------------------------------------


def test_every_planned_request_is_admitted_or_explicitly_timed_out():
    clock = FakeClock()
    engine = FakeEngine(clock, step_duration=0.05)
    # 输出很长的请求会撑爆一个很短的 drain_timeout。
    planned = [
        PlannedRequest(request_id=0, planned_arrival_s=0.0, prompt=[1], sampling_params=100),
        PlannedRequest(request_id=1, planned_arrival_s=0.01, prompt=[2], sampling_params=1),
    ]
    trace = run_open_loop_session(
        engine, planned, warmup_duration_s=0.0, measurement_duration_s=0.05, drain_timeout_s=0.05, clock=clock, sleep=clock.sleep
    )
    assert len(trace.records) == 2
    for record in trace.records:
        assert record["admitted_at_s"] is not None
        assert record["completed_at_s"] is not None or record["timed_out"] is True
    long_request = next(r for r in trace.records if r["request_id"] == 0)
    assert long_request["timed_out"] is True  # 100 token 的请求熬不过短 drain_timeout
    short_request = next(r for r in trace.records if r["request_id"] == 1)
    assert short_request["timed_out"] is False
    assert short_request["completed_at_s"] is not None


# --- 4. drain 继续更新请求完成，但不增加 measurement-window throughput -----------


def test_drain_updates_completion_but_stays_out_of_measurement_timeline():
    clock = FakeClock()
    engine = FakeEngine(clock, step_duration=0.025)
    planned = [
        # 第一步落在 measurement 窗口内（产出真实 measurement 样本），第二、三步
        # 跨过 measurement_end_s=0.1，完成时刻必然落进 drain。
        PlannedRequest(request_id=0, planned_arrival_s=0.055, prompt=[1], sampling_params=3),
    ]
    trace = run_open_loop_session(
        engine, planned, warmup_duration_s=0.0, measurement_duration_s=0.1, drain_timeout_s=1.0, clock=clock, sleep=clock.sleep
    )
    record = trace.records[0]
    assert record["completed_at_s"] is not None
    assert record["completed_at_s"] > 0.1  # 完成时刻落在 measurement_end_s 之后
    measurement_samples = trace.measurement_timeline()
    assert measurement_samples, "应有至少一个真实的 measurement 阶段 timeline 样本"
    assert all(sample["completed_requests_cumulative"] == 0 for sample in measurement_samples)
    completion_samples = [s for s in trace.timeline if s["completed_requests_cumulative"] > 0]
    assert completion_samples, "应有 timeline 样本记录到该请求完成"
    assert completion_samples[0]["phase"] == "drain"


# --- 5. 每个 step 的多个 token 使用同一交付时刻 -----------------------------------


def test_multi_token_step_shares_single_delivery_timestamp():
    clock = FakeClock()
    engine = FakeEngine(clock, step_duration=0.03)
    planned = [PlannedRequest(request_id=0, planned_arrival_s=0.0, prompt=[1], sampling_params={"max_tokens": 4, "tokens_per_step": 4})]
    trace = run_open_loop_session(
        engine, planned, warmup_duration_s=0.0, measurement_duration_s=1.0, drain_timeout_s=1.0, clock=clock, sleep=clock.sleep
    )
    record = trace.records[0]
    assert record["num_output_tokens"] == 4
    assert record["token_delivery_offsets_s"] == pytest.approx([0.03])  # 一次交付事件
    assert record["delivery_chunk_sizes"] == [4]  # burst 大小如实记录，不拆成 4 个插值点


# --- 6. finish-only output 也记录 completion --------------------------------------


def test_finish_only_output_still_records_completion():
    clock = FakeClock()
    engine = FakeEngine(clock, step_duration=0.02)
    planned = [
        PlannedRequest(
            request_id=0,
            planned_arrival_s=0.0,
            prompt=[1],
            sampling_params={"max_tokens": 1, "finish_without_token": True},
        )
    ]
    trace = run_open_loop_session(
        engine, planned, warmup_duration_s=0.0, measurement_duration_s=1.0, drain_timeout_s=1.0, clock=clock, sleep=clock.sleep
    )
    record = trace.records[0]
    assert record["num_output_tokens"] == 0
    assert record["token_delivery_offsets_s"] == []
    assert record["finish_reason"] == "stop"
    assert record["completed_at_s"] is not None


# --- 7. timeline 的 queue/running/completed/token 计数单调且守恒 -----------------


def test_timeline_counters_are_monotonic_and_conserved():
    clock = FakeClock()
    engine = FakeEngine(clock, step_duration=0.02)
    planned = build_open_loop_plan(
        rate_req_s=50.0, warmup_duration_s=0.0, measurement_duration_s=0.3, seed=1, request_factory=_request_factory
    )
    trace = run_open_loop_session(
        engine, planned, warmup_duration_s=0.0, measurement_duration_s=0.3, drain_timeout_s=2.0, clock=clock, sleep=clock.sleep
    )
    completed = [s["completed_requests_cumulative"] for s in trace.timeline]
    tokens = [s["output_tokens_cumulative"] for s in trace.timeline]
    assert completed == sorted(completed)
    assert tokens == sorted(tokens)
    assert completed[-1] == sum(1 for r in trace.records if r["completed_at_s"] is not None)
    assert tokens[-1] == sum(r["num_output_tokens"] for r in trace.records)


# --- 8. 输入长度、arrival 顺序和非法 duration 显式报错 ----------------------------


def test_plan_open_loop_arrivals_rejects_nonpositive_inputs():
    with pytest.raises(ValueError):
        plan_open_loop_arrivals(0.0, 10.0, seed=0)
    with pytest.raises(ValueError):
        plan_open_loop_arrivals(1.0, 0.0, seed=0)


def test_run_open_loop_session_rejects_illegal_durations():
    clock = FakeClock()
    engine = FakeEngine(clock)
    planned = [PlannedRequest(request_id=0, planned_arrival_s=0.0, prompt=[1], sampling_params=1)]
    with pytest.raises(ValueError):
        run_open_loop_session(engine, planned, warmup_duration_s=-1.0, measurement_duration_s=1.0, drain_timeout_s=1.0)
    with pytest.raises(ValueError):
        run_open_loop_session(engine, planned, warmup_duration_s=0.0, measurement_duration_s=0.0, drain_timeout_s=1.0)
    with pytest.raises(ValueError):
        run_open_loop_session(engine, planned, warmup_duration_s=0.0, measurement_duration_s=1.0, drain_timeout_s=0.0)


def test_run_open_loop_session_rejects_arrivals_outside_traffic_windows():
    clock = FakeClock()
    engine = FakeEngine(clock)
    outside = [PlannedRequest(request_id=0, planned_arrival_s=1.0, prompt=[1], sampling_params=1)]
    with pytest.raises(ValueError, match="warmup 或 measurement"):
        run_open_loop_session(engine, outside, warmup_duration_s=0.0, measurement_duration_s=1.0, drain_timeout_s=1.0)


def test_run_open_loop_session_rejects_unsorted_plan():
    clock = FakeClock()
    engine = FakeEngine(clock)
    unsorted = [
        PlannedRequest(request_id=0, planned_arrival_s=1.0, prompt=[1], sampling_params=1),
        PlannedRequest(request_id=1, planned_arrival_s=0.5, prompt=[2], sampling_params=1),
    ]
    with pytest.raises(ValueError):
        run_open_loop_session(engine, unsorted, warmup_duration_s=0.0, measurement_duration_s=2.0, drain_timeout_s=1.0)
