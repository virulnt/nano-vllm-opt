"""开环 goodput 入口与 step 驱动的纯函数验证：不建引擎、不碰 GPU。

开环最容易出的错不是算错分位数，而是**根本没施加设定的负载**：驱动线程与
`engine.step()` 抢同一个线程，或系统已过载到队列无界增长。这两种情况都会得到一张
数字看着正常的表，所以判废条件必须逐条钉死。
"""

from argparse import ArgumentTypeError
from collections import deque
from itertools import pairwise
from types import SimpleNamespace

import pytest

from tests.benchmarks.bench_goodput import (
    format_goodput_summary,
    format_goodput_table,
    load_is_valid,
    parse_float_list,
    poisson_arrivals,
    slo_attainment,
    steady_records,
    steady_window,
    sustainable_rate_interval,
    ttft_trend_ratio,
)
from tests.benchmarks.steploop import run_open_loop

# --- 到达过程 ------------------------------------------------------------------


def test_poisson_arrivals_are_monotone_and_match_the_mean_rate():
    offsets = poisson_arrivals(4.0, 20000, seed=7)

    assert offsets[0] == 0.0
    assert offsets == sorted(offsets)
    # 指数间隔的均值是 1/rate；大样本下经验均值应贴近它。等间隔到达不会产生排队，
    # 测出来的是流水线延迟而不是排队系统行为，故这里必须是随机间隔。
    gaps = [b - a for a, b in pairwise(offsets)]
    assert sum(gaps) / len(gaps) == pytest.approx(0.25, rel=0.05)


def test_poisson_arrivals_are_reproducible_and_reject_nonpositive_rate():
    assert poisson_arrivals(2.0, 8, seed=3) == poisson_arrivals(2.0, 8, seed=3)
    assert poisson_arrivals(2.0, 8, seed=3) != poisson_arrivals(2.0, 8, seed=4)
    with pytest.raises(ValueError, match="到达率必须为正"):
        poisson_arrivals(0.0, 8, seed=0)


def test_parse_float_list_rejects_duplicates_and_nonpositive():
    assert parse_float_list("1,2.5,8", name="rates") == [1.0, 2.5, 8.0]
    for bad in ("1,1", "0,4", "-1", "", "nan"):
        with pytest.raises(ArgumentTypeError):
            parse_float_list(bad, name="rates")


# --- 稳态窗口与达成率 -----------------------------------------------------------


def test_steady_records_trim_by_arrival_order_not_by_latency():
    # 早到的请求延迟低（池子还空），晚到的高。按完成/延迟排序裁会优先裁掉快的那些，
    # 把达成率往坏的方向偏；必须按到达顺序裁。
    records = [
        {"arrival_offset_s": 2.0, "ttft_s": 0.9},
        {"arrival_offset_s": 0.0, "ttft_s": 0.1},
        {"arrival_offset_s": 1.0, "ttft_s": 0.5},
    ]
    steady = steady_records(records, warmup_requests=1)
    assert [r["arrival_offset_s"] for r in steady] == [1.0, 2.0]


def test_slo_attainment_counts_every_request_including_those_without_tokens():
    records = [
        {"ttft_s": 0.2, "tpot_mean_s": 0.02},  # 达成
        {"ttft_s": 0.8, "tpot_mean_s": 0.02},  # TTFT 超标
        {"ttft_s": 0.2, "tpot_mean_s": 0.05},  # ITL 超标
        {"ttft_s": None, "tpot_mean_s": None},  # 没出 token：计未达成，不能剔出分母
        {"ttft_s": 0.2, "tpot_mean_s": None},  # 单 token 输出，只受 TTFT 约束
    ]
    result = slo_attainment(records, ttft_ms=500, tpot_ms=30)
    assert result == {"attainment": 0.4, "num_ok": 2, "num_requests": 5}
    assert slo_attainment([], ttft_ms=500, tpot_ms=30)["attainment"] is None


# --- 负载有效性判废 -------------------------------------------------------------


def test_load_is_invalid_when_admission_lags_far_behind_the_step_boundary():
    # 单步最长 0.05 s，入场却等了 0.3 s（6 倍）：驱动线程自己拖了后腿。
    ok, reason = load_is_valid(
        {"offered_rate_req_s": 4.0, "max_admission_delay_s": 0.3, "max_step_s": 0.05, "ttft_trend_ratio": 1.0}
    )
    assert (ok, reason) == (False, "driver_cannot_keep_up")


def test_waiting_one_step_boundary_is_not_a_driver_failure():
    # 单步 372 ms 的系统在 8 req/s（间隔 125 ms）下必然出现约 372 ms 的入场延迟。那是
    # 迭代级调度的固有行为、已计入 TTFT，按到达间隔判会把这种正常格全部误废。
    assert load_is_valid(
        {
            "offered_rate_req_s": 8.0,
            "max_admission_delay_s": 0.372,
            "max_step_s": 0.372,
            "ttft_trend_ratio": 1.1,
        }
    ) == (True, None)


def test_driver_check_is_skipped_without_step_timing():
    # 缺 max_step_s 时不做驱动判定：宁可不判，也不换一个错误的分母。
    assert load_is_valid({"offered_rate_req_s": 8.0, "max_admission_delay_s": 5.0, "ttft_trend_ratio": 1.0}) == (
        True,
        None,
    )


def test_steady_window_uses_arrival_to_last_completion_and_counts_steady_output():
    records = [
        {"arrival_offset_s": 1.0, "end_offset_s": 3.5, "num_output_tokens": 7},
        {"arrival_offset_s": 2.0, "end_offset_s": 4.0, "num_output_tokens": 5},
    ]
    window = steady_window(records)
    assert window == {
        "steady_start_s": 1.0,
        "steady_end_s": 4.0,
        "steady_duration_s": 3.0,
        "steady_output_tokens": 12.0,
    }
    assert steady_window([{"arrival_offset_s": 1.0, "num_output_tokens": 1}])["steady_duration_s"] is None


def test_ttft_trend_detects_a_growing_queue_and_ignores_a_stationary_one():
    # 前半段中位数 median(0.10, 0.12, 0.11) = 0.11；后半段 median(0.13, 0.10, 0.12) = 0.12。
    stable = [{"ttft_s": t} for t in (0.10, 0.12, 0.11, 0.13, 0.10, 0.12)]
    assert ttft_trend_ratio(stable) == pytest.approx(0.12 / 0.11)

    # 后半段 median(0.60, 0.90, 1.30) = 0.90，是前半段的 8.18 倍：队列在增长。
    growing = [{"ttft_s": t} for t in (0.10, 0.12, 0.11, 0.60, 0.90, 1.30)]
    assert ttft_trend_ratio(growing) == pytest.approx(0.90 / 0.11)

    # 分不出两段时不猜，返回 None 让调用方把该格当作无判据。
    assert ttft_trend_ratio([{"ttft_s": 0.1}, {"ttft_s": 0.2}]) is None
    assert ttft_trend_ratio([{"ttft_s": 0.0}] * 6) is None


def test_load_is_invalid_when_the_queue_grows_without_bound():
    ok, reason = load_is_valid({"offered_rate_req_s": 8.0, "max_admission_delay_s": 0.01, "ttft_trend_ratio": 8.2})
    assert (ok, reason) == (False, "queue_unbounded")


def test_load_stays_valid_when_the_drain_tail_drags_the_completion_rate_down():
    # 64 请求 / 2 req/s 的健康运行实测完成速率只有 1.73 (86%)，收尾解码占了整段墙钟的
    # 一大截。完成速率不参与判废，只有 TTFT 趋势才是排队是否稳定的判据。
    assert load_is_valid(
        {
            "offered_rate_req_s": 2.0,
            "max_admission_delay_s": 0.02,
            "achieved_rate_req_s": 1.73,
            "ttft_trend_ratio": 1.05,
        }
    ) == (True, None)


# --- goodput 边界 ---------------------------------------------------------------


def _rate_row(rate, attainment, **extra):
    base = {
        "offered_rate_req_s": rate,
        "status": "ok",
        "attainment": attainment,
        "achieved_rate_req_s": rate,
        "max_admission_delay_s": 0.001,
        "max_step_s": 0.01,
        "ttft_trend_ratio": 1.0,
    }
    base.update(extra)
    return base


def test_sustainable_rate_interval_reports_boundary_interval():
    rows = [_rate_row(1, 1.0), _rate_row(2, 1.0), _rate_row(4, 0.80), _rate_row(8, 0.30)]
    assert sustainable_rate_interval(rows, attainment_target=0.99) == {
        "sustainable_rate_req_s": 2.0,
        "first_failing_rate_req_s": 4.0,
    }


def test_sustainable_rate_interval_ignores_cells_whose_load_was_not_actually_applied():
    # 4 req/s 达成率看着满分，但驱动跟不上，实际施加的并不是 4 req/s，不能计入容量。
    rows = [_rate_row(1, 1.0), _rate_row(4, 1.0, max_admission_delay_s=0.5, max_step_s=0.01)]
    assert sustainable_rate_interval(rows, attainment_target=0.99)["sustainable_rate_req_s"] == 1.0


def test_sustainable_rate_interval_without_any_passing_rate():
    rows = [_rate_row(4, 0.5), _rate_row(8, 0.2)]
    assert sustainable_rate_interval(rows, attainment_target=0.99) == {
        "sustainable_rate_req_s": None,
        "first_failing_rate_req_s": 4.0,
    }


def test_render_keeps_invalid_cells_visible_with_their_reason():
    rows = [
        _rate_row(1, 1.0, ttft_p50_s=0.1, ttft_p99_s=0.2, output_tok_s=300.0, num_requests=224),
        _rate_row(8, 1.0, max_admission_delay_s=0.9, max_step_s=0.05),
        {"offered_rate_req_s": 16, "status": "engine_failed:oom"},
    ]
    table = format_goodput_table(rows, ttft_ms=500, tpot_ms=30)
    assert "driver_cannot_keep_up" in table
    assert "engine_failed:oom" in table
    summary = format_goodput_summary(rows, attainment_target=0.99)
    # 8 req/s 那格被判废，不能算作失败格；此时右端确实未知，但必须点名判废的格，
    # 否则「未测到失败格」会被读成「扫到顶都没压垮」。
    assert "≥1（未测到失败格）" in summary
    assert "8 req/s（driver_cannot_keep_up）" in summary


# --- 开环 step 驱动 -------------------------------------------------------------


class _FakeClock:
    """可手动推进的假时钟；读取不推进，只有 step 与 sleep 推进。"""

    def __init__(self):
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, delta: float) -> None:
        self.now += delta


class _FakeEngine:
    """每步给每条在跑序列产出 1 个 token；本步新入场的序列算作预填充。"""

    def __init__(self, clock, step_s, max_tokens):
        self.clock = clock
        self.step_s = step_s
        self.max_tokens = max_tokens
        self.scheduler = SimpleNamespace(waiting=deque())
        self.running: list[SimpleNamespace] = []
        self.next_id = 0
        self.emitted: dict[int, int] = {}

    def add_request(self, prompt, params):
        self.scheduler.waiting.append(SimpleNamespace(seq_id=self.next_id))
        self.next_id += 1

    def is_finished(self):
        return not self.scheduler.waiting and not self.running

    def step(self):
        admitted = list(self.scheduler.waiting)
        self.scheduler.waiting.clear()
        self.running.extend(admitted)
        self.clock.advance(self.step_s)
        outputs = []
        for seq in list(self.running):
            count = self.emitted.get(seq.seq_id, 0) + 1
            self.emitted[seq.seq_id] = count
            finish = "length" if count >= self.max_tokens else None
            outputs.append((seq.seq_id, [0], finish))
            if finish:
                self.running.remove(seq)
        return outputs, len(admitted), len(self.running)


def test_open_loop_measures_ttft_from_planned_arrival_not_from_actual_submit():
    clock = _FakeClock()
    engine = _FakeEngine(clock, step_s=1.0, max_tokens=2)
    # 第二条请求在 t=0.5 到达，但那时驱动正卡在 [0,1) 这一步里，只能在 t=1.0 入场。
    run = run_open_loop(
        engine,
        prompts=[[1], [2]],
        sampling_params=[None, None],
        arrival_offsets_s=[0.0, 0.5],
        clock=clock,
        sleep=lambda delta: clock.advance(delta),
    )

    records = run.request_records()
    assert [r["arrival_offset_s"] for r in records] == [0.0, 0.5]
    assert records[1]["admission_delay_s"] == pytest.approx(0.5)
    # 入场排队必须留在 TTFT 里：第二条在 t=1.0 入场、t=2.0 出首字，TTFT = 1.5s。
    # 若以实际提交时刻为起点会读成 1.0s，正好抹掉开环要测的那段排队。
    assert records[1]["ttft_s"] == pytest.approx(1.5)
    assert records[0]["ttft_s"] == pytest.approx(1.0)
    assert [record["end_offset_s"] for record in records] == pytest.approx([2.0, 3.0])


def test_open_loop_accumulates_every_step_prefill_and_decode_count():
    """实际 prefill 量必须逐 step 累计，而不是从 oracle 与命中量推导。

    prefix cache 评测的因果链后半段（丢失复用 → 额外 prefill）此前没有任何实测量，
    这里钉住 `engine.step()` 的两个返回值确实被收进 `OpenLoopRun` 而不是丢掉。
    """
    clock = _FakeClock()
    engine = _FakeEngine(clock, step_s=1.0, max_tokens=2)
    run = run_open_loop(
        engine,
        prompts=[[1], [2]],
        sampling_params=[None, None],
        arrival_offsets_s=[0.0, 0.5],
        clock=clock,
        sleep=lambda delta: clock.advance(delta),
    )
    # 三步：t0 收第一条（prefill=1，剩 1 条在跑）、t1 收第二条（prefill=1，第一条
    # 收尾后剩 1 条）、t2 无新到达（prefill=0，第二条收尾后剩 0 条）
    assert run.num_steps == 3
    assert run.prefill_tokens == 2
    assert run.decode_tokens == 2


def test_open_loop_waits_for_future_arrivals_instead_of_finishing_early():
    clock = _FakeClock()
    engine = _FakeEngine(clock, step_s=0.1, max_tokens=1)
    # 第一条早早跑完，池子空了；驱动必须等到 t=5.0 而不是把第二条丢掉。
    run = run_open_loop(
        engine,
        prompts=[[1], [2]],
        sampling_params=[None, None],
        arrival_offsets_s=[0.0, 5.0],
        clock=clock,
        sleep=lambda delta: clock.advance(delta),
    )

    assert len(run.seqs) == 2
    assert all(seq.num_output_tokens == 1 for seq in run.seqs)
    assert run.wall_s >= 5.0


def test_open_loop_reports_the_longest_step():
    clock = _FakeClock()
    engine = _FakeEngine(clock, step_s=0.25, max_tokens=3)
    run = run_open_loop(
        engine,
        prompts=[[1]],
        sampling_params=[None],
        arrival_offsets_s=[0.0],
        clock=clock,
        sleep=lambda delta: clock.advance(delta),
    )
    # load_is_valid 拿它当入场延迟的合理上界；缺这个字段时 op_goodput_cell 会在 GPU 上
    # 才炸（`OpenLoopRun` 是 slots dataclass，读不存在的字段直接 AttributeError）。
    assert run.max_step_s == pytest.approx(0.25)
    assert run.num_steps == 3


def test_open_loop_run_exposes_every_field_the_goodput_cell_reads():
    # op_goodput_cell 只能在 GPU 上跑，字段接线错了不会被别的用例发现。这里用一个空跑
    # 把它读到的属性全列出来当契约钉住。
    clock = _FakeClock()
    engine = _FakeEngine(clock, step_s=0.1, max_tokens=1)
    run = run_open_loop(engine, [[1]], [None], [0.0], clock=clock, sleep=lambda delta: clock.advance(delta))
    for attribute in ("seqs", "arrival_offsets_s", "admission_delays_s", "wall_s", "num_steps", "max_step_s"):
        assert hasattr(run, attribute), attribute
    assert set(run.request_records()[0]) >= {
        "ttft_s",
        "tpot_mean_s",
        "arrival_offset_s",
        "end_offset_s",
        "num_output_tokens",
    }


def test_open_loop_rejects_mismatched_input_lengths():
    clock = _FakeClock()
    engine = _FakeEngine(clock, step_s=0.1, max_tokens=1)
    with pytest.raises(ValueError, match="长度必须一致"):
        run_open_loop(engine, [[1], [2]], [None, None], [0.0], clock=clock, sleep=lambda d: None)
