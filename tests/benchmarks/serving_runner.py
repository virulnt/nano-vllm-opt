"""Open-loop serving 会话的执行与原始观测：生成/接收计划到达表，驱动 admission 与
`engine.step()`，记录真实 token 交付与请求完成时刻，执行 warmup/measurement/drain
三阶段并输出逐 step timeline。

只产出符合 `serving_metrics._REQUIRED_RECORD_FIELDS` 的原始记录，不在这里判定 SLO、
容量或"稳定性"——那些判读逻辑全部收敛在 `serving_metrics.py`。

引擎契约（`engine` 参数需满足）：
    - ``add_request(prompt, sampling_params)``：提交一条请求；
    - ``scheduler.waiting``：FIFO 序列，最新提交的请求在末尾（读 `[-1].seq_id`）；
    - ``scheduler.running``：当前驻留序列；
    - ``scheduler.block_manager.used_block_ids`` / ``free_block_ids``：KV 块占用；
    - ``scheduler.stats.preemptions`` / ``recomputed_prefill_tokens``：累计计数器；
    - ``step()`` -> ``(outputs, prefill_tokens, decode_tokens)``，
      ``outputs`` 为 ``[(seq_id, delta_token_ids, finish_reason), ...]``；
    - ``is_finished()``：调度器是否已无等待或运行中的请求。

这与 `myvllm.engine.llm_engine.LLMEngine` 的实际接口一致；测试用 fake engine 替身。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from random import Random
from time import perf_counter
from typing import Any

# --- 到达计划 --------------------------------------------------------------------


@dataclass(slots=True, frozen=True)
class PlannedRequest:
    """一条计划请求：到达时刻与其 prompt/采样参数。"""

    request_id: int
    planned_arrival_s: float
    prompt: Any
    sampling_params: Any


def plan_open_loop_arrivals(rate_req_s: float, duration_s: float, seed: int) -> list[float]:
    """连续泊松过程在 `[0, duration_s)` 内的到达时刻（秒），升序返回。

    用指数分布到达间隔而非等间隔：等间隔到达不会产生排队，测出来的是流水线延迟
    而不是排队系统的行为。这是 vLLM `benchmark_serving` 与 MLPerf LoadGen server
    场景的同一口径。
    """
    if rate_req_s <= 0:
        raise ValueError(f"rate_req_s 必须为正：{rate_req_s}")
    if duration_s <= 0:
        raise ValueError(f"duration_s 必须为正：{duration_s}")
    rng = Random(seed)
    offsets: list[float] = []
    now = 0.0
    while True:
        now += rng.expovariate(rate_req_s)
        if now >= duration_s:
            break
        offsets.append(now)
    return offsets


def build_open_loop_plan(
    rate_req_s: float,
    *,
    warmup_duration_s: float,
    measurement_duration_s: float,
    seed: int,
    request_factory: Callable[[int], tuple[Any, Any]],
) -> list[PlannedRequest]:
    """traffic warmup 与 measurement 共用同一个连续到达过程。

    两段各起一个独立泊松过程会在窗口边界制造人为的冷启动缺口或到达重叠；warmup
    存在的意义正是让队列与 batch 形态在 measurement 开始前已进入工作状态，因此
    两段必须是同一次连续采样（同一 `seed`、同一 `rate_req_s`），不能分别生成再
    拼接。

    Args:
        request_factory: 按到达序号生成 `(prompt, sampling_params)`；不同序号可
            返回不同 prompt，避免同并发格内前缀缓存互相污染。
    """
    offsets = plan_open_loop_arrivals(rate_req_s, warmup_duration_s + measurement_duration_s, seed)
    planned = []
    for index, offset in enumerate(offsets):
        prompt, sampling_params = request_factory(index)
        planned.append(
            PlannedRequest(request_id=index, planned_arrival_s=offset, prompt=prompt, sampling_params=sampling_params)
        )
    return planned


def _phase_for_arrival(planned_arrival_s: float, *, warmup_duration_s: float) -> str:
    return "warmup" if planned_arrival_s < warmup_duration_s else "measurement"


def _new_record(req: PlannedRequest, *, phase: str, admitted_at_s: float) -> dict[str, Any]:
    return {
        "request_id": req.request_id,
        "phase": phase,
        "planned_arrival_s": req.planned_arrival_s,
        "admitted_at_s": admitted_at_s,
        "first_token_at_s": None,
        "last_token_at_s": None,
        "completed_at_s": None,
        "token_delivery_offsets_s": [],
        "delivery_chunk_sizes": [],
        "num_output_tokens": 0,
        "finish_reason": None,
        "timed_out": False,
    }


def _scheduler_snapshot(engine) -> dict[str, Any]:
    scheduler = engine.scheduler
    block_manager = scheduler.block_manager
    kv_used = len(block_manager.used_block_ids)
    total_blocks = kv_used + len(block_manager.free_block_ids)
    return {
        "waiting_requests": len(scheduler.waiting),
        "running_requests": len(scheduler.running),
        "kv_used_blocks": kv_used,
        "kv_utilization": (kv_used / total_blocks) if total_blocks > 0 else None,
        "preemptions_cumulative": scheduler.stats.preemptions,
        "recomputed_prefill_tokens_cumulative": scheduler.stats.recomputed_prefill_tokens,
        # 四个 transient 队列都不在可调度集合里：它们同时为 0 而 waiting 仍在涨，
        # 说明压力不是传输造成的；持续非零则说明请求卡在传输而不是算力上。少记一个
        # 队列，卡在那里的请求在监控里就既不 waiting 也不 running，凭空消失。
        "swapping_out_requests": len(scheduler.swapping_out),
        "swapped_requests": len(scheduler.swapped),
        "restoring_requests": len(scheduler.restoring),
        "prefix_restoring_requests": len(scheduler.prefix_restoring),
        "swap_preemptions_cumulative": scheduler.stats.swap_preemptions,
        "swap_overflow_recompute_cumulative": scheduler.stats.swap_overflow_recompute,
    }


def _timeline_sample(
    engine, *, timestamp_s: float, phase: str, completed_requests_cumulative: int, output_tokens_cumulative: int, max_step_s: float
) -> dict[str, Any]:
    snapshot = _scheduler_snapshot(engine)
    return {
        "timestamp_s": timestamp_s,
        "phase": phase,
        "waiting_requests": snapshot["waiting_requests"],
        "running_requests": snapshot["running_requests"],
        "completed_requests_cumulative": completed_requests_cumulative,
        "output_tokens_cumulative": output_tokens_cumulative,
        "kv_used_blocks": snapshot["kv_used_blocks"],
        "kv_utilization": snapshot["kv_utilization"],
        "preemptions_cumulative": snapshot["preemptions_cumulative"],
        "recomputed_prefill_tokens_cumulative": snapshot["recomputed_prefill_tokens_cumulative"],
        "swapping_out_requests": snapshot["swapping_out_requests"],
        "swapped_requests": snapshot["swapped_requests"],
        "restoring_requests": snapshot["restoring_requests"],
        "swap_preemptions_cumulative": snapshot["swap_preemptions_cumulative"],
        "swap_overflow_recompute_cumulative": snapshot["swap_overflow_recompute_cumulative"],
        "max_step_s": max_step_s,
    }


# --- 会话执行 --------------------------------------------------------------------


@dataclass(slots=True)
class SessionTrace:
    """一次连续 warmup→measurement→drain 会话的原始观测。"""

    records: list[dict[str, Any]] = field(default_factory=list)
    timeline: list[dict[str, Any]] = field(default_factory=list)
    warmup_duration_s: float = 0.0
    measurement_duration_s: float = 0.0
    drain_timeout_s: float = 0.0
    wall_s: float = 0.0
    num_steps: int = 0

    def measurement_records(self) -> list[dict[str, Any]]:
        """measurement cohort：仅在 measurement 窗口内计划到达的请求。"""
        return [record for record in self.records if record["phase"] == "measurement"]

    def measurement_timeline(self) -> list[dict[str, Any]]:
        return [sample for sample in self.timeline if sample["phase"] == "measurement"]


def run_open_loop_session(
    engine,
    planned: Sequence[PlannedRequest],
    *,
    warmup_duration_s: float,
    measurement_duration_s: float,
    drain_timeout_s: float,
    clock: Callable[[], float] = perf_counter,
    sleep: Callable[[float], None] | None = None,
) -> SessionTrace:
    """驱动一次连续的 open-loop 会话：traffic warmup → measurement → drain。

    TTFT 的起点是**计划到达时刻**，不是实际 `add_request` 时刻：驱动线程与
    `engine.step()` 在同一线程里，落在某一步执行期间的到达只能等该步结束才被
    接纳，这段入场排队属于被测系统，必须留在 TTFT 里（`admitted_at_s` 单独记录
    这段延迟，便于事后区分"只是在等 step 边界"与"驱动线程本身跟不上"）。

    阶段边界只由计划到达表与两个持续时长推出：`elapsed < warmup_duration_s` 为
    warmup，`< warmup_duration_s + measurement_duration_s` 为 measurement，此后为
    drain。drain 阶段停止一切新到达，只推进已入场请求直到全部完成或
    `elapsed` 超过 `measurement_end_s + drain_timeout_s`；超时后仍未完成的请求
    保留在结果里并标记 `timed_out=True`，不予丢弃。

    Args:
        engine: 满足模块 docstring 描述接口的引擎（或桩）。
        planned: 按 `planned_arrival_s` 升序排列的计划请求表（`build_open_loop_plan`
            的输出）。
        warmup_duration_s: traffic warmup 时长；允许为 0（跳过 warmup，但仍与
            measurement 共享同一次到达采样）。
        measurement_duration_s: measurement 窗口时长，必须为正。
        drain_timeout_s: drain 阶段的最长追踪时长，必须为正。
        clock: 计时函数，测试注入假时钟用。
        sleep: 空闲等待函数；默认 `time.sleep`，假时钟测试传入推进时钟的桩。

    Returns:
        SessionTrace，`records` 按入场顺序排列。

    Raises:
        ValueError: 时长非法，或 `planned` 未按到达时刻升序排列。
    """
    if warmup_duration_s < 0:
        raise ValueError(f"warmup_duration_s 不能为负：{warmup_duration_s}")
    if measurement_duration_s <= 0:
        raise ValueError(f"measurement_duration_s 必须为正：{measurement_duration_s}")
    if drain_timeout_s <= 0:
        raise ValueError(f"drain_timeout_s 必须为正：{drain_timeout_s}")
    measurement_end_s = warmup_duration_s + measurement_duration_s
    for earlier, later in zip(planned, planned[1:]):
        if later.planned_arrival_s < earlier.planned_arrival_s:
            raise ValueError("planned 必须已按 planned_arrival_s 升序排列")
    if any(req.planned_arrival_s < 0 or req.planned_arrival_s >= measurement_end_s for req in planned):
        raise ValueError("planned arrival 必须落在 warmup 或 measurement window 内")

    if sleep is None:
        from time import sleep as _sleep

        sleep = _sleep

    drain_deadline_s = measurement_end_s + drain_timeout_s

    start = clock()
    records: dict[int, dict[str, Any]] = {}
    order: list[int] = []
    timeline: list[dict[str, Any]] = []
    pending = 0
    num_steps = 0
    completed_cumulative = 0
    output_tokens_cumulative = 0

    while True:
        elapsed = clock() - start
        while pending < len(planned) and planned[pending].planned_arrival_s <= elapsed:
            req = planned[pending]
            engine.add_request(req.prompt, req.sampling_params)
            seq_id = engine.scheduler.waiting[-1].seq_id
            phase = _phase_for_arrival(req.planned_arrival_s, warmup_duration_s=warmup_duration_s)
            records[seq_id] = _new_record(req, phase=phase, admitted_at_s=elapsed)
            order.append(seq_id)
            pending += 1

        all_admitted = pending >= len(planned)
        in_drain = all_admitted and elapsed >= measurement_end_s
        finished = engine.is_finished()

        if in_drain and (finished or elapsed > drain_deadline_s):
            break
        if finished:
            if not all_admitted:
                sleep(max(0.0, planned[pending].planned_arrival_s - (clock() - start)))
            else:
                # 已无新到达但还没到 measurement_end_s：空转等到窗口结束，下一轮循环
                # 会据此把状态判成 drain。
                wait = measurement_end_s - (clock() - start)
                if wait > 0:
                    sleep(wait)
            continue

        step_started = clock()
        outputs, _prefill_tokens, _decode_tokens = engine.step()
        now = clock() - start
        num_steps += 1
        # timeline 样本按 step **执行后** 的时刻归类，而不是 step 开始前的 `elapsed`：
        # 一个 step 可能跨越 measurement_end_s，若按起始时刻归类，会把实际发生在
        # drain 期间的完成/token 交付错记成 measurement 窗口内的观测。
        sample_phase = (
            "drain"
            if (all_admitted and now >= measurement_end_s)
            else ("warmup" if now < warmup_duration_s else "measurement")
        )
        delivered_tokens = 0
        for seq_id, delta, finish in outputs:
            record = records.get(seq_id)
            if record is None:
                continue
            if delta:
                # 一个 step 返回的多个 token 使用同一真实可见时刻，不做均匀插值；
                # `delivery_chunk_sizes` 保留 burst 大小供下游区分。
                record["token_delivery_offsets_s"].append(now)
                record["delivery_chunk_sizes"].append(len(delta))
                record["num_output_tokens"] += len(delta)
                if record["first_token_at_s"] is None:
                    record["first_token_at_s"] = now
                record["last_token_at_s"] = now
                delivered_tokens += len(delta)
            if finish is not None:
                # finish-only 输出（本步没有新 token，只有终止标记）也必须记完成时刻。
                record["finish_reason"] = finish
                record["completed_at_s"] = now
                completed_cumulative += 1
        output_tokens_cumulative += delivered_tokens
        timeline.append(
            _timeline_sample(
                engine,
                timestamp_s=now,
                phase=sample_phase,
                completed_requests_cumulative=completed_cumulative,
                output_tokens_cumulative=output_tokens_cumulative,
                max_step_s=clock() - step_started,
            )
        )

    for record in records.values():
        if record["completed_at_s"] is None:
            record["timed_out"] = True

    return SessionTrace(
        records=[records[seq_id] for seq_id in order],
        timeline=timeline,
        warmup_duration_s=warmup_duration_s,
        measurement_duration_s=measurement_duration_s,
        drain_timeout_s=drain_timeout_s,
        wall_s=clock() - start,
        num_steps=num_steps,
    )
