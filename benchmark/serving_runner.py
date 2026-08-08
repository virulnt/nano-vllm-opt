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

import os

from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from random import Random
from time import perf_counter
from typing import Any

from benchmark.serving_diagnostics import ServingDiagnostics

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
        # 该请求实际被执行的 prefill token 数，含抢占后的重算；由 PrefillAccountant
        # 在每个成功 step 之后累加，不是"prompt 长度"也不是引擎生命周期命中计数。
        "executed_prefill_tokens": 0,
        "finish_reason": None,
        "timed_out": False,
        "num_preemptions": 0,
    }


def _hybrid_index_counters(scheduler) -> dict[str, dict[str, int]]:
    """GDN 检查点目录（GPU 与 host 层）的累计计数快照；无索引的引擎/桩返回空。

    快照挂进逐 step timeline 样本，让计数增量可以按窗口（warmup/measurement/drain）
    拆分——只在会话首尾取差会把 warmup 与 drain 的发布/补种混进 measurement 读数。
    """
    from dataclasses import asdict, is_dataclass

    out: dict[str, dict[str, int]] = {}
    for name, attr in (("gpu", "hybrid_state_index"), ("host", "hybrid_host_index")):
        index = getattr(scheduler, attr, None)
        stats = getattr(index, "stats", None) if index is not None else None
        if stats is None or not is_dataclass(stats):
            continue
        out[name] = asdict(stats)
    return out


PRESSURE_COUNTERS = (
    "repeat_preemptions", "repeat_preemptions_no_progress", "proactive_swap_preemptions",
    "headroom_deferrals", "swap_out_bytes", "swap_in_bytes",
)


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
        "prefix_restore_leases": len(scheduler.prefix_restore_leases),
        "swap_preemptions_cumulative": scheduler.stats.swap_preemptions,
        "swap_overflow_recompute_cumulative": scheduler.stats.swap_overflow_recompute,
        # 抢占诊断：swap 次数少可能只是准入更保守，必须与重复/白做的抢占和搬运字节一起读。
        **{f"{name}_cumulative": getattr(scheduler.stats, name) for name in PRESSURE_COUNTERS},
        "hybrid_counters": _hybrid_index_counters(scheduler),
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
        **{f"{name}_cumulative": snapshot[f"{name}_cumulative"] for name in PRESSURE_COUNTERS},
        "max_step_s": max_step_s,
        "hybrid_counters": snapshot["hybrid_counters"],
    }


# --- prefill 逐请求记账 -----------------------------------------------------------


class PrefillAccountingError(RuntimeError):
    """逐请求 prefill 归属与引擎自报总量不一致。

    出现这个异常说明探针的算式与引擎的 `step()` 已经不是同一个，此时这一列的
    任何数字都不再代表"实际执行的 prefill"，只能停止该列验收。
    """


class PrefillAccountant:
    """只读 schedule 探针：按 `seq_id` 记录每步**实际执行**的 prefill token。

    为什么只能挂在 `schedule()` 上：`seq.num_scheduled_tokens` 与 `seq.is_prefill`
    在 `Scheduler.postprocess` 里会被清零/翻转，step 结束后再快照读到的是清零后的
    值；而请求前后长度之差也不能用来倒推——被抢占重算的 token 会执行两次，长度差
    只算一次。因此必须在 schedule 返回、forward 之前取，在 step 成功之后记账。

    本探针不改变调度、不改变任何被喂给模型的张量：它只包一层读值再原样返回。
    """

    def __init__(self, engine):
        self._scheduler = getattr(engine, "scheduler", None)
        self._original = None
        self._pending: list[tuple[int, int]] = []
        self._pending_total = 0
        # 最近一次 schedule 的批构成（prefill 请求数，decode 请求数），供可选诊断读取。
        self.last_batch_requests = (0, 0)
        self.executed_prefill_tokens: dict[int, int] = {}
        self.total_prefill_tokens = 0
        self.mismatches: list[dict[str, Any]] = []
        self.discarded_steps = 0
        self.committed_steps = 0

    def __enter__(self) -> "PrefillAccountant":
        scheduler = self._scheduler
        if scheduler is None:
            raise PrefillAccountingError("engine 没有 scheduler，无法做逐请求 prefill 归属")
        self._original = scheduler.schedule

        def schedule(_original=self._original):
            seqs, is_prefill = _original()
            self._capture(seqs)
            return seqs, is_prefill

        scheduler.schedule = schedule
        return self

    def __exit__(self, *exc) -> None:
        if self._original is not None:
            self._scheduler.schedule = self._original

    def _capture(self, seqs) -> None:
        """记下本步各请求的 prefill 用量。算式与 `LLMEngine.step()` 逐字对齐。

        decode 序列的 `num_scheduled_tokens` 是 1，扣掉那 1 个 decode token 后恰好为 0；
        prefill 序列则是本步的 chunk 大小。
        """
        pending: list[tuple[int, int]] = []
        total = 0
        for seq in seqs:
            tokens = seq.num_scheduled_tokens - (0 if seq.is_prefill else 1)
            if tokens:
                pending.append((seq.seq_id, tokens))
                total += tokens
        self._pending = pending
        self._pending_total = total
        self.last_batch_requests = (len(pending), len(seqs) - len(pending))

    def commit(self, reported_prefill_tokens: int) -> None:
        """step 成功返回后记账，并与引擎自报的 prefill 总量交叉校验。"""
        if self._pending_total != reported_prefill_tokens:
            mismatch = {
                "probe_total": self._pending_total,
                "engine_total": reported_prefill_tokens,
                "step": self.committed_steps,
            }
            self.mismatches.append(mismatch)
            self._pending, self._pending_total = [], 0
            raise PrefillAccountingError(
                f"逐请求 prefill 总量与引擎自报不一致：探针 {mismatch['probe_total']}，"
                f"引擎 {mismatch['engine_total']}（第 {mismatch['step']} 个已记账 step）"
            )
        for seq_id, tokens in self._pending:
            self.executed_prefill_tokens[seq_id] = self.executed_prefill_tokens.get(seq_id, 0) + tokens
        self.total_prefill_tokens += self._pending_total
        self.committed_steps += 1
        self._pending, self._pending_total = [], 0

    def discard(self) -> None:
        """step 失败：本步已 schedule 的量不算已执行。"""
        self.discarded_steps += 1
        self._pending, self._pending_total = [], 0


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
    num_planned: int = 0
    total_prefill_tokens: int = 0
    prefill_accounting_mismatches: list[dict[str, Any]] = field(default_factory=list)
    discarded_prefill_steps: int = 0
    # `collect_diagnostics=True` 时才有；见 `serving_diagnostics.ServingDiagnostics.data`。
    diagnostics: dict[str, Any] | None = None


def _write_progress(path: str, *, now: float, num_steps: int, planned: int,
                    records: dict[int, dict[str, Any]], sequences: dict[int, Any],
                    sample: dict[str, Any]) -> None:
    """原子写进度快照（先写临时文件再 rename），读者不会看到半截 JSON；写失败不影响测量。"""
    import json
    import os

    snapshot = {
        "elapsed_s": now, "num_steps": num_steps, "planned": planned, "admitted": len(records),
        "completed": sum(r["completed_at_s"] is not None for r in records.values()),
        "output_tokens": sum(r["num_output_tokens"] for r in records.values()),
        "timeline_sample": sample,
        "requests": [[r["request_id"], r["num_output_tokens"], r["completed_at_s"] is not None,
                      r["finish_reason"], int(getattr(sequences.get(seq_id), "num_preemptions", 0))]
                     for seq_id, r in records.items()],
    }
    try:
        tmp = f"{path}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(snapshot, fh)
        os.replace(tmp, path)
    except OSError:
        pass


def run_open_loop_session(
    engine,
    planned: Sequence[PlannedRequest],
    *,
    warmup_duration_s: float,
    measurement_duration_s: float,
    drain_timeout_s: float,
    clock: Callable[[], float] = perf_counter,
    sleep: Callable[[float], None] | None = None,
    progress_path: str | None = None,
    progress_interval_s: float = 60.0,
    stop_path: str | None = None,
    time_limit_s: float | None = None,
    collect_diagnostics: bool = False,
) -> SessionTrace:
    """驱动一次连续的 open-loop 会话：traffic warmup → measurement → drain。

    `progress_path` 非空时每 `progress_interval_s` 原子写一次进度快照（已完成数、累计
    token、最新 timeline 样本与逐请求当前输出长度），供长会话中途观察；结果仍以最终
    SessionTrace 为准。`stop_path` 指向的文件出现、或会话时长超过 `time_limit_s` 时，
    按 drain 到时收尾：未完成请求标 `timed_out`，结果照常返回，不丢已完成部分。

    TTFT 的起点是**计划到达时刻**，不是实际 `add_request` 时刻：驱动线程与
    `engine.step()` 在同一线程里，落在某一步执行期间的到达只能等该步结束才被
    接纳，这段入场排队属于被测系统，必须留在 TTFT 里（`admitted_at_s` 单独记录
    这段延迟，便于事后区分"只是在等 step 边界"与"驱动线程本身跟不上"）。

    阶段边界只由计划到达表与两个持续时长推出：`elapsed < warmup_duration_s` 为
    warmup，`< warmup_duration_s + measurement_duration_s` 为 measurement，此后为
    drain。drain 阶段停止一切新到达，只推进已入场请求直到全部完成或
    `elapsed` 超过 `measurement_end_s + drain_timeout_s`；超时后仍未完成的请求
    保留在结果里并标记 `timed_out=True`，不予丢弃。

    `collect_diagnostics=True` 时额外在 `SessionTrace.diagnostics` 返回逐步 host 开销、GC、
    进度写盘与抢占恢复观测；它只读取，不改变 records、timeline 与调度，默认关闭。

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
    last_progress_s = float("-inf")
    stopped_early = False

    start = clock()
    records: dict[int, dict[str, Any]] = {}
    # 持有 Sequence 以便会话结束后读逐请求抢占次数；引擎完成后不再改写这些对象。
    sequences: dict[int, Any] = {}
    order: list[int] = []
    timeline: list[dict[str, Any]] = []
    pending = 0
    num_steps = 0
    completed_cumulative = 0
    output_tokens_cumulative = 0

    with ExitStack() as stack:
      accountant = stack.enter_context(PrefillAccountant(engine))
      diagnostics = None
      if collect_diagnostics:
          diagnostics = stack.enter_context(
              ServingDiagnostics(engine, clock=clock, start=start, records=records))
          sleep = diagnostics.timed_sleep(sleep)
      while True:
          elapsed = clock() - start
          while pending < len(planned) and planned[pending].planned_arrival_s <= elapsed:
              req = planned[pending]
              engine.add_request(req.prompt, req.sampling_params)
              sequence = engine.scheduler.waiting[-1]
              seq_id = sequence.seq_id
              sequences[seq_id] = sequence
              phase = _phase_for_arrival(req.planned_arrival_s, warmup_duration_s=warmup_duration_s)
              records[seq_id] = _new_record(req, phase=phase, admitted_at_s=elapsed)
              order.append(seq_id)
              pending += 1

          all_admitted = pending >= len(planned)
          in_drain = all_admitted and elapsed >= measurement_end_s
          finished = engine.is_finished()

          if in_drain and (finished or elapsed > drain_deadline_s):
              break
          # 人工收尾或时限到：与 drain 超时同样处理，未完成请求在循环后统一标 timed_out。
          if (time_limit_s is not None and elapsed > time_limit_s) or (
                  stop_path is not None and os.path.exists(stop_path)):
              stopped_early = True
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
          try:
              outputs, prefill_tokens, _decode_tokens = engine.step()
          except BaseException:
              # 失败步已经 schedule 过，但没有真正执行完：本步的量一律不记账。
              accountant.discard()
              raise
          step_ended = clock() if diagnostics is not None else 0.0
          accountant.commit(prefill_tokens)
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
          timeline_started = clock() if diagnostics is not None else 0.0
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
          if diagnostics is not None:
              diagnostics.observe_outputs(outputs, now=now)
              prefill_requests, decode_requests = accountant.last_batch_requests
              diagnostics.record_step(
                  step_started=step_started, step_ended=step_ended, timeline_s=clock() - timeline_started,
                  prefill_tokens=prefill_tokens, prefill_requests=prefill_requests,
                  decode_requests=decode_requests, delivered_tokens=delivered_tokens)
          if progress_path and now - last_progress_s >= progress_interval_s:
              last_progress_s = now
              progress_started = clock() if diagnostics is not None else 0.0
              _write_progress(progress_path, now=now, num_steps=num_steps, planned=len(planned),
                              records=records, sequences=sequences, sample=timeline[-1])
              if diagnostics is not None:
                  diagnostics.record_progress_write(started=progress_started, ended=clock())

    for seq_id, record in records.items():
        if record["completed_at_s"] is None:
            record["timed_out"] = True
        record["executed_prefill_tokens"] = accountant.executed_prefill_tokens.get(seq_id, 0)
        # 反应式与提前换出都经 Scheduler._count_preemption 计数；桩引擎没有该字段时记 0。
        record["num_preemptions"] = int(getattr(sequences[seq_id], "num_preemptions", 0))

    if stopped_early:
        # 提前收尾时还没入场的计划请求照样进结果（未入场、超时），分母不能因收尾变小。
        # 它们没有引擎 seq_id，用负数键避免与真实 seq_id 冲突。
        for req in planned[pending:]:
            key = -(req.request_id + 1)
            phase = _phase_for_arrival(req.planned_arrival_s, warmup_duration_s=warmup_duration_s)
            records[key] = {**_new_record(req, phase=phase, admitted_at_s=None), "timed_out": True}
            order.append(key)
    if len(records) != len(planned):
        # 计划到达的请求必须全部出现在 records 里，否则分母会悄悄变小。
        raise PrefillAccountingError(
            f"计划 {len(planned)} 条请求，只记录了 {len(records)} 条；"
            "缺失的请求不能从 cohort 分母里消失"
        )

    return SessionTrace(
        records=[records[seq_id] for seq_id in order],
        timeline=timeline,
        warmup_duration_s=warmup_duration_s,
        measurement_duration_s=measurement_duration_s,
        drain_timeout_s=drain_timeout_s,
        wall_s=clock() - start,
        num_steps=num_steps,
        num_planned=len(planned),
        total_prefill_tokens=accountant.total_prefill_tokens,
        prefill_accounting_mismatches=list(accountant.mismatches),
        discarded_prefill_steps=accountant.discarded_steps,
        diagnostics=diagnostics.data if diagnostics is not None else None,
    )
