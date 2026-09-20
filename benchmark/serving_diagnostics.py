"""open-loop serving 会话的可选诊断：只观测，不改调度，不改交付口径。

用途是把长会话里的"交付停顿"归因到可区分的来源：引擎步内（含步内 GC）、步间 host 开销
（timeline 快照、进度写盘、准入、空闲等待）、连续无 token 的 prefill 步，以及抢占后的恢复
路径。无法归因的停顿保持"未解释"，不在这里硬塞进某一类。

约束：
    - 默认关闭，由 `run_open_loop_session(collect_diagnostics=True)` 打开；
    - 不加 CUDA 同步，不逐步同步写盘：所有数据先留在内存，会话结束随 `SessionTrace` 返回；
    - 抢占探针只包 `Scheduler.preempt_recompute` / `preempt_hybrid_swap` 的调用并原样转发，
      退出上下文（含异常）时恢复，不改任何生产逻辑。
"""

from __future__ import annotations

import gc
from collections.abc import Callable
from time import monotonic
from typing import Any, Self

_SWAP_MILESTONES = (
    ("swap_out_started_at", "swap_out_started_at_s"),
    ("swap_out_ready_at", "swap_out_ready_at_s"),
    ("restore_started_at", "restore_started_at_s"),
    ("restore_ready_at", "restore_ready_at_s"),
)


class ServingDiagnostics:
    """上下文管理器：注册 GC 回调与抢占探针，累积 `data`。

    Args:
        engine: 满足 `serving_runner` 引擎契约的引擎（或桩）；抢占探针读
            `engine.scheduler`，换出里程碑读 `engine.worker.resources.hybrid_swap_manager`，
            两者缺失时对应诊断留空。
        clock: 与会话同一个计时函数；所有时刻都换算成相对 `start` 的会话秒。
        start: 会话起点（`clock()` 读数）。
        records: 会话的逐请求记录，键为 `seq_id`，用来把抢占事件映射回 `request_id`。
        transfer_clock: swap manager 写里程碑所用的时钟（真实实现是 `time.monotonic`），
            与会话 `clock` 不一定同源，所以每次读取时用两个时钟的当前读数换算偏移。
    """

    def __init__(
        self,
        engine,
        *,
        clock: Callable[[], float],
        start: float,
        records: dict[int, dict[str, Any]],
        transfer_clock: Callable[[], float] = monotonic,
    ):
        self._engine = engine
        self._clock = clock
        self._start = start
        self._records = records
        self._transfer_clock = transfer_clock
        self._hooked: list[tuple[str, bool, Any]] = []
        self._gc_started: float | None = None
        self._gc_callback: Callable[[str, dict], None] | None = None
        self._idle_sleep_s = 0.0
        self._previous_step_end_s: float | None = None
        self._latest_event: dict[int, dict[str, Any]] = {}
        self._open_events: list[dict[str, Any]] = []
        self.data: dict[str, Any] = {
            "steps": [],
            "progress_writes": [],
            "gc_events": [],
            "preemptions": [],
            "preemption_hooks": [],
        }

    # --- 生命周期 ---------------------------------------------------------------

    def __enter__(self) -> Self:
        self._gc_callback = self._on_gc
        gc.callbacks.append(self._gc_callback)
        scheduler = getattr(self._engine, "scheduler", None)
        if scheduler is not None:
            self._hook(scheduler, "preempt_recompute", "recompute")
            self._hook(scheduler, "preempt_hybrid_swap", "hybrid_swap")
        return self

    def __exit__(self, *exc) -> None:
        try:
            self._refresh_milestones()
        finally:
            if self._gc_callback in gc.callbacks:
                gc.callbacks.remove(self._gc_callback)
            scheduler = getattr(self._engine, "scheduler", None)
            for name, was_instance_attr, original in reversed(self._hooked):
                if was_instance_attr:
                    setattr(scheduler, name, original)
                else:
                    # 原本是类方法：删掉实例属性即回到原绑定，不留下 wrapper。
                    delattr(scheduler, name)
            self._hooked.clear()

    # --- GC ---------------------------------------------------------------------

    def _on_gc(self, phase: str, info: dict) -> None:
        # GC 可能发生在 `engine.step()` 内部，所以按事件独立记录，不挂在 host gap 上。
        if phase == "start":
            self._gc_started = self._clock()
            return
        if self._gc_started is None:
            return
        ended = self._clock()
        self.data["gc_events"].append({
            "at_s": self._gc_started - self._start,
            "duration_s": ended - self._gc_started,
            "generation": info.get("generation"),
            "collected": info.get("collected"),
            "uncollectable": info.get("uncollectable"),
        })
        self._gc_started = None

    # --- 抢占探针 -----------------------------------------------------------------

    def _hook(self, scheduler, name: str, recovery: str) -> None:
        original = getattr(scheduler, name, None)
        if original is None:
            return
        was_instance_attr = name in vars(scheduler)

        def probe(seq, *args, _original=original, **kwargs):
            before = len(self.data["preemptions"])
            cached = getattr(seq, "num_cached_tokens", None)
            result = _original(seq, *args, **kwargs)
            # 换出路径会返回 False（预检容量不足，请求原样留下）：那不是抢占。
            # 换出溢出时内部会回落到 `preempt_recompute`，事件已由内层探针记下，不重复记。
            if result is not False and len(self.data["preemptions"]) == before:
                self._record_preemption(seq, recovery, cached, proactive=bool(args and args[0] or kwargs.get("proactive")))
            return result

        setattr(scheduler, name, probe)
        self._hooked.append((name, was_instance_attr, original))
        self.data["preemption_hooks"].append(name)

    def _record_preemption(self, seq, recovery: str, cached_tokens, *, proactive: bool) -> None:
        now = self._clock() - self._start
        seq_id = seq.seq_id
        record = self._records.get(seq_id)
        previous = self._latest_event.get(seq_id)
        if previous is not None and previous["first_token_at_s"] is None and previous["superseded_at_s"] is None:
            previous["superseded_at_s"] = now
        event = {
            "request_id": record["request_id"] if record else None,
            "seq_id": seq_id,
            "recovery": recovery,
            "proactive": proactive if recovery == "hybrid_swap" else None,
            "swap_generation": getattr(seq, "swap_generation", None) if recovery == "hybrid_swap" else None,
            "num_cached_tokens": cached_tokens,
            "preempted_at_s": now,
            "first_token_at_s": None,
            "superseded_at_s": None,
            **{field: None for _, field in _SWAP_MILESTONES},
        }
        self.data["preemptions"].append(event)
        self._latest_event[seq_id] = event
        if recovery == "hybrid_swap":
            self._open_events.append(event)

    def _swap_manager(self):
        worker = getattr(self._engine, "worker", None)
        resources = getattr(worker, "resources", None)
        return getattr(resources, "hybrid_swap_manager", None)

    def _refresh_milestones(self) -> None:
        """从 swap manager 的传输记录读里程碑；记录已释放时保留最后一次读到的值。"""
        manager = self._swap_manager()
        if manager is None or not self._open_events:
            return
        session_now = self._clock() - self._start
        transfer_now = self._transfer_clock()
        remaining = []
        for event in self._open_events:
            try:
                transfer = manager._record(event["seq_id"], event["swap_generation"])
            except RuntimeError:
                continue
            for source, field in _SWAP_MILESTONES:
                stamp = getattr(transfer, source, None)
                if stamp is not None and event[field] is None:
                    event[field] = session_now - (transfer_now - stamp)
            if event["restore_ready_at_s"] is None:
                remaining.append(event)
        self._open_events = remaining

    # --- 逐步观测 -----------------------------------------------------------------

    def timed_sleep(self, sleep: Callable[[float], None]) -> Callable[[float], None]:
        """包一层空闲等待，把刻意的 sleep 与真正的 host 停顿区分开。"""

        def timed(seconds: float) -> None:
            started = self._clock()
            try:
                sleep(seconds)
            finally:
                self._idle_sleep_s += self._clock() - started

        return timed

    def observe_outputs(self, outputs, *, now: float) -> None:
        """每步结束后调用：刷新换出里程碑，并把首个 token 记到该请求最近一次抢占上。"""
        self._refresh_milestones()
        for seq_id, delta, _finish in outputs:
            if not delta:
                continue
            event = self._latest_event.get(seq_id)
            if event is not None and event["first_token_at_s"] is None and event["superseded_at_s"] is None:
                event["first_token_at_s"] = now

    def record_step(
        self,
        *,
        step_started: float,
        step_ended: float,
        timeline_s: float,
        prefill_tokens: int,
        prefill_requests: int,
        decode_requests: int,
        delivered_tokens: int,
    ) -> None:
        """记一步。`host_gap_s` 是上一步引擎返回到本步开始之间的全部 host 时间，
        含 timeline 快照、进度写盘、准入与 `idle_sleep_s`（刻意等待，单列）。"""
        started_s = step_started - self._start
        ended_s = step_ended - self._start
        gap = None if self._previous_step_end_s is None else started_s - self._previous_step_end_s
        self.data["steps"].append({
            "step_start_s": started_s,
            "step_end_s": ended_s,
            "engine_step_s": step_ended - step_started,
            "host_gap_s": gap,
            "idle_sleep_s": self._idle_sleep_s,
            "timeline_s": timeline_s,
            "prefill_tokens": prefill_tokens,
            "prefill_requests": prefill_requests,
            "decode_requests": decode_requests,
            "delivered_tokens": delivered_tokens,
        })
        self._idle_sleep_s = 0.0
        self._previous_step_end_s = ended_s

    def record_progress_write(self, *, started: float, ended: float) -> None:
        self.data["progress_writes"].append({"at_s": started - self._start, "duration_s": ended - started})
