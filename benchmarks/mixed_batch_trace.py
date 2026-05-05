"""Mixed-batch 在线公平性 trace：持续 decode 流 + 中途注入长 prompt，扫 token budget。

现有调度测试只证明「decode 优先」和「不饿死」这两条性质成立，读不出**代价有多大**：
一条 16K prompt 挤进正在解码的批次时，在跑的请求会被推迟多久、推迟集中在几步、
换回来多少吞吐。本模块补的就是这条在线曲线。

工作负载（`build_workload`）：
    背景流   —— `concurrency` 条短 prompt 请求在第 0 步同时提交，之后每
                `arrival_period_steps` 步补一条，直到累计 `total_requests` 条。
                背景流负责让 decode 一直有活干，也提供 request/s 的分母。
    注入     —— 2K / 8K / 16K 长 prompt 在指定步号插队，触发 chunked prefill。

三个口径上的刻意选择（都不是显然的）：

1. **注入时机锚在 step 序号而不是墙钟。** 同一份负载在不同 budget 下墙钟长度差几倍，
   按秒注入会让小 budget 的格在背景流刚起步时挨插队、大 budget 的格在背景流快结束时
   才挨插队，扫出来的差异一大半是注入位置不同造成的。按步号锚定，各格注入时背景流
   已产出的 token 数一致，budget 才是唯一变量。
2. **每条请求用独立随机 token。** 复用同一段 prompt 会命中前缀缓存，补进来的请求
   几乎不需要 prefill，插队代价直接消失——那测的是前缀复用，不是公平性。
3. **正式 pass 前先整条 trace 空跑一遍。** W8A8 的 int8 GEMM 按 M autotune，混合批的
   M 谱很宽（每种 chunk 尺寸、每个 decode batch 大小各一个 M），一次约两秒的配置扫描
   整个落在某一个 token 间隔里，会把该步的 ITL 抬高一个数量级。

验收不是找单一最优 budget，而是形成「公平性—吞吐」Pareto 前沿（`pareto_front`），
为默认 budget 提供证据。

运行：
    .venv/bin/python -m benchmarks.mixed_batch_trace --json data/mixed-batch-trace.json
    .venv/bin/python -m benchmarks.mixed_batch_trace --from-json data/mixed-batch-trace.json
    .venv/bin/python -m benchmarks.mixed_batch_trace --budgets 1024,4096 --variants w8a8_int8kv

结论与表格见 `results/mixed-batch-fairness-trace.md`。
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Iterable, Mapping, Sequence

from benchmarks.steploop import SeqRecorder, percentile

# variant → 引擎旋钮。两档共用同一份 W8A8 产物，唯一变量是 KV payload 精度。
KV_VARIANTS: dict[str, dict[str, str]] = {
    "w8a8_fp16kv": {"quantization": "w8a8", "kvcache_dtype": "fp16"},
    "w8a8_int8kv": {"quantization": "w8a8", "kvcache_dtype": "int8"},
}

# 执行模式 → enforce_eager。CUDA graph 只对**纯 decode**步生效：ModelRunner 在
# `is_prefill` 为真时一律走 eager，所以混合批里含 prefill 的那些步两档完全相同，
# 差异只出现在占绝大多数的纯 decode 步上。
EXECUTION_MODES: dict[str, bool] = {"eager": True, "cuda_graph": False}

_REPO_ROOT = Path(__file__).resolve().parent.parent
# 引擎起不来 / KV 池装不下时的失败证据：记进格里，不吞掉也不让整轮扫描崩掉。
_CELL_ERRORS = (RuntimeError, AssertionError, MemoryError, ValueError)


# --- 工作负载 -----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RequestSpec:
    """一条待投放请求。

    Attributes:
        label: 归组键。背景流一律 ``"stream"``，注入按 prompt 长度分组
            （``"inject-16384"``），使每种插队长度可以单独看 TTFT。
        at_step: 在第几个**已执行**的 step 之前投放。见模块 docstring 口径 1。
        prompt_tokens: prompt 长度；实际 token 由 ``prompt_factory`` 现生成。
        output_tokens: 该请求要解码出的 token 数（``ignore_eos`` 下即精确值）。
    """

    label: str
    at_step: int
    prompt_tokens: int
    output_tokens: int


def build_workload(
    stream: Mapping[str, int],
    injections: Sequence[Mapping[str, int]],
) -> tuple[RequestSpec, ...]:
    """由配置片段组装完整请求流，按投放步号升序。

    背景流的前 ``concurrency`` 条同时落在第 0 步（建立稳态并发），其余按
    ``arrival_period_steps`` 等间隔补入。排序是稳定的：同一步上背景流排在注入
    之前，与配置书写顺序无关，保证各格投放顺序完全一致。

    每条注入自带 ``output_tokens``：短输出用来测插队对 TTFT/ITL 的影响，长输出用来
    让长上下文 decode 真的发生（INT8 KV 的容量收益只在那条路径上兑现）。
    """
    concurrency = stream["concurrency"]
    total = stream["total_requests"]
    period = stream["arrival_period_steps"]
    specs = [
        RequestSpec("stream", 0, stream["prompt_tokens"], stream["output_tokens"])
        for _ in range(concurrency)
    ]
    for index in range(total - concurrency):
        specs.append(
            RequestSpec(
                "stream",
                (index + 1) * period,
                stream["prompt_tokens"],
                stream["output_tokens"],
            )
        )
    for injection in injections:
        specs.append(
            RequestSpec(
                f"inject-{injection['prompt_tokens']}",
                injection["at_step"],
                injection["prompt_tokens"],
                injection["output_tokens"],
            )
        )
    return tuple(sorted(specs, key=lambda spec: spec.at_step))


# --- 观测 ---------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StepRecord:
    """一个 step 的批次组成与队列快照。"""

    step_index: int
    end_t: float
    duration_s: float
    waiting_before: int             # schedule 前的队列长度，即本步待接纳的积压
    running_before: int
    num_seqs: int
    num_decode_seqs: int
    num_prefill_seqs: int
    decode_tokens: int
    prefill_tokens: int
    batched_tokens: int             # 本步实际吃掉的 token budget（含 draft）


@dataclass(frozen=True, slots=True)
class RequestRecord:
    """一条请求的延迟与 prefill 分块观测。

    ``intervals_s`` 保留全部原始 token 间隔，跨请求的分位数必须在它上面求：
    先按请求求分位再平均会把「某一条流卡了 400 ms」这一次抹成所有流的平均值，
    而那一次正是公平性结论的全部内容。它只用于进程内汇总，不进结果文件——一次
    trace 上万个间隔落盘只会把事实源撑大，给不出额外结论。
    """

    seq_id: int
    label: str
    prompt_tokens: int
    submit_step: int
    ttft_s: float | None
    intervals_s: tuple[float, ...]
    num_output_tokens: int
    num_prefill_chunks: int         # prompt 被切成几步执行；1 表示未分块
    finish_reason: str | None


@dataclass(slots=True)
class TraceRun:
    """一次完整 trace 的原始观测。汇总由 `summarize_trace` 负责。"""

    requests: list[RequestRecord] = field(default_factory=list)
    steps: list[StepRecord] = field(default_factory=list)
    wall_s: float = 0.0


class _StepProbe:
    """包裹 ``scheduler.schedule``，抓取每步的批次组成、队列长度与 prefill 分块。

    组成只能在 ``schedule`` 返回的那一刻读：``num_scheduled_tokens`` 会在
    ``postprocess`` 里被清零，``is_prefill`` 会在下一步被翻成 False，step 结束后
    再快照读到的是已经擦掉的状态。队列长度则必须在 ``schedule`` **之前**读，那才是
    本步面对的积压；返回后 waiting 已经被搬空一部分。

    prefill 分块数按「该序列被以 prefill 身份调度过几步」计，与调度器实际切块次数
    一一对应，不做长度除法推算（chunk 边界受 decode 抢先占用 budget 影响，
    prompt/budget 的商只是下界）。
    """

    def __init__(self, engine):
        self.scheduler = engine.scheduler
        self.pending: dict[str, int] | None = None
        self.prefill_chunks: dict[int, int] = {}
        self._original: Callable | None = None

    def __enter__(self) -> "_StepProbe":
        self._original = self.scheduler.schedule

        def schedule(_original=self._original):
            waiting_before = len(self.scheduler.waiting)
            running_before = len(self.scheduler.running)
            seqs, is_prefill = _original()
            decode_seqs = [seq for seq in seqs if not seq.is_prefill]
            prefill_seqs = [seq for seq in seqs if seq.is_prefill]
            for seq in prefill_seqs:
                self.prefill_chunks[seq.seq_id] = (
                    self.prefill_chunks.get(seq.seq_id, 0) + 1
                )
            batched = sum(seq.num_scheduled_tokens for seq in seqs)
            drafts = sum(len(seq.draft_tokens) for seq in seqs)
            self.pending = {
                "waiting_before": waiting_before,
                "running_before": running_before,
                "num_seqs": len(seqs),
                "num_decode_seqs": len(decode_seqs),
                "num_prefill_seqs": len(prefill_seqs),
                # 与 LLMEngine.step 同口径：一条 decode 序列记 1 个 decode token，
                # draft 不计入 prefill，否则投机开启时 prefill 量会虚高。
                "decode_tokens": len(decode_seqs),
                "prefill_tokens": batched - drafts - len(decode_seqs),
                "batched_tokens": batched,
            }
            return seqs, is_prefill

        self.scheduler.schedule = schedule
        return self

    def __exit__(self, *exc) -> None:
        if self._original is not None:
            self.scheduler.schedule = self._original

    def take(self) -> dict[str, int]:
        """取走本步快照；未经过 schedule 就取是调用序错误，不静默补零。"""
        if self.pending is None:
            raise RuntimeError("engine.step 没有经过被包裹的 scheduler.schedule")
        snapshot, self.pending = self.pending, None
        return snapshot


def _finalize_request(
    spec: RequestSpec,
    recorder: SeqRecorder,
    submit_step: int,
    num_prefill_chunks: int,
) -> RequestRecord:
    return RequestRecord(
        seq_id=recorder.seq_id,
        label=spec.label,
        prompt_tokens=spec.prompt_tokens,
        submit_step=submit_step,
        ttft_s=recorder.ttft,
        intervals_s=tuple(dt for _, dt, _ in recorder.intervals),
        num_output_tokens=recorder.num_tokens,
        num_prefill_chunks=num_prefill_chunks,
        finish_reason=recorder.finish_reason,
    )


def run_trace(
    engine,
    specs: Sequence[RequestSpec],
    prompt_factory: Callable[[RequestSpec, int], list[int]],
    params_factory: Callable[[RequestSpec], Any],
    *,
    clock: Callable[[], float] = perf_counter,
) -> TraceRun:
    """按 step 锚点投放请求并驱动 step 循环至全部结束。

    Args:
        engine: LLMEngine（或提供 ``add_request`` / ``step`` / ``is_finished`` /
            ``scheduler`` 的桩）。
        specs: 请求流，需已按 ``at_step`` 升序（``build_workload`` 的输出即满足）。
        prompt_factory: ``(spec, 投放序号) -> token id 列表``。序号入参是为了让
            调用方给每条请求造互不相同的 prompt（见模块 docstring 口径 2）。
            每条 spec 只调用一次，且全部在开始计时前完成。
        params_factory: ``spec -> SamplingParams``。
        clock: 计时函数，测试注入假时钟用。

    Returns:
        TraceRun，``requests`` 顺序与 ``specs` 一致。

    引擎跑空但仍有未来到达时，直接把步号推进到下一个到达点，不空转产生假 step：
    调度器对空批次会断言失败，而空转步也不属于被测负载。
    """
    # 全部 prompt 在开表前一次性生成：造一条 16K 的随机 token 序列要几毫秒，留在
    # 循环里就会被算进「注入那一步」的时长和该步所有序列的 ITL，凭空造出一次卡顿。
    prompts = [prompt_factory(spec, index) for index, spec in enumerate(specs)]
    pending = list(enumerate(specs))
    recorders: dict[int, SeqRecorder] = {}
    submitted: list[tuple[RequestSpec, SeqRecorder, int]] = []
    step_index = 0
    steps: list[StepRecord] = []

    start = clock()
    last_t = start
    with _StepProbe(engine) as probe:
        while True:
            while pending and pending[0][1].at_step <= step_index:
                index, spec = pending.pop(0)
                engine.add_request(prompts[index], params_factory(spec))
                submit_t = clock()
                # add_request 不返回 seq_id；waiting 是 FIFO deque，刚加入的必在队尾。
                seq = engine.scheduler.waiting[-1]
                recorder = SeqRecorder(seq.seq_id, submit_t)
                recorders[seq.seq_id] = recorder
                submitted.append((spec, recorder, step_index))
            if engine.is_finished():
                if not pending:
                    break
                step_index = pending[0][1].at_step
                continue
            outputs, _, _ = engine.step()
            now = clock()
            steps.append(
                StepRecord(
                    step_index=step_index,
                    end_t=now,
                    duration_s=now - last_t,
                    **probe.take(),
                )
            )
            last_t = now
            for seq_id, delta, finish in outputs:
                recorder = recorders.get(seq_id)
                if recorder is None:
                    continue
                recorder.observe(now, len(delta))
                if finish is not None:
                    recorder.finish_reason = finish
            step_index += 1

    return TraceRun(
        requests=[
            _finalize_request(
                spec, recorder, submit_step, probe.prefill_chunks.get(recorder.seq_id, 0)
            )
            for spec, recorder, submit_step in submitted
        ],
        steps=steps,
        wall_s=clock() - start,
    )


# --- 汇总 ---------------------------------------------------------------------


def _latency_block(records: Iterable[RequestRecord]) -> dict[str, Any]:
    """一组请求的 TTFT 汇总。样本单位是请求，故直接在 TTFT 序列上求分位。"""
    records = list(records)
    ttfts = [r.ttft_s for r in records if r.ttft_s is not None]
    return {
        "count": len(records),
        "ttft_mean_s": sum(ttfts) / len(ttfts) if ttfts else None,
        "ttft_p50_s": percentile(ttfts, 50),
        "ttft_p95_s": percentile(ttfts, 95),
        "ttft_p99_s": percentile(ttfts, 99),
        "ttft_max_s": max(ttfts) if ttfts else None,
        "output_tokens": sum(r.num_output_tokens for r in records),
        "max_prefill_chunks": max((r.num_prefill_chunks for r in records), default=0),
    }


def _interval_block(intervals: list[float]) -> dict[str, Any]:
    """一组 token 间隔的 ITL 汇总。

    入参必须是**全体原始间隔**，不能是每条请求的间隔均值：客户端感受到的是自己那条流
    上的某一次卡顿，先按请求取均值会把最坏的那次摊平到几十个正常间隔里。
    """
    return {
        "itl_mean_s": sum(intervals) / len(intervals) if intervals else None,
        "itl_p50_s": percentile(intervals, 50),
        "itl_p95_s": percentile(intervals, 95),
        "itl_p99_s": percentile(intervals, 99),
        "itl_max_s": max(intervals) if intervals else None,
        "itl_samples": len(intervals),
    }


def prefill_cost_profile(steps: Sequence[StepRecord]) -> dict[str, Any]:
    """把每步耗时拆成「纯 decode 基线」与「prefill 成本」两种口径。

    回答的是：同样多的 prefill token，攒成更少更大的块之后，单位 token 是变贵还是
    变便宜。给两个口径，因为它们的可靠性不同：

    - ``gross_us_per_prefill_token``：含 prefill 的步时长 ÷ 该步的 prefill token 数。
      不做任何扣减，因此不依赖假设，跨场景都能比。代价是把同批 decode 行的成本也算了
      进去，绝对值偏高。**回答块大小趋势时以它为准。**
    - ``marginal_us_per_prefill_token``：再扣掉纯 decode 步的平均时长。数值更接近
      prefill 的净成本，但**前提是每步的 decode 行数与单行成本大致恒定**。短输出
      负载（并发稳定在 8~9）满足；长上下文负载里，长序列的 decode 步远贵于背景流，
      基线被抬高后扣减会得出负数——那说明前提不成立，此时返回 None 而不是报一个
      负成本。判断依据一并给出：``decode_only_steps`` 与 ``running_mean_per_step``。

    没有纯 decode 步（全 prefill 的退化负载）时同样不猜基线。
    """
    decode_only = [s for s in steps if s.num_prefill_seqs == 0]
    with_prefill = [s for s in steps if s.num_prefill_seqs > 0]
    baseline = (
        sum(s.duration_s for s in decode_only) / len(decode_only)
        if decode_only
        else None
    )
    prefill_tokens = sum(s.prefill_tokens for s in with_prefill)
    prefill_seconds = sum(s.duration_s for s in with_prefill)
    gross_us = prefill_seconds * 1e6 / prefill_tokens if prefill_tokens else None
    marginal_us = None
    if baseline is not None and prefill_tokens > 0:
        marginal_s = prefill_seconds - len(with_prefill) * baseline
        # 非正的边际成本不是「prefill 免费」，是基线假设失效。宁可留空。
        if marginal_s > 0:
            marginal_us = marginal_s * 1e6 / prefill_tokens
    return {
        "gross_us_per_prefill_token": gross_us,
        "decode_only_steps": len(decode_only),
        "decode_only_step_ms_mean": baseline * 1000 if baseline is not None else None,
        "prefill_steps": len(with_prefill),
        "prefill_step_ms_mean": (
            prefill_seconds / len(with_prefill) * 1000 if with_prefill else None
        ),
        "prefill_tokens_in_prefill_steps": prefill_tokens,
        "prefill_chunk_tokens_mean": (
            prefill_tokens / len(with_prefill) if with_prefill else None
        ),
        "marginal_us_per_prefill_token": marginal_us,
    }


def max_decode_gap(steps: Sequence[StepRecord]) -> tuple[int, float]:
    """最长的「一个 decode token 都没产出」连续步段，返回 (步数, 墙钟秒)。

    与 ITL 互补：ITL 只在有请求在解码时才有样本，而背景流全部被长 prompt 的 prefill
    挤出批次时，谁都不产 token，这段真空在 ITL 上只体现为某一条流的一个大间隔，
    在这里体现为连续步数——两者一起才说得清停顿是「一次大跳」还是「多步真空」。
    """
    best_steps = best_seconds = 0
    run_steps = 0
    run_seconds = 0.0
    for step in steps:
        if step.decode_tokens == 0:
            run_steps += 1
            run_seconds += step.duration_s
            if run_steps > best_steps:
                best_steps, best_seconds = run_steps, run_seconds
        else:
            run_steps, run_seconds = 0, 0.0
    return best_steps, best_seconds


def summarize_trace(run: TraceRun, *, budget: int) -> dict[str, Any]:
    """把一次 trace 压成一行可落盘的格。

    Args:
        run: `run_trace` 的输出。
        budget: 本格的 ``max_num_batched_tokens``，用于算 budget 利用率。
    """
    steps = run.steps
    requests = run.requests
    intervals = [dt for record in requests for dt in record.intervals_s]
    finished = [r for r in requests if r.finish_reason is not None]
    output_tokens = sum(r.num_output_tokens for r in requests)
    batched = [s.batched_tokens for s in steps]
    gap_steps, gap_seconds = max_decode_gap(steps)
    prompt_tokens_total = sum(r.prompt_tokens for r in requests)
    prefill_tokens_total = sum(s.prefill_tokens for s in steps)

    labels = sorted({r.label for r in requests})
    by_label = {}
    for label in labels:
        group = [r for r in requests if r.label == label]
        block = _latency_block(group)
        block.update(
            _interval_block([dt for record in group for dt in record.intervals_s])
        )
        by_label[label] = block

    return {
        "budget": budget,
        "num_steps": len(steps),
        "wall_s": run.wall_s,
        "num_requests": len(requests),
        "finished_requests": len(finished),
        "output_tokens": output_tokens,
        # 分母是整段墙钟（含所有 prefill），与既有矩阵口径一致。
        "output_tok_s": output_tokens / run.wall_s if run.wall_s > 0 else None,
        "request_s": len(finished) / run.wall_s if run.wall_s > 0 else None,
        **_interval_block(intervals),
        "max_decode_gap_steps": gap_steps,
        "max_decode_gap_s": gap_seconds,
        "waiting_max": max((s.waiting_before for s in steps), default=0),
        "waiting_mean_per_step": (
            sum(s.waiting_before for s in steps) / len(steps) if steps else None
        ),
        "running_max": max((s.running_before for s in steps), default=0),
        "running_mean_per_step": (
            sum(s.running_before for s in steps) / len(steps) if steps else None
        ),
        "batched_tokens_mean": sum(batched) / len(batched) if batched else None,
        "batched_tokens_p95": percentile(batched, 95),
        "batched_tokens_max": max(batched, default=0),
        "budget_utilization_mean": (
            sum(batched) / (len(batched) * budget) if batched and budget else None
        ),
        **prefill_cost_profile(steps),
        "max_prefill_chunks": max((r.num_prefill_chunks for r in requests), default=0),
        "prompt_tokens_total": prompt_tokens_total,
        "prefill_tokens_total": prefill_tokens_total,
        # 实际执行的 prefill / 提交的 prompt。**这一格是本基准的自检**：它显著小于 1
        # 就说明 prompt 命中了前缀缓存，插队代价被缓存吃掉了，该格的公平性结论无效。
        # 曾经就因为 warmup pass 与正式 pass 用同一批 prompt 而整轮掉到 0.35。
        "prefill_coverage": (
            prefill_tokens_total / prompt_tokens_total if prompt_tokens_total else None
        ),
        "by_label": by_label,
    }


def pareto_front(
    rows: Sequence[Mapping[str, Any]],
    *,
    fairness_key: str = "itl_p99_s",
    throughput_key: str = "output_tok_s",
) -> list[dict[str, Any]]:
    """公平性—吞吐 Pareto 前沿：公平性指标越小越好、吞吐越大越好。

    支配定义为「两项都不差且至少一项严格更好」。完全重合的两格互不支配、一并保留——
    去重会掩盖「两个不同 budget 落到同一点」这一有信息量的事实。失败格与缺指标的格
    不参与，避免把没跑出来的配置当成前沿点。

    Returns:
        非支配格，按吞吐升序（可直接画曲线）。
    """
    usable = [
        dict(row)
        for row in rows
        if row.get("status") == "ok"
        and row.get(fairness_key) is not None
        and row.get(throughput_key) is not None
    ]
    front = []
    for row in usable:
        dominated = any(
            other[fairness_key] <= row[fairness_key]
            and other[throughput_key] >= row[throughput_key]
            and (
                other[fairness_key] < row[fairness_key]
                or other[throughput_key] > row[throughput_key]
            )
            for other in usable
            if other is not row
        )
        if not dominated:
            front.append(row)
    return sorted(front, key=lambda row: row[throughput_key])


def median_over_repeats(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """把同 (variant, execution_mode, budget) 的多次重复压成一行，逐指标取中位数。

    只对数值型标量取中位数；``by_label`` 等嵌套块保留重复次数最靠中间的那一次原样，
    不做逐字段合成——合成出来的块不对应任何一次真实运行。失败格不参与中位数，
    但只要有任一次失败就把 ``status`` 标成该失败，避免用成功的那几次掩盖不稳定。
    """
    grouped: dict[tuple[str, str, int], list[Mapping[str, Any]]] = {}
    for row in rows:
        key = (row["variant"], row.get("execution_mode", "eager"), row["budget"])
        grouped.setdefault(key, []).append(row)

    merged = []
    for (variant, mode, budget), group in grouped.items():
        failures = [row for row in group if row.get("status") != "ok"]
        ok = [row for row in group if row.get("status") == "ok"]
        identity = {"variant": variant, "execution_mode": mode, "budget": budget}
        if not ok:
            # 失败行也要补齐分组身份：老结果文件可能没有 execution_mode 字段，
            # 缺了它后面按身份排序会直接 KeyError，把失败格变成崩溃。
            merged.append({**failures[0], **identity, "repeats": len(group)})
            continue
        base = dict(sorted(ok, key=lambda row: row.get("output_tok_s") or 0.0)[len(ok) // 2])
        for key, value in base.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            samples = [
                row[key] for row in ok
                if isinstance(row.get(key), (int, float))
                and not isinstance(row.get(key), bool)
            ]
            if len(samples) == len(ok):
                base[key] = statistics.median(samples)
        base.update({**identity, "repeats": len(group)})
        # 中位数行不对应某一次重复，留着 repeat_index 只会被误读成"第几次跑的"
        base.pop("repeat_index", None)
        if failures:
            base["status"] = failures[0]["status"]
        merged.append(base)
    return sorted(
        merged,
        key=lambda row: (row["variant"], row["execution_mode"], row["budget"]),
    )


# --- 子进程 op ----------------------------------------------------------------


def op_mixed_batch_trace(req) -> dict:
    """子进程：一格一引擎，跑 warmup pass + repeats 次正式 trace。"""
    from random import Random

    import torch

    from myvllm import LLM, SamplingParams

    cfg = req.config
    budget = cfg["budget"]
    variant = cfg["variant"]
    execution_mode = cfg["execution_mode"]
    seed = cfg["seed"]
    specs = tuple(RequestSpec(**spec) for spec in cfg["specs"])
    max_prompt = max(spec.prompt_tokens for spec in specs)
    max_output = max(spec.output_tokens for spec in specs)
    base = {"variant": variant, "execution_mode": execution_mode, "budget": budget}
    errors = (torch.cuda.OutOfMemoryError,) + _CELL_ERRORS

    def params_factory(spec: RequestSpec):
        # ignore_eos：输出长度必须精确可控，否则各格的 decode 负载不等长，
        # 吞吐差异里会混进「这一格恰好早停」。
        return SamplingParams(
            temperature=0.0, ignore_eos=True, max_tokens=spec.output_tokens
        )

    def make_prompt_factory(pass_index: int) -> Callable[[RequestSpec, int], list[int]]:
        """每个 pass 一套全新的 prompt，同 pass 内每条请求再各自独立。

        pass 维度这一层不能省：warmup pass 跑完后它那批 prompt 的块留在前缀缓存里，
        正式 pass 若用同一批 prompt 会几乎全命中，prefill 被跳过、插队代价消失，
        测出来的是前缀复用而不是公平性（实测 prefill_coverage 掉到 0.35）。
        index 维度那一层则是为了让同一 pass 内的请求互不共享前缀。

        pass_index 与 budget/variant 无关，故各格同一 pass 的 prompt 完全一致，
        budget 仍是唯一变量。
        """

        def prompt_factory(spec: RequestSpec, index: int) -> list[int]:
            rng = Random((seed * 1_000_003 + pass_index) * 1_000_003 + index)
            return [rng.randrange(0, 10000) for _ in range(spec.prompt_tokens)]

        return prompt_factory

    try:
        llm = LLM(
            req.model_path,
            enforce_eager=EXECUTION_MODES[execution_mode],
            tensor_parallel_size=1,
            quantization=req.quantization,
            kvcache_dtype=req.kvcache_dtype,
            gpu_memory_utilization=cfg.get("gpu_memory_utilization", 0.9),
            max_model_len=max_prompt + max_output + 64,
            max_num_batched_tokens=budget,
            max_num_seqs=cfg["max_num_seqs"],
            kvcache_block_size=cfg["kvcache_block_size"],
        )
    except errors as e:
        return {"cells": [{**base, "repeat_index": 0, "status": f"engine_failed:{e!r}"[:300]}]}

    cells = []
    try:
        for pass_index in range(cfg["warmup_runs"] + cfg["repeats"]):
            is_warmup = pass_index < cfg["warmup_runs"]
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            run = run_trace(
                llm, specs, make_prompt_factory(pass_index), params_factory
            )
            torch.cuda.synchronize()
            if is_warmup:
                continue
            cell = summarize_trace(run, budget=budget)
            cell.update(
                base,
                repeat_index=pass_index - cfg["warmup_runs"],
                status="ok",
                peak_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 3),
                num_kvcache_blocks=llm.config.num_kvcache_blocks,
            )
            # CUDA graph 档只在纯 decode 步生效，把「是否真的捕获了图」记进结果，
            # 免得某天 runner 的 fallback 条件变了，两档静默变成同一档。
            cell["cuda_graph_captured"] = bool(getattr(llm.model_runner, "graphs", None))
            cells.append(cell)
    except errors as e:
        # 最常见的失败是 KV 池装不下「最长注入 prompt + 当时在跑的背景流」，此时
        # 调度器的 `assert scheduled_seqs` 只抛一个空 AssertionError，事后完全看不出
        # 是显存不够还是逻辑错。把池的规模与剩余量一并记下，失败格才是可诊断的证据。
        manager = llm.scheduler.block_manager
        cells.append(
            {
                **base,
                "repeat_index": len(cells),
                "status": (
                    f"trace_failed:{e!r} "
                    f"(kv_blocks={llm.config.num_kvcache_blocks}, "
                    f"free_blocks={len(manager.free_block_ids)}, "
                    f"max_prompt_blocks={-(-max_prompt // cfg['kvcache_block_size'])})"
                )[:300],
            }
        )
    return {"cells": cells}


# --- 驱动 ---------------------------------------------------------------------


# `myvllm/engine/model_runner.py` 的 dist_url 默认端口。引擎侧写死，这里只能跟着写，
# 改那边要同步改这里。
ENGINE_DIST_PORT = 2333

# 上一格 worker 刚退出、socket 还没落地时，下一格起引擎会撞 EADDRINUSE。这是「每格
# 单起子进程」的副作用而非被测配置的性质，记成失败格会白丢一整格数据，故退避重试。
# 注意重试救不了另一个 benchmark 正在长期占用该端口的情况——那由 `assert_port_free`
# 在开跑前拦下，不靠这里的重试硬扛。
_TRANSIENT_BIND_ERRORS = ("EADDRINUSE", "address already in use")
_BIND_RETRY_DELAY_S = 20.0
_MAX_CELL_ATTEMPTS = 5


def assert_port_free(port: int = ENGINE_DIST_PORT) -> None:
    """开跑前确认没有别的引擎占着分布式端口，占了就立刻退出。

    引擎的 dist_url 端口写死，同一台机器上两个 benchmark 无法并存：后者不但起不来
    引擎，还会和前者抢显存，把 KV 池压小、把时延测大。这种污染事后从数字上极难看出，
    所以宁可开跑前直接拒绝，也不要跑满一小时再发现整批数据不可信。
    """
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(1.0)
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            raise SystemExit(
                f"端口 {port} 已被占用：本机已有引擎在跑（多半是另一个 benchmark）。"
                f"\n同时跑会争抢显存并压小 KV 池，测出来的时延不可信。"
                f"\n请等它结束后重跑；确认无关进程可用 `ss -tlnp | grep {port}` 排查。"
            )


def _is_transient_bind_failure(cells: Sequence[Mapping[str, Any]]) -> bool:
    return any(
        marker in str(cell.get("status", ""))
        for cell in cells
        for marker in _TRANSIENT_BIND_ERRORS
    )


def _run_cell(req, cell_id: str, droot: str, identity: Mapping[str, Any]) -> list[dict]:
    """跑一格，端口未释放时退避重试；返回该格的全部重复行。"""
    import time

    from benchmarks.subprocess_quant import run_worker

    for attempt in range(1, _MAX_CELL_ATTEMPTS + 1):
        try:
            cells = run_worker(req, os.path.join(droot, f"{cell_id}-try{attempt}"))[
                "cells"
            ]
        except RuntimeError as e:
            cells = [
                {**identity, "repeat_index": 0, "status": f"worker_failed:{e}"[:300]}
            ]
        if attempt == _MAX_CELL_ATTEMPTS or not _is_transient_bind_failure(cells):
            return cells
        print(
            f"# {cell_id}: 端口未释放，{_BIND_RETRY_DELAY_S}s 后重试（第 {attempt} 次）",
            flush=True,
        )
        time.sleep(_BIND_RETRY_DELAY_S)
    return cells


def completed_cells(rows: Sequence[Mapping[str, Any]]) -> set[tuple[str, str, int]]:
    """已经跑成功的格身份集合。失败格不算完成——重跑时要再试一次。"""
    return {
        (row["variant"], row.get("execution_mode", "eager"), row["budget"])
        for row in rows
        if row.get("status") == "ok"
    }


def _cell_rows(
    config, budgets, variants, modes, model, droot, checkpoint: Path | None = None,
    done_rows: Sequence[Mapping[str, Any]] = (),
) -> list[dict]:
    """跑满整个矩阵。每跑完一格就把已有行原子重写到 ``checkpoint``。

    整轮扫描要一小时量级，而结果只在最后落盘意味着中途任何中断（会话重启、
    OOM、断电）都会把已经付出的 GPU 时间全部作废。逐格落盘让中断至少留下可用的
    部分数据，配合 ``--resume`` 还能接着跑；单写者 + 原子 rename，不存在交错。
    """
    from benchmarks.subprocess_quant import WorkerRequest

    specs = build_workload(config.decode_stream, config.injections)
    spec_payload = [
        {
            "label": spec.label,
            "at_step": spec.at_step,
            "prompt_tokens": spec.prompt_tokens,
            "output_tokens": spec.output_tokens,
        }
        for spec in specs
    ]
    rows = list(done_rows)
    already = completed_cells(rows)
    for variant in variants:
        knobs = KV_VARIANTS[variant]
        for mode in modes:
            for budget in budgets:
                identity = {
                    "variant": variant,
                    "execution_mode": mode,
                    "budget": budget,
                }
                cell_id = f"{variant}-{mode}-{budget}"
                if (variant, mode, budget) in already:
                    print(f"# {cell_id}: 已有成功结果，跳过（--resume）", flush=True)
                    continue
                req = WorkerRequest(
                    "mixed_batch_trace",
                    model,
                    knobs["quantization"],
                    {
                        **identity,
                        "seed": config.seed,
                        "max_num_seqs": config.max_num_seqs,
                        "kvcache_block_size": config.kvcache_block_size,
                        "warmup_runs": config.warmup_runs,
                        "repeats": config.repeats,
                        "gpu_memory_utilization": config.gpu_memory_utilization,
                        "specs": spec_payload,
                    },
                    kvcache_dtype=knobs["kvcache_dtype"],
                )
                cells = _run_cell(req, cell_id, droot, identity)
                rows.extend(cells)
                if checkpoint is not None:
                    from benchmarks.protocol import write_json_atomic

                    write_json_atomic(checkpoint, {"rows": rows})
                for cell in cells:
                    print(
                        f"# {cell_id} rep={cell.get('repeat_index')}: "
                        f"{cell.get('status')} itl_max={cell.get('itl_max_s')} "
                        f"tok/s={cell.get('output_tok_s')} "
                        f"us/pf_tok={cell.get('marginal_us_per_prefill_token')}",
                        flush=True,
                    )
    return rows


def _cell(value: Any, fmt: str, scale: float = 1.0) -> str:
    if value is None:
        return "—"
    return fmt.format(value * scale)


def _marginal_us_per_prefill_token(row: Mapping[str, Any]) -> float | None:
    """边际成本，非正值一律当作「基线假设失效」丢弃。

    引入本判定之前跑出的结果文件里存着负值（长上下文负载下 decode 基线被长序列抬高
    到超过 prefill 步均值），渲染时必须一并挡掉，否则旧表会显示一个负的单位成本。
    """
    value = row.get("marginal_us_per_prefill_token")
    return value if isinstance(value, (int, float)) and value > 0 else None


def _gross_us_per_prefill_token(row: Mapping[str, Any]) -> float | None:
    """毛成本，优先读落盘字段；老结果文件没有该字段时由步时长与块大小反推。

    反推是为了让 `--from-json` 能读早于该字段引入的结果，而不是逼人重跑一小时的
    GPU 矩阵——两者算的是同一个量（含 prefill 步的时长 ÷ 该步 prefill token 数）。
    """
    stored = row.get("gross_us_per_prefill_token")
    if stored is not None:
        return stored
    step_ms = row.get("prefill_step_ms_mean")
    chunk = row.get("prefill_chunk_tokens_mean")
    if step_ms is None or not chunk:
        return None
    return step_ms * 1000 / chunk


def _sep(aligns: Sequence[str]) -> str:
    """Markdown 表分隔行。与文档里手写表同风格（管道两侧留空格），避免同一份
    结果文档里生成表和手写表两种写法并存。"""
    return "| " + " | ".join(aligns) + " |"


def _row_key(row: Mapping[str, Any]) -> str:
    """表格里的格标识：KV 对照 + 执行模式 + budget。"""
    return f"| {row['variant']} | {row.get('execution_mode', 'eager')} | {row['budget']} "


def format_report(rows: Sequence[Mapping[str, Any]], labels: Sequence[str]) -> str:
    """由结果行生成 Markdown。表格是派生视图，事实源始终是落盘的 JSON。"""
    merged = median_over_repeats(rows)
    lines = ["\n## 公平性—吞吐总表（同格多次重复逐指标取中位数）"]
    lines.append(
        "| 对照 | 执行 | budget | 输出 tok/s | request/s | ITL 均值 ms | ITL p95 ms | "
        "ITL p99 ms | ITL max ms | 最长 decode 真空 | waiting 峰值 | budget 利用率 | "
        "prefill 覆盖率 | KV 块数 | 重复数 |"
    )
    lines.append(_sep(["---", "---"] + ["--:"] * 13))
    for row in merged:
        if row.get("status") != "ok":
            lines.append(
                _row_key(row)
                + "| "
                + " | ".join([f"`{row.get('status')}`"] + ["—"] * 11)
                + " |"
            )
            continue
        gap = f"{row['max_decode_gap_steps']}步/{row['max_decode_gap_s'] * 1000:.0f}ms"
        lines.append(
            _row_key(row)
            + f"| {_cell(row.get('output_tok_s'), '{:.1f}')} "
            f"| {_cell(row.get('request_s'), '{:.3f}')} "
            f"| {_cell(row.get('itl_mean_s'), '{:.1f}', 1000)} "
            f"| {_cell(row.get('itl_p95_s'), '{:.1f}', 1000)} "
            f"| {_cell(row.get('itl_p99_s'), '{:.1f}', 1000)} "
            f"| {_cell(row.get('itl_max_s'), '{:.1f}', 1000)} "
            f"| {gap} "
            f"| {row.get('waiting_max')} "
            f"| {_cell(row.get('budget_utilization_mean'), '{:.2f}')} "
            f"| {_cell(row.get('prefill_coverage'), '{:.2f}')} "
            # KV 块数是显存竞争的照妖镜：同一 KV 精度下各格应当完全相同，
            # 出现参差就说明测的时候卡上还有别的进程，那批时延不可比。
            f"| {row.get('num_kvcache_blocks')} "
            f"| {row.get('repeats')} |"
        )

    # 机理列：把每步耗时拆成纯 decode 基线与 prefill 边际代价，用来判断「同样多的
    # prefill token 攒成更大的块之后单位成本是否变贵」，而不是只观察总吞吐。
    lines.append("\n## 每步耗时分解（prefill 成本随块大小如何变）")
    lines.append(
        "| 对照 | 执行 | budget | 纯 decode 步数 | 纯 decode 步 ms | 含 prefill 步数 | "
        "含 prefill 步 ms | 平均块 token | 毛 μs/prefill token | 边际 μs/prefill token |"
    )
    lines.append(_sep(["---", "---"] + ["--:"] * 8))
    for row in merged:
        if row.get("status") != "ok":
            continue
        lines.append(
            _row_key(row)
            + f"| {row.get('decode_only_steps')} "
            f"| {_cell(row.get('decode_only_step_ms_mean'), '{:.1f}')} "
            f"| {row.get('prefill_steps')} "
            f"| {_cell(row.get('prefill_step_ms_mean'), '{:.1f}')} "
            f"| {_cell(row.get('prefill_chunk_tokens_mean'), '{:.0f}')} "
            f"| {_cell(_gross_us_per_prefill_token(row), '{:.0f}')} "
            f"| {_cell(_marginal_us_per_prefill_token(row), '{:.0f}')} |"
        )

    lines.append("\n## 分组 TTFT（注入长 prompt 与背景流分列）")
    lines.append(
        "| 对照 | 执行 | budget | 分组 | 条数 | TTFT 均值 s | TTFT p95 s | "
        "ITL max ms | prefill 分块数 |"
    )
    lines.append(_sep(["---", "---", "--:", "---"] + ["--:"] * 5))
    for row in merged:
        if row.get("status") != "ok":
            continue
        for label in labels:
            block = row.get("by_label", {}).get(label)
            if block is None:
                continue
            lines.append(
                _row_key(row)
                + f"| {label} | {block['count']} "
                f"| {_cell(block.get('ttft_mean_s'), '{:.3f}')} "
                f"| {_cell(block.get('ttft_p95_s'), '{:.3f}')} "
                f"| {_cell(block.get('itl_max_s'), '{:.1f}', 1000)} "
                f"| {block.get('max_prefill_chunks')} |"
            )

    # itl_max 排在最前不是排版偏好：budget 变大时长 prompt 的分块数变少，被拖慢的
    # 间隔条数随之下降，很容易掉到 1% 尾部以下，于是 p99 反而变好，而每一次停顿更长。
    # 只看 p99 会把「停顿更少但更狠」读成「更公平」，故最坏停顿必须先看。
    for fairness_key, title in (
        ("itl_max_s", "最坏单次停顿 ITL max"),
        ("itl_p99_s", "ITL p99"),
        ("max_decode_gap_s", "最长 decode 真空"),
    ):
        front = pareto_front(merged, fairness_key=fairness_key)
        lines.append(f"\n## Pareto 前沿（{title} ↓ vs 输出 tok/s ↑）")
        lines.append(f"| 对照 | 执行 | budget | {title} | 输出 tok/s |")
        lines.append(_sep(["---", "---", "--:", "--:", "--:"]))
        for row in front:
            lines.append(
                _row_key(row)
                + f"| {_cell(row.get(fairness_key), '{:.4f}')} "
                f"| {_cell(row.get('output_tok_s'), '{:.1f}')} |"
            )
    return "\n".join(lines)


def _parser() -> argparse.ArgumentParser:
    from benchmarks.protocol import MIXED_BATCH_TRACE_CONFIG_PATH

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(MIXED_BATCH_TRACE_CONFIG_PATH))
    parser.add_argument("--model", default=None, help="覆盖配置里的 checkpoint 路径")
    parser.add_argument("--budgets", default=None, help="逗号分隔，覆盖配置的扫描点")
    parser.add_argument("--variants", default=None, help="逗号分隔的 KV 对照子集")
    parser.add_argument("--modes", default=None, help="逗号分隔的执行模式子集")
    parser.add_argument("--json", default=None, help="结果落盘路径（同时写 manifest）")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="接着上次的断点跑：读 <--json>.partial.json，跳过已经成功的格",
    )
    parser.add_argument(
        "--from-json",
        default=None,
        help="只由已有结果文件重新生成 Markdown，不跑任何实验（表是派生视图，"
        "改了排版或口径不该重跑一次 GPU 矩阵）",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    from benchmarks.protocol import (
        load_mixed_batch_trace_config,
        write_result_document,
    )

    args = _parser().parse_args(argv)
    config = load_mixed_batch_trace_config(
        args.config, require_model=args.model is None and args.from_json is None
    )
    if args.from_json:
        rows = json.loads(Path(args.from_json).read_text(encoding="utf-8"))
        labels = sorted({label for row in rows for label in row.get("by_label", {})})
        print(format_report(rows, labels))
        return 0
    model = args.model or str(config.model)
    budgets = (
        [int(x) for x in args.budgets.split(",")] if args.budgets else list(config.budgets)
    )
    variants = args.variants.split(",") if args.variants else list(config.kv_variants)
    unknown = [v for v in variants if v not in KV_VARIANTS]
    if unknown:
        raise SystemExit(f"未知 KV 对照 {unknown!r}；支持集为 {sorted(KV_VARIANTS)!r}")
    modes = args.modes.split(",") if args.modes else list(config.execution_modes)
    unknown = [m for m in modes if m not in EXECUTION_MODES]
    if unknown:
        raise SystemExit(f"未知执行模式 {unknown!r}；支持集为 {sorted(EXECUTION_MODES)!r}")

    specs = build_workload(config.decode_stream, config.injections)
    labels = sorted({spec.label for spec in specs})

    # 断点文件与结果同名同目录，只多一层 `.partial` 后缀；跑完整轮后删除，
    # 留下它就说明那一轮没跑完，不该被当成完整结果引用。
    checkpoint = Path(f"{args.json}.partial.json") if args.json else None
    done_rows: list[dict] = []
    if args.resume and checkpoint is not None and checkpoint.exists():
        done_rows = json.loads(checkpoint.read_text(encoding="utf-8"))["rows"]
        print(f"# 断点续跑：已有 {len(completed_cells(done_rows))} 格成功结果")

    assert_port_free()
    with tempfile.TemporaryDirectory() as droot:
        rows = _cell_rows(
            config, budgets, variants, modes, model, droot, checkpoint, done_rows
        )
    print("MIXED_BATCH_TRACE " + json.dumps(rows, ensure_ascii=False))
    print(format_report(rows, labels))

    if args.json:
        # 模型是 compressed-tensors W8A8 产物，manifest 连产物 version triple 一起记。
        result, manifest = write_result_document(
            args.json,
            rows,
            config={
                "benchmark": "mixed_batch_trace",
                "model": model,
                "budgets": budgets,
                "variants": variants,
                "execution_modes": modes,
                "max_num_seqs": config.max_num_seqs,
                "kvcache_block_size": config.kvcache_block_size,
                "seed": config.seed,
                "workload": [
                    {
                        "label": spec.label,
                        "at_step": spec.at_step,
                        "prompt_tokens": spec.prompt_tokens,
                        "output_tokens": spec.output_tokens,
                    }
                    for spec in specs
                ],
            },
            artifact_path=model,
            warmup=config.warmup_runs,
            repeats=config.repeats,
        )
        print(f"# 结果 {result}")
        print(f"# manifest {manifest}")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(_REPO_ROOT))
    raise SystemExit(main())
