"""逐序列 TTFT 与逐 token 延迟埋点，直接驱动 `LLMEngine` 的请求与 step 循环。单步产出多个 token 时，时间戳均匀分配到上次记账时刻与本步结束时刻之间，以处理投机解码。"""

import math
from dataclasses import dataclass, field
from time import perf_counter
from typing import Self


@dataclass(slots=True)
class SeqLatency:
    """单条序列的延迟与前缀命中观测。"""

    seq_id: int
    ttft_s: float | None  # 首字延迟；序列未产出任何 token 时为 None
    tpot_mean_s: float | None  # 逐 token 延迟均值；输出 ≤1 token 时为 None
    tpot_p50_s: float | None
    tpot_p99_s: float | None
    # 稳态逐 token 延迟：只统计「全部序列都已出首字」之后、且本步没有混入
    # 其它序列预填充工作的间隔。批量场景下后加入序列的预填充步会插在先到
    # 序列的两个 token 之间，把它算进 TPOT 会得到虚高数倍的值——那是预填充
    # 成本，不是解码成本。仅按「首字时刻」过滤不够：固定显存池下序列分批
    # 錯开入场（一条跑完、下一条才开始预填充）时，后一波的预填充会插在
    # 已经过了稳态起点的序列的最后一个间隔里，必须额外按「产出该 token 的
    # 那一步是否混有预填充」逐 token 过滤才能排除（见 run_with_latency）。
    tpot_steady_mean_s: float | None
    tpot_steady_p99_s: float | None
    num_output_tokens: int
    num_cached_tokens: int  # 前缀命中的 prompt token 数
    finish_reason: str | None
    end_offset_s: float | None  # 相对本轮起点的请求完成时刻


@dataclass(slots=True)
class RunLatency:
    """一轮 step 循环的全部观测。"""

    seqs: list[SeqLatency] = field(default_factory=list)
    wall_s: float = 0.0
    num_steps: int = 0

    def request_records(self) -> list[dict]:
        """逐请求原始观测，供跨 wave 汇合后统一算分位数。

        `summary()` 在**单次 wave 内**算分位数，样本量等于该 wave 的请求数；
        个位数样本的 p99 就是最大值，再跨 repeat 取中位数得到的是「几个最大值的
        中位数」，不是任何标准意义上的分位数。要得到可解释的分位数，必须把各
        wave 的逐请求样本先汇合再统一计算——这个方法就是汇合所需的原料。
        """
        return [
            {
                "seq_id": s.seq_id,
                "ttft_s": s.ttft_s,
                "tpot_mean_s": s.tpot_mean_s,
                "tpot_steady_mean_s": s.tpot_steady_mean_s,
                "num_output_tokens": s.num_output_tokens,
                "num_cached_tokens": s.num_cached_tokens,
                "finish_reason": s.finish_reason,
                "end_offset_s": s.end_offset_s,
            }
            for s in self.seqs
        ]

    def summary(self) -> dict:
        """跨序列聚合；空值序列不参与对应指标的平均。

        这里的分位数只覆盖**单次 wave**，样本量等于本次请求数。跨 wave 的分位数
        必须走 `request_records()` 汇合后统一计算，不能对本方法的输出再取分位数或
        中位数。
        """
        ttfts = [s.ttft_s for s in self.seqs if s.ttft_s is not None]
        tpots = [s.tpot_mean_s for s in self.seqs if s.tpot_mean_s is not None]
        steady = [s.tpot_steady_mean_s for s in self.seqs if s.tpot_steady_mean_s is not None]
        output_tokens = sum(s.num_output_tokens for s in self.seqs)
        return {
            "num_seqs": len(self.seqs),
            "num_steps": self.num_steps,
            "wall_s": self.wall_s,
            "output_tokens": output_tokens,
            # 输出吞吐分母为整段墙钟（含 prefill），与既有矩阵口径一致。
            "output_tok_s": output_tokens / self.wall_s if self.wall_s > 0 else None,
            "ttft_mean_s": sum(ttfts) / len(ttfts) if ttfts else None,
            "ttft_p50_s": percentile(ttfts, 50),
            "ttft_p99_s": percentile(ttfts, 99),
            "tpot_mean_s": sum(tpots) / len(tpots) if tpots else None,
            "tpot_p50_s": percentile(tpots, 50),
            "tpot_p99_s": percentile(tpots, 99),
            "tpot_steady_mean_s": sum(steady) / len(steady) if steady else None,
            "tpot_steady_p99_s": percentile(
                [s.tpot_steady_p99_s for s in self.seqs if s.tpot_steady_p99_s is not None], 99
            ),
            "cached_tokens": sum(s.num_cached_tokens for s in self.seqs),
        }


def percentile(values: list[float], q: float) -> float | None:
    """最近秩分位数（不插值）：样本量普遍是个位数，插值会造出不存在的观测。"""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


class SeqRecorder:
    """单序列的时间戳记账。

    一次性提交场景统一使用这套时间戳归属口径，避免 TTFT/TPOT 的统计漂移。
    """

    __slots__ = (
        "end_t",
        "finish_reason",
        "first_token_t",
        "intervals",
        "last_token_t",
        "mark_t",
        "num_cached_tokens",
        "num_tokens",
        "seq_id",
        "submit_t",
        "ttft",
    )

    def __init__(self, seq_id: int, submit_t: float):
        self.seq_id = seq_id
        self.submit_t = submit_t
        self.mark_t = submit_t  # 上一次记账时刻（首次为提交时刻）
        self.last_token_t: float | None = None
        self.first_token_t: float | None = None
        self.ttft: float | None = None
        # 每项为 (该 token 的时刻, 距上一 token 的间隔, 本步是否混有其它序列的
        # 预填充)，时刻用于筛稳态区间，污染标记用于排除跨序列的预填充串扰。
        self.intervals: list[tuple[float, float, bool]] = []
        self.num_tokens = 0
        self.num_cached_tokens = 0
        self.finish_reason: str | None = None
        self.end_t: float | None = None

    def observe(self, now: float, num_tokens: int, contaminated: bool = False) -> None:
        """把本步产出的 num_tokens 个 token 均匀铺在 (mark_t, now] 上。

        contaminated: 本步（对应 llm.step() 返回的批次）里除了这些 token 外，
        是否还捎带了别的序列的预填充工作（即该步 prefill_tokens > 0）。
        固定显存池下序列分批错开入场时，某条已过稳态起点的序列仍可能在
        它自己收尾的那一步与新入场序列的预填充共享同一次 model forward，
        仅按时刻过滤（steady_from）看不出这种「本步被别人预填充拖慢」。
        """
        if num_tokens <= 0:
            return
        step = (now - self.mark_t) / num_tokens
        for k in range(1, num_tokens + 1):
            token_t = self.mark_t + k * step
            if self.last_token_t is None:
                self.ttft = token_t - self.submit_t
                self.first_token_t = token_t
            else:
                self.intervals.append((token_t, token_t - self.last_token_t, contaminated))
            self.last_token_t = token_t
        self.mark_t = now
        self.num_tokens += num_tokens

    def finalize(self, steady_from: float | None, *, origin_t: float) -> SeqLatency:
        deltas = [dt for _, dt, _ in self.intervals]
        steady = (
            [dt for token_t, dt, contaminated in self.intervals if token_t >= steady_from and not contaminated]
            if steady_from is not None
            else []
        )
        return SeqLatency(
            seq_id=self.seq_id,
            ttft_s=self.ttft,
            tpot_mean_s=sum(deltas) / len(deltas) if deltas else None,
            tpot_p50_s=percentile(deltas, 50),
            tpot_p99_s=percentile(deltas, 99),
            tpot_steady_mean_s=sum(steady) / len(steady) if steady else None,
            tpot_steady_p99_s=percentile(steady, 99),
            num_output_tokens=self.num_tokens,
            num_cached_tokens=self.num_cached_tokens,
            finish_reason=self.finish_reason,
            end_offset_s=(self.end_t - origin_t) if self.end_t is not None else None,
        )


def _submit_one(engine, prompt, params, clock) -> SeqRecorder:
    """add_request 一条并从 scheduler.waiting 队尾取回其 seq_id。

    引擎的 add_request 不返回 seq_id；waiting 是 FIFO deque，刚加入的必在队尾。
    """
    engine.add_request(prompt, params)
    submit_t = clock()
    return SeqRecorder(engine.scheduler.waiting[-1].seq_id, submit_t)


def _submit(engine, prompts, sampling_params, clock) -> list[SeqRecorder]:
    """一次性提交全部请求（闭环定并发）。"""
    return [_submit_one(engine, prompt, params, clock) for prompt, params in zip(prompts, sampling_params)]


class _PrefixHitProbe:
    """临时包裹 block_manager.allocate，抓取分配瞬间的前缀命中 token 数。

    `seq.num_cached_tokens` 只在 `allocate` 返回的那一刻等于前缀命中量；此后
    `scheduler.postprocess` 每步都把本步 prefill/decode 的 token 数累加进去，
    step 结束后再读到的是「已入 cache 的 token 总数」，不是命中数。故命中数必须
    在分配点取，而不是事后快照。

    只记每条序列**首次**分配的值：被抢占后重新分配会命中它自己刚写下的块，
    那是抢占恢复而非前缀复用，计入会虚高命中率。
    """

    def __init__(self, engine):
        self.hits: dict[int, int] = {}
        self._manager = getattr(getattr(engine, "scheduler", None), "block_manager", None)
        self._original = None

    def __enter__(self) -> Self:
        manager = self._manager
        if manager is None:
            return self
        self._original = manager.allocate

        def allocate(seq, num_cached_blocks, _original=self._original):
            _original(seq, num_cached_blocks)
            self.hits.setdefault(seq.seq_id, num_cached_blocks * manager.block_size)

        manager.allocate = allocate
        return self

    def __exit__(self, *exc) -> None:
        if self._original is not None:
            self._manager.allocate = self._original


def warmup_shapes(engine, sampling_params_factory, prompt_len: int, max_batch: int = 1):
    """按本格实际会出现的 M（每步参与计算的 token 行数）逐个预热。

    W8A8 的 int8 GEMM 挂 `@triton.autotune(key=["M", "N", "K"])`：M 在预填充是本步
    的 token 数、在解码是本步的序列数。每出现一个没见过的 M，Triton 就跑一次约
    两秒的配置扫描——它整个落在某一个 token 间隔里，能把该格的首字或逐 token 延迟
    抬高一个数量级，测到的是调优而不是推理。序列陆续结束会让解码的 M 从 batch
    一路递减到 1，故 1..max_batch 每个都要预热。

    正式部署走 CUDA graph，各 batch 桶在捕获期就已定型，不存在这段抖动；
    这是 eager 基准必须自己补上的一步，不是引擎缺陷。
    """
    # 预填充侧：用与真实 prompt 等长的一条，覆盖 M = prompt_len；
    # max_tokens=2 顺带覆盖解码 M=1。
    engine.generate([[7] * max(1, prompt_len)], [sampling_params_factory(2)], use_tqdm=False)
    # 解码侧：让 k 条序列同时在跑，覆盖 M=k。
    for k in range(2, max_batch + 1):
        engine.generate(
            [[9, 9, 9, k] for _ in range(k)],
            [sampling_params_factory(3) for _ in range(k)],
            use_tqdm=False,
        )


def run_with_latency(engine, prompts, sampling_params, clock=perf_counter) -> RunLatency:
    """提交 prompts 并驱动 step 循环至全部结束，返回逐序列延迟观测。

    Args:
        engine: LLMEngine（或提供同名接口的桩）。
        prompts: str 或 token id 列表的序列。
        sampling_params: 单个 SamplingParams 或与 prompts 等长的列表。
        clock: 计时函数，测试注入假时钟用。

    Returns:
        RunLatency，seqs 顺序与 prompts 一致。
    """
    if not isinstance(sampling_params, list):
        sampling_params = [sampling_params] * len(prompts)
    if len(sampling_params) != len(prompts):
        raise ValueError("sampling_params 长度必须与 prompts 一致")

    start = clock()
    recorders = _submit(engine, prompts, sampling_params, clock)
    by_id = {r.seq_id: r for r in recorders}

    num_steps = 0
    with _PrefixHitProbe(engine) as probe:
        while not engine.is_finished():
            outputs, prefill_tokens, _ = engine.step()
            now = clock()
            num_steps += 1
            # 本步只要混有任何 prefill token（无论来自哪条序列），这一步产出的
            # 所有 token 的间隔都不能算进稳态 TPOT——decode 与 prefill 共享同一次
            # model forward，无法把本步的墙钟时间拆给"纯 decode"那部分。
            step_had_prefill = prefill_tokens > 0
            for seq_id, delta, finish in outputs:
                recorder = by_id.get(seq_id)
                if recorder is None:
                    continue
                recorder.observe(now, len(delta), contaminated=step_had_prefill)
                if finish is not None:
                    recorder.finish_reason = finish
                    recorder.end_t = now
    for seq_id, hit in probe.hits.items():
        recorder = by_id.get(seq_id)
        if recorder is not None:
            recorder.num_cached_tokens = hit

    # 稳态起点 = 最后一条序列出首字的时刻；在此之前的间隔里还夹着别人的预填充。
    first_tokens = [r.first_token_t for r in recorders if r.first_token_t is not None]
    steady_from = max(first_tokens) if first_tokens else None

    return RunLatency(
        seqs=[r.finalize(steady_from, origin_t=start) for r in recorders],
        wall_s=clock() - start,
        num_steps=num_steps,
    )


@dataclass(slots=True)
class OpenLoopRun:
    """一轮开环（按到达时刻加压）step 循环的观测。

    与 `RunLatency` 分开而不是复用：闭环把「并发」当自变量，开环把「请求速率」当
    自变量，两者的容量读数不能互相替代，共用一个返回类型迟早会被混着解读。
    """

    seqs: list[SeqLatency] = field(default_factory=list)
    arrival_offsets_s: list[float] = field(default_factory=list)
    admission_delays_s: list[float] = field(default_factory=list)
    wall_s: float = 0.0
    num_steps: int = 0
    # 本轮实际执行的预填充 / 解码 token 数，逐 step 累计 `engine.step()` 的返回值。
    # prefix cache 评测需要的是「实际重算了多少」这个实测量，而不是从 oracle 与命中
    # 量推导出来的估计；两者对不上就说明命中口径、抢占或 chunked prefill 里有一处
    # 没被算进去（见 bench_prefix_cache 的 prefill 恒等式）。
    prefill_tokens: int = 0
    decode_tokens: int = 0
    # 单步最长墙钟。入场延迟的合理上界就是它：迭代级调度下，落在某一步执行期间的到达
    # 只能等该步结束才被接纳。用它把「系统 step 本来就长」和「驱动自己拖后腿」分开。
    max_step_s: float = 0.0

    def request_records(self) -> list[dict]:
        """逐请求原始观测；`arrival_offset_s` 供上层裁掉爬坡窗口。"""
        return [
            {
                "seq_id": s.seq_id,
                "arrival_offset_s": arrival,
                "admission_delay_s": delay,
                "ttft_s": s.ttft_s,
                "tpot_mean_s": s.tpot_mean_s,
                "tpot_steady_mean_s": s.tpot_steady_mean_s,
                "num_output_tokens": s.num_output_tokens,
                "num_cached_tokens": s.num_cached_tokens,
                "finish_reason": s.finish_reason,
                "end_offset_s": s.end_offset_s,
            }
            for s, arrival, delay in zip(self.seqs, self.arrival_offsets_s, self.admission_delays_s)
        ]


def run_open_loop(
    engine,
    prompts,
    sampling_params,
    arrival_offsets_s,
    *,
    clock=perf_counter,
    sleep=None,
    probe_out=None,
) -> OpenLoopRun:
    """按给定到达时刻表提交请求并驱动 step 循环，返回逐请求观测。

    TTFT 的起点是**计划到达时刻**而不是实际 `add_request` 时刻。驱动线程与
    `engine.step()` 在同一个线程里，落在某一步执行期间的到达只能等到该步结束才
    被接纳；把起点记成实际提交时刻会把这段排队从 TTFT 里抹掉，正好抹掉开环压测
    要测的东西。这段等待是迭代级调度的固有性质（vLLM 的 async engine 同样只在
    scheduler 迭代边界收请求），属于被测系统而不是测量误差，必须留在 TTFT 里。

    它同时单独记进 `admission_delays_s`，与 `max_step_s` 对照即可区分两件事：延迟与
    单步时长同量级说明只是在等 step 边界（正常）；显著超过单步时长才说明驱动线程自己
    拖了后腿，此时施加的负载已不是设定的到达率，该格结论必须作废而不是照报。

    Args:
        engine: LLMEngine（或提供同名接口的桩）。
        prompts: prompt 序列，与 `arrival_offsets_s` 等长。
        sampling_params: 单个 SamplingParams 或与 prompts 等长的列表。
        arrival_offsets_s: 各请求相对起点的到达时刻（秒），无需预先排序。
        clock: 计时函数，测试注入假时钟用。
        sleep: 空闲等待函数；默认 `time.sleep`，假时钟测试传入推进时钟的桩。
        probe_out: 传入一个 list 时，内部的 `_PrefixHitProbe` 会追加进去，供调用方
            读取逐请求命中量与标签。不改延迟统计，也不改返回类型。

    Returns:
        OpenLoopRun，seqs 顺序与到达时刻升序一致（不是 prompts 的原始顺序）。
    """
    if not isinstance(sampling_params, list):
        sampling_params = [sampling_params] * len(prompts)
    if len(sampling_params) != len(prompts) or len(arrival_offsets_s) != len(prompts):
        raise ValueError("prompts、sampling_params 与 arrival_offsets_s 长度必须一致")
    if sleep is None:
        from time import sleep as _sleep

        sleep = _sleep

    schedule = sorted(zip(arrival_offsets_s, range(len(prompts))))
    start = clock()
    recorders: list[SeqRecorder] = []
    by_id: dict[int, SeqRecorder] = {}
    arrivals: list[float] = []
    delays: list[float] = []
    pending = 0
    num_steps = 0
    max_step_s = 0.0
    total_prefill_tokens = 0
    total_decode_tokens = 0

    with _PrefixHitProbe(engine) as probe:
        if probe_out is not None:
            probe_out.append(probe)
        while pending < len(schedule) or not engine.is_finished():
            now = clock() - start
            while pending < len(schedule) and schedule[pending][0] <= now:
                offset, index = schedule[pending]
                recorder = _submit_one(engine, prompts[index], sampling_params[index], clock)
                # 时间原点回拨到计划到达时刻，让 TTFT 含入场排队。
                recorder.submit_t = start + offset
                recorder.mark_t = recorder.submit_t
                recorders.append(recorder)
                by_id[recorder.seq_id] = recorder
                arrivals.append(offset)
                delays.append(now - offset)
                pending += 1
            if engine.is_finished():
                # 池子空了但还有未到达的请求：等到下一个到达时刻，不空转烧 CPU。
                sleep(max(0.0, schedule[pending][0] - (clock() - start)))
                continue
            step_started = clock()
            outputs, prefill_tokens, step_decode_tokens = engine.step()
            now = clock()
            num_steps += 1
            max_step_s = max(max_step_s, now - step_started)
            total_prefill_tokens += prefill_tokens
            total_decode_tokens += step_decode_tokens
            step_had_prefill = prefill_tokens > 0
            for seq_id, delta, finish in outputs:
                recorder = by_id.get(seq_id)
                if recorder is None:
                    continue
                recorder.observe(now, len(delta), contaminated=step_had_prefill)
                if finish is not None:
                    recorder.finish_reason = finish
                    recorder.end_t = now

    for seq_id, hit in probe.hits.items():
        recorder = by_id.get(seq_id)
        if recorder is not None:
            recorder.num_cached_tokens = hit

    # 开环下请求持续入场，任何时刻都可能混有别人的预填充；没有全局稳态起点这个
    # 概念，稳态 TPOT 只由逐 token 的污染标记过滤（steady_from 取起点即全程）。
    return OpenLoopRun(
        seqs=[r.finalize(start, origin_t=start) for r in recorders],
        arrival_offsets_s=arrivals,
        admission_delays_s=delays,
        wall_s=clock() - start,
        num_steps=num_steps,
        prefill_tokens=total_prefill_tokens,
        decode_tokens=total_decode_tokens,
        max_step_s=max_step_s,
    )


@dataclass(slots=True)
class OfflineBatchRun:
    """一轮**离线批**驱动的观测：当前批全部结束后才提交下一批。

    与 `RunLatency`（一次提交全部、并发定死）和 `OpenLoopRun`（按到达时刻表加压）
    都不同，因此单列一个返回类型，不复用——三者的 TTFT 起点定义不一样，混用必被
    误读：

    - `RunLatency`：起点是一次性提交的时刻，全部请求同时排队；
    - `OpenLoopRun`：起点是**计划**到达时刻，含排队；
    - `OfflineBatchRun`：起点是**本批提交**的时刻，批与批之间不重叠，因此完全没有
      跨批排队。论文主实验（batch=1、每请求输出 1 token）用的就是这一条，它把排队
      与 decode 干扰一起排除掉，剩下的 TTFT 差异只能来自 prefill 量。

    Attributes:
        seqs: 逐序列观测，顺序与输入 prompts 一致。
        batch_index: 每条请求所属的批次下标，与 `seqs` 等长。
        wall_s: 整轮墙钟。
        num_steps: 累计 step 次数。
        prefill_tokens / decode_tokens: 逐 step 累计 `engine.step()` 的返回值，
            是**实测量**而非从命中率推导的估计。
        max_step_s: 单步最长墙钟。
    """

    seqs: list[SeqLatency] = field(default_factory=list)
    batch_index: list[int] = field(default_factory=list)
    wall_s: float = 0.0
    num_steps: int = 0
    prefill_tokens: int = 0
    decode_tokens: int = 0
    prefill_tokens_by_batch: list[int] = field(default_factory=list)
    max_step_s: float = 0.0

    def request_records(self) -> list[dict]:
        """逐请求原始观测；`batch_index` 供上层按批裁窗口。"""
        return [
            {
                "seq_id": s.seq_id,
                "batch_index": batch,
                "ttft_s": s.ttft_s,
                "tpot_mean_s": s.tpot_mean_s,
                "num_output_tokens": s.num_output_tokens,
                "num_cached_tokens": s.num_cached_tokens,
                "finish_reason": s.finish_reason,
                "end_offset_s": s.end_offset_s,
            }
            for s, batch in zip(self.seqs, self.batch_index)
        ]

    def measured_prefill_tokens(self, *, skip_requests: int = 0) -> int:
        """返回裁掉完整 warmup batches 后的实测 prefill token 数。

        一个 batch 的 ``engine.step`` 只返回批级总量，无法把 warmup 边界切在 batch
        中间后仍声称是实测逐请求值。因此边界未对齐时显式报错，不做比例摊分。
        """
        if not 0 <= skip_requests <= len(self.seqs):
            raise ValueError(f"skip_requests={skip_requests} 超出 0..{len(self.seqs)}")
        if skip_requests == 0:
            return self.prefill_tokens
        if skip_requests == len(self.seqs):
            return 0
        if self.batch_index[skip_requests - 1] == self.batch_index[skip_requests]:
            raise ValueError("warmup_requests 必须落在 offline batch 边界")
        return sum(self.prefill_tokens_by_batch[self.batch_index[skip_requests] :])

    def mean_ttft_s(self, *, skip_requests: int = 0) -> float | None:
        """论文的主延迟口径：请求级 TTFT 的**均值**，p50/p95 只作补充。

        `skip_requests` 按**请求下标**裁掉 warmup 段，不按批次下标——原脚本的机制
        日志用循环下标、延迟切片用请求计数，`batch_size > 1` 时两者不一致（缺陷 A3）。
        这里统一到请求下标，差异记在计划里。被裁掉的请求**照常写入 cache**，
        warmup 的作用是把 cache 捂热，不是丢弃它的效果。
        """
        values = [s.ttft_s for s in self.seqs[skip_requests:] if isinstance(s.ttft_s, (int, float))]
        return sum(values) / len(values) if values else None


def run_offline_batches(
    engine,
    prompts,
    sampling_params,
    *,
    batch_size: int = 1,
    clock=perf_counter,
    probe_out=None,
    on_batch_complete=None,
) -> OfflineBatchRun:
    """离线批驱动：提交一批 → 跑到全部结束 → 再提交下一批。

    复刻作者 `test_script_batch.py` 的主循环（`for i in range(0, len(prompts),
    batch_size): llm.generate(prompts[i:i+batch_size], ...)`）。默认 `batch_size=1`
    且调用方应给 `max_tokens=1`，与论文主实验一致：没有跨批排队、每请求只有一个
    输出 token，于是 TTFT 里剩下的变量只有本请求实际要算多少 prefill。

    Args:
        engine: LLMEngine（或提供同名接口的桩）。
        prompts: str 或 token id 列表的序列。
        sampling_params: 单个 SamplingParams 或与 prompts 等长的列表。
        batch_size: 每批提交多少条。必须为正。
        clock: 计时函数，测试注入假时钟用。
        probe_out: 传入一个 list 时，把内部的 `_PrefixHitProbe` 追加进去，供调用方
            读逐请求命中量。整轮共用一个 probe，因此跨批的 seq_id 不会互相覆盖。
        on_batch_complete: 可选回调，在每批完全结束后以 ``batch_no`` 调用；论文机制
            轨迹用它抓取策略状态，不介入调度决策。

    Returns:
        OfflineBatchRun，`seqs` 顺序与 prompts 一致。

    Raises:
        ValueError: `batch_size` 非正，或 sampling_params 长度与 prompts 不符。
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size 必须为正，实际 {batch_size}")
    if not isinstance(sampling_params, list):
        sampling_params = [sampling_params] * len(prompts)
    if len(sampling_params) != len(prompts):
        raise ValueError("sampling_params 长度必须与 prompts 一致")

    start = clock()
    recorders: list[SeqRecorder] = []
    batch_index: list[int] = []
    num_steps = 0
    total_prefill_tokens = 0
    total_decode_tokens = 0
    prefill_tokens_by_batch: list[int] = []
    max_step_s = 0.0

    # 整轮一个 probe：命中量按 seq_id 记，跨批不会串。
    with _PrefixHitProbe(engine) as probe:
        for batch_no, offset in enumerate(range(0, len(prompts), batch_size)):
            chunk = list(prompts[offset : offset + batch_size])
            chunk_params = sampling_params[offset : offset + batch_size]
            submitted = _submit(engine, chunk, chunk_params, clock)
            by_id = {r.seq_id: r for r in submitted}
            batch_prefill_tokens = 0
            while not engine.is_finished():
                step_start = clock()
                outputs, prefill_tokens, decode_tokens = engine.step()
                now = clock()
                num_steps += 1
                max_step_s = max(max_step_s, now - step_start)
                total_prefill_tokens += prefill_tokens
                batch_prefill_tokens += prefill_tokens
                total_decode_tokens += decode_tokens
                step_had_prefill = prefill_tokens > 0
                for seq_id, delta, finish in outputs:
                    recorder = by_id.get(seq_id)
                    if recorder is None:
                        continue
                    recorder.observe(now, len(delta), contaminated=step_had_prefill)
                    if finish is not None:
                        recorder.finish_reason = finish
                        recorder.end_t = now
            recorders.extend(submitted)
            batch_index.extend([batch_no] * len(submitted))
            prefill_tokens_by_batch.append(batch_prefill_tokens)
            if on_batch_complete is not None:
                on_batch_complete(batch_no)
    if probe_out is not None:
        probe_out.append(probe)

    for seq_id, hit in probe.hits.items():
        for recorder in recorders:
            if recorder.seq_id == seq_id:
                recorder.num_cached_tokens = hit
                break

    # 每条请求的计时起点就是它自己那批的提交时刻，批与批之间不重叠，因此
    # steady_from 取各自的提交时刻即可，没有「等别人预填充完」这段。
    return OfflineBatchRun(
        seqs=[r.finalize(r.submit_t, origin_t=start) for r in recorders],
        batch_index=batch_index,
        wall_s=clock() - start,
        num_steps=num_steps,
        prefill_tokens=total_prefill_tokens,
        decode_tokens=total_decode_tokens,
        prefill_tokens_by_batch=prefill_tokens_by_batch,
        max_step_s=max_step_s,
    )
