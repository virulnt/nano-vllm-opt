"""逐序列首字/逐 token 延迟埋点：直接驱动 LLMEngine 的请求加入 + step 循环。

`generate()` 只给整批墙钟，读不到逐序列时间戳与前缀命中数，故本助手自行驱动
step 循环。零引擎改动：只消费 `add_request` / `step` / `is_finished` 与
`scheduler.waiting|running` 里的 `Sequence` 字段。

时间戳归属口径（本模块唯一的非显然之处）：
    引擎按 step 批量推进，一步内可能为同一序列产出多个 token（投机解码）。
    本助手把一步产出的 n 个 token 视为在 [上一次记账时刻, 本步结束时刻] 上
    均匀落点：第 k 个 token 的时刻取 mark + k*(now-mark)/n。n=1 时退化为
    「token 时刻 = 本步结束时刻」，与朴素记法完全一致。
    首字延迟 = 首个 token 时刻 − 该序列的 add_request 时刻；
    逐 token 延迟 = 相邻 token 时刻之差（不含首字那一段）。

阶段一矩阵 v2（`perf_matrix.py`）与阶段三冷/热首字表（`prefix_ttft.py`）共用本
助手，两张表口径天然一致。
"""

import math
from dataclasses import dataclass, field
from time import perf_counter


@dataclass(slots=True)
class SeqLatency:
    """单条序列的延迟与前缀命中观测。"""

    seq_id: int
    ttft_s: float | None                # 首字延迟；序列未产出任何 token 时为 None
    tpot_mean_s: float | None           # 逐 token 延迟均值；输出 ≤1 token 时为 None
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
    num_cached_tokens: int              # 前缀命中的 prompt token 数
    finish_reason: str | None


@dataclass(slots=True)
class RunLatency:
    """一轮 step 循环的全部观测。"""

    seqs: list[SeqLatency] = field(default_factory=list)
    wall_s: float = 0.0
    num_steps: int = 0

    def summary(self) -> dict:
        """跨序列聚合；空值序列不参与对应指标的平均。"""
        ttfts = [s.ttft_s for s in self.seqs if s.ttft_s is not None]
        tpots = [s.tpot_mean_s for s in self.seqs if s.tpot_mean_s is not None]
        steady = [
            s.tpot_steady_mean_s for s in self.seqs
            if s.tpot_steady_mean_s is not None
        ]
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
                [s.tpot_steady_p99_s for s in self.seqs
                 if s.tpot_steady_p99_s is not None], 99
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

    `run_with_latency`（一次性提交）与 `mixed_batch_trace`（到达驱动）共用同一份
    时间戳归属口径，两张表的 TTFT/ITL 因此可以直接横向比较。
    """

    __slots__ = ("seq_id", "submit_t", "mark_t", "last_token_t", "first_token_t",
                 "ttft", "intervals", "num_tokens", "num_cached_tokens",
                 "finish_reason")

    def __init__(self, seq_id: int, submit_t: float):
        self.seq_id = seq_id
        self.submit_t = submit_t
        self.mark_t = submit_t          # 上一次记账时刻（首次为提交时刻）
        self.last_token_t: float | None = None
        self.first_token_t: float | None = None
        self.ttft: float | None = None
        # 每项为 (该 token 的时刻, 距上一 token 的间隔, 本步是否混有其它序列的
        # 预填充)，时刻用于筛稳态区间，污染标记用于排除跨序列的预填充串扰。
        self.intervals: list[tuple[float, float, bool]] = []
        self.num_tokens = 0
        self.num_cached_tokens = 0
        self.finish_reason: str | None = None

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

    def finalize(self, steady_from: float | None) -> SeqLatency:
        deltas = [dt for _, dt, _ in self.intervals]
        steady = (
            [dt for token_t, dt, contaminated in self.intervals
             if token_t >= steady_from and not contaminated]
            if steady_from is not None else []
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
        )


def _submit(engine, prompts, sampling_params, clock) -> list[SeqRecorder]:
    """逐条 add_request 并从 scheduler.waiting 队尾取回其 seq_id。

    引擎的 add_request 不返回 seq_id；waiting 是 FIFO deque，刚加入的必在队尾。
    """
    recorders = []
    for prompt, params in zip(prompts, sampling_params):
        engine.add_request(prompt, params)
        submit_t = clock()
        seq = engine.scheduler.waiting[-1]
        recorders.append(SeqRecorder(seq.seq_id, submit_t))
    return recorders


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

    def __enter__(self) -> "_PrefixHitProbe":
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
    engine.generate(
        [[7] * max(1, prompt_len)], [sampling_params_factory(2)], use_tqdm=False
    )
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
    for seq_id, hit in probe.hits.items():
        recorder = by_id.get(seq_id)
        if recorder is not None:
            recorder.num_cached_tokens = hit

    # 稳态起点 = 最后一条序列出首字的时刻；在此之前的间隔里还夹着别人的预填充。
    first_tokens = [r.first_token_t for r in recorders if r.first_token_t is not None]
    steady_from = max(first_tokens) if first_tokens else None

    return RunLatency(
        seqs=[r.finalize(steady_from) for r in recorders],
        wall_s=clock() - start,
        num_steps=num_steps,
    )
