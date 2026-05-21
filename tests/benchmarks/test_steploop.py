"""steploop 埋点助手的时间戳归属与统计口径（纯 CPU，假引擎桩）。"""
from collections import deque

import pytest

from tests.benchmarks.steploop import percentile, run_with_latency


class FakeSeq:
    def __init__(self, seq_id: int, num_cached_tokens: int = 0):
        self.seq_id = seq_id
        self.num_cached_tokens = num_cached_tokens


class FakeBlockManager:
    """只保留 steploop 依赖的两件事：block_size 与 allocate 的调用时机。"""

    block_size = 256

    def __init__(self):
        self.calls: list[tuple[int, int]] = []

    def allocate(self, seq, num_cached_blocks):
        # 真实实现在此把 num_cached_tokens 置为命中量，随后每步被累加覆盖。
        seq.num_cached_tokens = num_cached_blocks * self.block_size
        self.calls.append((seq.seq_id, num_cached_blocks))


class FakeScheduler:
    def __init__(self):
        self.waiting: deque[FakeSeq] = deque()
        self.running: deque[FakeSeq] = deque()
        self.block_manager = FakeBlockManager()


class FakeClock:
    """每次调用推进固定步长的假时钟；也可按脚本给出时刻序列。"""

    def __init__(self, ticks: list[float]):
        self.ticks = list(ticks)
        self.index = 0

    def __call__(self) -> float:
        value = self.ticks[min(self.index, len(self.ticks) - 1)]
        self.index += 1
        return value


class FakeEngine:
    """按脚本回放 step 输出的引擎桩。

    script: 每步的 [(seq_id, num_tokens, finish)] 列表。
    """

    def __init__(self, script, cached_blocks=None, prefill_tokens_by_step=None):
        self.scheduler = FakeScheduler()
        self.script = list(script)
        # {seq_id: 前缀命中块数}，供 allocate 上报。
        self.cached_blocks = cached_blocks or {}
        # 每步的 prefill_tokens 返回值（默认全 0，即纯 decode）；
        # 供 test_steady_state_excludes_intervals_polluted_by_same_step_prefill
        # 模拟"decode 与另一序列的预填充共享同一次 model forward"。
        self.prefill_tokens_by_step = list(prefill_tokens_by_step or [])
        self._next_id = 0

    def add_request(self, prompt, sampling_params):
        seq = FakeSeq(self._next_id)
        self._next_id += 1
        self.scheduler.waiting.append(seq)

    def is_finished(self) -> bool:
        return not self.script

    def step(self):
        batch = self.script.pop(0)
        # 首步把 waiting 的序列搬进 running（经 allocate），模拟真实调度。
        while self.scheduler.waiting:
            seq = self.scheduler.waiting.popleft()
            self.scheduler.block_manager.allocate(
                seq, self.cached_blocks.get(seq.seq_id, 0)
            )
            self.scheduler.running.append(seq)
        # 真实 postprocess 每步把本步 token 数累加进 num_cached_tokens，
        # 事后快照因此读不到命中数——这里如实复现该覆盖行为。
        for seq in self.scheduler.running:
            seq.num_cached_tokens += 1
        outputs = []
        for seq_id, num_tokens, finish in batch:
            outputs.append((seq_id, [0] * num_tokens, finish))
            if finish is not None:
                for seq in list(self.scheduler.running):
                    if seq.seq_id == seq_id:
                        self.scheduler.running.remove(seq)
        return outputs, self.prefill_tokens_by_step.pop(0) if self.prefill_tokens_by_step else 0, len(batch)


def test_ttft_measured_from_submit_to_first_token():
    # 时钟：start=0，提交=1，第一步末=4，第二步末=6，收尾=6
    clock = FakeClock([0.0, 1.0, 4.0, 6.0, 6.0])
    engine = FakeEngine([[(0, 1, None)], [(0, 1, "length")]])
    run = run_with_latency(engine, ["hi"], object(), clock=clock)
    seq = run.seqs[0]
    assert seq.ttft_s == pytest.approx(3.0)      # 4 - 1
    assert seq.tpot_mean_s == pytest.approx(2.0)  # 6 - 4
    assert seq.num_output_tokens == 2
    assert seq.finish_reason == "length"


def test_multi_token_step_spreads_uniformly():
    """一步产出 4 个 token 时按 (本步末 − 上次记账)/4 均摊，首个即首字。"""
    clock = FakeClock([0.0, 0.0, 4.0, 4.0])
    engine = FakeEngine([[(0, 4, "length")]])
    run = run_with_latency(engine, ["hi"], object(), clock=clock)
    seq = run.seqs[0]
    assert seq.ttft_s == pytest.approx(1.0)       # 首 token 落在 1.0
    assert seq.tpot_mean_s == pytest.approx(1.0)  # 后三个间隔均为 1.0
    assert seq.tpot_p50_s == pytest.approx(1.0)
    assert seq.num_output_tokens == 4


def test_single_token_output_has_no_tpot():
    clock = FakeClock([0.0, 0.0, 2.0, 2.0])
    engine = FakeEngine([[(0, 1, "stop")]])
    run = run_with_latency(engine, ["hi"], object(), clock=clock)
    seq = run.seqs[0]
    assert seq.ttft_s == pytest.approx(2.0)
    assert seq.tpot_mean_s is None
    assert seq.tpot_p50_s is None


def test_per_sequence_attribution_is_independent():
    """两条序列各自记账：晚出首字的那条 TTFT 更大，TPOT 互不串。"""
    # 时钟：start=0, 提交0=0, 提交1=0, 步末 1/2/3, 收尾
    clock = FakeClock([0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 3.0])
    engine = FakeEngine([
        [(0, 1, None)],                       # 只有 seq0 出首字
        [(0, 1, None), (1, 1, None)],         # seq1 首字在第二步
        [(0, 1, "length"), (1, 1, "length")],
    ])
    run = run_with_latency(engine, ["a", "b"], object(), clock=clock)
    first, second = run.seqs
    assert first.ttft_s == pytest.approx(1.0)
    assert second.ttft_s == pytest.approx(2.0)
    assert first.tpot_mean_s == pytest.approx(1.0)
    assert second.tpot_mean_s == pytest.approx(1.0)
    assert first.num_output_tokens == 3
    assert second.num_output_tokens == 2


def test_prefix_hit_taken_at_allocate_not_after_step():
    """命中数在 allocate 瞬间取；step 后 num_cached_tokens 已被累加覆盖。"""
    clock = FakeClock([0.0] * 8)
    engine = FakeEngine([[(0, 1, None)], [(0, 1, "length")]], cached_blocks={0: 2})
    run = run_with_latency(engine, ["hi"], object(), clock=clock)
    assert run.seqs[0].num_cached_tokens == 512      # 2 块 × 256
    assert run.summary()["cached_tokens"] == 512


def test_probe_restores_original_allocate():
    """探针必须在退出后还原 allocate，避免污染同进程后续运行。"""
    engine = FakeEngine([[(0, 1, "stop")]])
    original = engine.scheduler.block_manager.allocate
    run_with_latency(engine, ["hi"], object(), clock=FakeClock([0.0] * 8))
    assert engine.scheduler.block_manager.allocate == original


def test_cold_start_reports_zero_prefix_hit():
    engine = FakeEngine([[(0, 1, "stop")]])
    run = run_with_latency(engine, ["hi"], object(), clock=FakeClock([0.0] * 8))
    assert run.seqs[0].num_cached_tokens == 0


def test_summary_aggregates_only_defined_values():
    # start, 提交0, 提交1, 步末 1/2, 收尾
    clock = FakeClock([0.0, 0.0, 0.0, 1.0, 2.0, 2.0])
    engine = FakeEngine([
        [(0, 1, None), (1, 1, "stop")],   # seq1 只出一个 token，无 TPOT
        [(0, 1, "length")],
    ])
    run = run_with_latency(engine, ["a", "b"], object(), clock=clock)
    summary = run.summary()
    assert summary["num_seqs"] == 2
    assert summary["num_steps"] == 2
    assert summary["output_tokens"] == 3
    # 只有 seq0 有 TPOT，均值即其本身
    assert summary["tpot_mean_s"] == pytest.approx(1.0)
    assert summary["ttft_mean_s"] == pytest.approx(1.0)


def test_steady_state_excludes_intervals_polluted_by_later_prefill():
    """后到序列的预填充步夹在先到序列的两 token 之间时，稳态 TPOT 必须把它排除。

    seq0 第 1 步就出首字，随后两步在等 seq1 预填充（间隔 10 秒），
    seq1 在第 4 步才出首字。整段 TPOT 会被那两步拖高，稳态 TPOT 不该受影响。
    """
    # start, 提交0, 提交1, 步末 1/2/3/4/5, 收尾
    clock = FakeClock([0.0, 0.0, 0.0, 1.0, 11.0, 21.0, 22.0, 23.0, 23.0])
    engine = FakeEngine([
        [(0, 1, None)],                        # seq0 首字 @1
        [(0, 1, None)],                        # seq1 还在预填充，seq0 干等 @11
        [(0, 1, None)],                        # 同上 @21
        [(0, 1, None), (1, 1, None)],          # seq1 首字 @22
        [(0, 1, "length"), (1, 1, "length")],  # 稳态段 @23
    ])
    run = run_with_latency(engine, ["a", "b"], object(), clock=clock)
    seq0 = run.seqs[0]
    # 整段 TPOT 含两个 10 秒的等待
    assert seq0.tpot_mean_s == pytest.approx((10 + 10 + 1 + 1) / 4)
    # 稳态起点为 seq1 首字时刻 22.0，只剩 @23 那一个间隔
    assert seq0.tpot_steady_mean_s == pytest.approx(1.0)
    assert run.summary()["tpot_steady_mean_s"] == pytest.approx(1.0)


def test_steady_state_excludes_intervals_polluted_by_same_step_prefill():
    """固定池分批错开入场时，与新序列预填充共享同一步的 token 也要从稳态排除。

    仅按「首字时刻」过滤（steady_from）在这种场景下不够：seq2 迟迟没有被
    调度（池里暂时腾不出整段预填充所需的块），直到 seq0/seq1 部分完成后才
    获准预填充；seq2 的预填充与 seq0 的 decode 共享同一次 model forward，
    落在 seq0 已经过了 steady_from 的区间里，仅按时刻过滤看不出来
    （2026-07-28 block_size=16 迁移的场景 C 重测中实测复现过这个问题，
    TPOT 被拖高约 10 倍，见 results/stage4-paged-eviction-block16.md 第五节）。
    """
    # start, 提交0/1/2, 步末 1/2/3/4/5, 收尾
    clock = FakeClock([0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 13.0, 14.0, 14.0])
    engine = FakeEngine(
        [
            [(0, 1, None), (1, 1, None)],           # step1: seq0/seq1 首字，纯 decode
            [(0, 1, None), (1, 1, "stop")],          # step2: 纯 decode，seq1 结束
            [(0, 1, None)],                          # step3: seq0 decode，但混有 seq2 的预填充
            [(0, 1, None), (2, 1, None)],             # step4: seq0 decode + seq2 首字，同一步预填充
            [(0, 1, "length"), (2, 1, "stop")],       # step5: 纯 decode，干净
        ],
        prefill_tokens_by_step=[0, 0, 5, 3, 0],
    )
    run = run_with_latency(engine, ["a", "b", "c"], object(), clock=clock)
    seq0 = next(s for s in run.seqs if s.seq_id == 0)
    # 整段 TPOT 含被污染的 10 秒间隔
    assert seq0.tpot_mean_s == pytest.approx((1.0 + 1.0 + 10.0 + 1.0) / 4)
    # 稳态起点是 seq2 首字时刻 13.0；仅按时刻过滤会把 dt=10.0 那个被污染的
    # 间隔也算进去（token_t 恰好等于 steady_from），必须额外按污染标记排除。
    assert seq0.tpot_steady_mean_s == pytest.approx(1.0)
    assert run.summary()["tpot_steady_mean_s"] == pytest.approx(1.0)


def test_steady_state_is_none_when_no_interval_survives():
    """全部序列同步出首字且只出一个 token 时，稳态段为空而非 0。"""
    clock = FakeClock([0.0] * 8)
    engine = FakeEngine([[(0, 1, "stop")]])
    run = run_with_latency(engine, ["a"], object(), clock=clock)
    assert run.seqs[0].tpot_steady_mean_s is None
    assert run.summary()["tpot_steady_mean_s"] is None


def test_sampling_params_length_mismatch_rejected():
    engine = FakeEngine([])
    with pytest.raises(ValueError):
        run_with_latency(engine, ["a", "b"], [object()])


def test_percentile_uses_nearest_rank():
    values = [1.0, 2.0, 3.0, 4.0]
    assert percentile(values, 50) == 2.0
    assert percentile(values, 99) == 4.0
    assert percentile(values, 1) == 1.0
    assert percentile([], 50) is None
