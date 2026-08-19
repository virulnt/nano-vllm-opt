"""论文 workload 与测量口径的入口测试（P3）。

三件事：

1. **采样链与作者一致**：RNG 调用顺序、原地打乱、模板、整窗口缩减的前缀性质；
2. **Trace A 的伪文本按字符切**，且"16 个单字符词"不等于 16 个 tokenizer token；
3. **测量口径正确**：离线批驱动的 TTFT 起点、按请求下标切 warmup、零基线格不再被
   汇总层吞掉（缺陷 D3）、到期请求按完成时刻释放（缺陷 D2）。

**纯 fixture 测试不算数据复现**（Gate P3）：本文件用合成语料验证方法，真实 QuALITY /
WikiQA / Trace A 的下载与运行身份由 benchmark 运行时的 manifest 负责。需要真实 Trace A
快照的用例标 ``optional``，快照不在就跳过，不用别的数据顶替。
"""

import sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from myvllm.engine.block_manager import Block
from tests.benchmarks.bench_prefix_cache import classify_comparison, compare_policies
from tests.benchmarks.paper_bench import (
    PAPER_POLICIES,
    _make_paper_free_block_queue,
    paper_oracle_reuse_tokens,
    paper_request_fingerprint,
    paper_working_set_blocks,
    run_paper_group,
    shareable_block_count,
)
from tests.benchmarks.paper_workloads import (
    PAPER_COLD_START,
    PAPER_QA_WINDOW_SIZE,
    PAPER_QA_WINDOWS,
    PAPER_SEED,
    TRACE_A_DEFAULT_PATH,
    append_random_question,
    block_to_tokens,
    build_quality_requests,
    build_trace_a_requests,
    build_wikiqa_requests,
    distribution_shift_sampling,
    fingerprint_prompts,
    load_trace_a_records,
    power_law_with_hotspot,
    scaled_warmup,
    trace_a_pseudo_text,
    warmup_split,
)
from tests.benchmarks.steploop import run_offline_batches


def _paper_tokenizer():
    """§11.5 固定的本机 tokenizer；产物不在就跳过，不换一个凑数。"""
    transformers = pytest.importorskip("transformers")
    model_dir = Path.home() / "huggingface" / "w8a8-controlled-llmc-scale-a0.8" / "gptq-a0.8"
    if not model_dir.exists():
        pytest.skip(f"tokenizer 不在：{model_dir}")
    return transformers.AutoTokenizer.from_pretrained(str(model_dir))


def _corpus(num_docs: int = 40, questions_per_doc: int = 3) -> dict[str, list[str]]:
    """合成语料：文档内容与 question 都可区分，便于断言模板与顺序。"""
    return {
        f"doc-{i:03d} " + "x" * (10 + i): [f"q{i:03d}-{j}" for j in range(questions_per_doc)]
        for i in range(num_docs)
    }


# --- 采样链 ---------------------------------------------------------------------


def test_wikiqa_consumes_the_dead_rng_call_but_quality_does_not():
    """WikiQA 采样前那次被丢弃的 ``power_law_with_hotspot`` 真的改变了样本序列。

    删掉这个"无用调用"再宣称同 seed 等价是错的——这条就是用来钉死它的。
    """
    corpus = _corpus()
    quality = build_quality_requests(corpus, windows=1)
    wikiqa = build_wikiqa_requests(corpus, windows=1)

    assert quality.prompts != wikiqa.prompts, (
        "同 seed、同语料、同窗口数下两者必须不同，否则空转调用没生效"
    )
    assert quality.notes["dead_rng_call"] is False
    assert wikiqa.notes["dead_rng_call"] is True


def test_scaling_by_whole_windows_is_a_prefix_of_the_full_run():
    """整窗口缩减 = 跑满时的前 N 个窗口。缩减规则的正确性全靠这条。"""
    corpus = _corpus()
    full = build_quality_requests(corpus, windows=3, window_size=8)
    short = build_quality_requests(corpus, windows=1, window_size=8)

    assert short.prompts == full.prompts[: len(short.prompts)]
    assert len(short.prompts) == 8 and len(full.prompts) == 24


def test_a_scaled_list_records_the_paper_scale_it_came_from():
    corpus = _corpus()
    scaled = build_quality_requests(corpus, windows=1)

    assert scaled.is_scaled is True
    assert scaled.scaled_from == PAPER_QA_WINDOWS * PAPER_QA_WINDOW_SIZE == 3072
    fields = scaled.manifest_fields()
    assert fields["scaled"] is True and fields["scaled_from"] == 3072
    assert fields["num_requests"] == PAPER_QA_WINDOW_SIZE
    assert fields["seed"] == PAPER_SEED


def test_distribution_shift_sampling_shuffles_its_input_in_place():
    """原地打乱是分布漂移的来源；换成打乱副本会静默换掉整个 workload。"""
    np.random.seed(PAPER_SEED)
    data = [f"d{i}" for i in range(20)]
    before = list(data)

    distribution_shift_sampling(data, total_length=4, window_size=4)

    assert data != before, "输入列表必须被原地重排"
    assert sorted(data) == sorted(before), "只能是重排，不能增删"


def test_power_law_with_hotspot_returns_whole_windows():
    np.random.seed(PAPER_SEED)
    data = [f"d{i}" for i in range(30)]
    out = power_law_with_hotspot(data, total_length=90, window_size=30)
    assert len(out) == 90


def test_the_prompt_template_is_doc_space_question():
    corpus = {"DOC": ["QA", "QB"]}
    appended = append_random_question(["DOC", "DOC"], corpus)
    assert all(p.startswith("DOC ") for p in appended)
    assert all(p[4:] in ("QA", "QB") for p in appended)


def test_sampling_a_document_without_questions_is_an_error_not_a_silent_skip():
    with pytest.raises(KeyError):
        append_random_question(["missing"], {"other": ["q"]})


def test_the_same_seed_reproduces_the_same_request_list():
    corpus = _corpus()
    first = build_quality_requests(corpus, windows=1)
    second = build_quality_requests(_corpus(), windows=1)
    assert first.fingerprint == second.fingerprint
    assert first.prompts == second.prompts


def test_a_different_seed_gives_a_different_request_list():
    corpus = _corpus()
    a = build_quality_requests(corpus, windows=1, seed=PAPER_SEED)
    b = build_quality_requests(_corpus(), windows=1, seed=PAPER_SEED + 1)
    assert a.fingerprint != b.fingerprint


def test_the_fingerprint_separates_lists_that_only_differ_by_a_boundary():
    """带长度前缀再哈希，避免 ``["ab", "c"]`` 与 ``["a", "bc"]`` 撞指纹。"""
    assert fingerprint_prompts(["ab", "c"]) != fingerprint_prompts(["a", "bc"])


def test_wikiqa_defaults_to_the_substituted_corpus_lineage():
    """作者原语料已下架，默认血缘必须显式标成"替代语料"，不能默认冒充 source。"""
    wikiqa = build_wikiqa_requests(_corpus(), windows=1)
    assert wikiqa.lineage == "substituted_corpus"
    assert wikiqa.notes["original_corpus_unavailable"] is True
    with pytest.raises(ValueError):
        build_wikiqa_requests(_corpus(), windows=1, lineage="whatever")


# --- Trace A --------------------------------------------------------------------


def test_the_same_block_hash_always_expands_to_the_same_text():
    """前缀命中就靠这条：同一个匿名 hash 必须恒得同一段文本。"""
    assert block_to_tokens(4242) == block_to_tokens(4242)
    assert block_to_tokens(4242) != block_to_tokens(4243)


def test_block_text_is_sixteen_single_character_words_from_b_to_z():
    words = block_to_tokens(7).split(" ")
    assert len(words) == 16
    assert all(len(w) == 1 and "b" <= w <= "z" for w in words)


def test_the_pseudo_text_is_chopped_by_characters_not_by_a_whole_block():
    """末尾切的是 16 个**字符**；一个 block 展开后有 31 个字符，因此切不掉整块。"""
    hash_ids = [1, 2, 3]
    joined = " ".join(block_to_tokens(h) for h in hash_ids)
    text = trace_a_pseudo_text(hash_ids)

    assert text == joined[:-16]
    assert len(joined) - len(text) == 16
    assert len(joined) == 3 * 31 + 2, "每块 31 字符，块间各一个空格"


def test_two_requests_sharing_a_prefix_share_the_pseudo_text_prefix():
    shared = [10, 11, 12]
    a = trace_a_pseudo_text(shared + [20])
    b = trace_a_pseudo_text(shared + [21])
    common = " ".join(block_to_tokens(h) for h in shared)
    assert a.startswith(common) and b.startswith(common)


@pytest.mark.optional
def test_the_real_trace_a_snapshot_has_the_paper_request_count():
    """真实快照的运行身份。快照不在就跳过，不用别的 trace 顶替。"""
    if not TRACE_A_DEFAULT_PATH.exists():
        pytest.skip(f"Trace A 快照不存在：{TRACE_A_DEFAULT_PATH}")
    records = load_trace_a_records()
    assert len(records) == 43_058, f"论文口径是 43,058 条，实际 {len(records)}"

    scaled = build_trace_a_requests(records, limit=64)
    assert len(scaled.prompts) == 64 and scaled.scaled_from == 43_058
    assert scaled.is_scaled is True
    assert scaled.lineage == "source"


@pytest.mark.optional
def test_pseudo_text_block_boundaries_align_with_real_tokenizer_blocks():
    """按真实 tokenizer 核对，不靠"16 个单字符词就是 16 个 token"这种字面推断。

    实测（Qwen3-4B tokenizer）：单字符词恰好各占一个 token，因此 k 个 block 拼起来
    正好是 ``16k`` 个 token，**匿名 trace 的块边界与引擎的块边界精确重合**。这条成立
    才能说 Trace A 的 ``hash_ids`` 结构在本项目里被如实复现；不成立的话命中量就不能
    与 trace 自带的块数对齐，得另立口径。
    """
    tokenizer = _paper_tokenizer()
    count = lambda s: len(tokenizer(s, add_special_tokens=False)["input_ids"])

    assert count(block_to_tokens(123)) == 16
    for k in (2, 3, 5):
        joined = " ".join(block_to_tokens(100 + i) for i in range(k))
        assert count(joined) == 16 * k, f"{k} 块应恰好是 {16 * k} 个 token"


@pytest.mark.optional
def test_the_trailing_char_slice_costs_exactly_half_a_block():
    """``[:-16]`` 切掉的是 16 个**字符** = 8 个单字符词 = **8 个 token**，正好半块。

    后果是尾块只剩 8 个 token，永远处于未封闭状态，因此不参与前缀共享——一条 k 块的
    请求实际只有 ``k - 1`` 块可被后续请求命中。这不是缺陷而是作者的既定行为，
    :func:`shareable_block_count` 对未对齐 prompt 的处理正好覆盖它。
    """
    tokenizer = _paper_tokenizer()
    count = lambda s: len(tokenizer(s, add_special_tokens=False)["input_ids"])

    for k in (1, 3, 5):
        ids = [100 + i for i in range(k)]
        joined = " ".join(block_to_tokens(h) for h in ids)
        sliced = trace_a_pseudo_text(ids)
        assert count(joined) - count(sliced) == 8, "切片恰好少 8 个 token"
        assert count(sliced) == 16 * k - 8
        assert shareable_block_count(count(sliced), 16) == k - 1


# --- warmup 与规模记账 -----------------------------------------------------------


def test_warmup_is_sliced_by_request_index_not_batch_index():
    warmup, counted = warmup_split(num_requests=100, warmup_requests=20)
    assert (warmup, counted) == (20, 80)


def test_a_warmup_window_that_eats_every_request_is_an_error():
    with pytest.raises(ValueError):
        warmup_split(num_requests=20, warmup_requests=20)


def test_scaling_the_trace_also_scales_the_warmup_window():
    """缩总量却不缩 warmup，统计段的 cache 热度就与论文不可比。"""
    local = scaled_warmup(total_original=43_058, warmup_original=PAPER_COLD_START, total_local=4_306)
    assert local == pytest.approx(2_000, abs=2)
    _, counted = warmup_split(num_requests=4_306, warmup_requests=local)
    assert counted > 0


def test_scaled_warmup_never_eats_the_whole_local_run():
    assert scaled_warmup(total_original=100, warmup_original=99, total_local=10) <= 9


# --- 离线批驱动 ------------------------------------------------------------------


class _FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, delta: float) -> None:
        self.now += delta


class _FakeEngine:
    """每步给每条在跑序列产出 1 个 token；本步新入场的序列算作预填充。"""

    def __init__(self, clock, step_s=1.0, max_tokens=1):
        self.clock = clock
        self.step_s = step_s
        self.max_tokens = max_tokens
        self.scheduler = SimpleNamespace(waiting=deque(), block_manager=None)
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


def test_offline_batches_do_not_overlap_so_ttft_carries_no_cross_batch_queueing():
    """论文主实验的关键性质：批与批不重叠，TTFT 里没有排队。

    开环驱动下，第二条请求会等第一条的 step 结束才入场，那段排队进 TTFT；离线批
    驱动下每条请求的计时起点是**它自己那批的提交时刻**，因此三条请求 TTFT 相同。
    """
    clock = _FakeClock()
    engine = _FakeEngine(clock, step_s=1.0, max_tokens=1)

    run = run_offline_batches(engine, [[1], [2], [3]], [None, None, None], batch_size=1, clock=clock)

    records = run.request_records()
    assert [r["batch_index"] for r in records] == [0, 1, 2]
    assert [r["ttft_s"] for r in records] == [pytest.approx(1.0)] * 3
    assert run.wall_s == pytest.approx(3.0)


def test_one_output_token_per_request_is_what_the_driver_produces():
    clock = _FakeClock()
    engine = _FakeEngine(clock, step_s=1.0, max_tokens=1)
    run = run_offline_batches(engine, [[1], [2]], [None, None], batch_size=1, clock=clock)
    assert [r["num_output_tokens"] for r in run.request_records()] == [1, 1]
    assert run.decode_tokens == 0, "每条只出一个 token 时不存在纯 decode 步"
    assert run.prefill_tokens == 2


def test_warmup_prefill_is_excluded_only_at_a_batch_boundary():
    clock = _FakeClock()
    run = run_offline_batches(
        _FakeEngine(clock, step_s=1.0, max_tokens=1),
        [[1], [2], [3], [4]],
        [None] * 4,
        batch_size=2,
        clock=clock,
    )
    assert run.prefill_tokens_by_batch == [2, 2]
    assert run.measured_prefill_tokens(skip_requests=2) == 2
    with pytest.raises(ValueError, match="batch 边界"):
        run.measured_prefill_tokens(skip_requests=1)


def test_a_bigger_batch_submits_every_request_in_it_at_once():
    clock = _FakeClock()
    engine = _FakeEngine(clock, step_s=1.0, max_tokens=1)
    run = run_offline_batches(engine, [[1], [2], [3], [4]], [None] * 4, batch_size=2, clock=clock)
    assert [r["batch_index"] for r in run.request_records()] == [0, 0, 1, 1]
    assert run.wall_s == pytest.approx(2.0), "两批各一步"


def test_mean_ttft_is_the_paper_metric_and_skips_warmup_by_request_index():
    clock = _FakeClock()
    # 每批步长递增：第 k 批的 TTFT = 1 + k
    engine = _FakeEngine(clock, step_s=1.0, max_tokens=1)
    run = run_offline_batches(engine, [[1], [2], [3], [4]], [None] * 4, batch_size=1, clock=clock)

    assert run.mean_ttft_s() == pytest.approx(1.0)
    assert run.mean_ttft_s(skip_requests=2) == pytest.approx(1.0)
    assert run.mean_ttft_s(skip_requests=4) is None, "统计段为空时不编造一个数"


def test_offline_driver_rejects_a_non_positive_batch_size():
    clock = _FakeClock()
    with pytest.raises(ValueError):
        run_offline_batches(_FakeEngine(clock), [[1]], [None], batch_size=0, clock=clock)


def test_paper_default_policies_include_dbl_without_exposing_a_production_policy():
    assert PAPER_POLICIES == ("lru", "dbl", "arc")
    blocks = [Block(i) for i in range(4)]
    queue = _make_paper_free_block_queue("dbl", blocks)
    assert queue.stats()["policy"] == "dbl"

    ids = []
    for h in range(4):
        block_id = queue.pop_victim(h)
        blocks[block_id].hash = 100 + h
        blocks[block_id].last_accessed = float(h)
        queue.append(block_id)
        ids.append(block_id)
    assert queue.stats()["a1in_size"] == 4

    queue.remove(ids[0])
    queue.append(ids[0])
    assert queue.stats()["am_size"] == 1, "作者 DBL 的命中块应从 A1in 进入 Am"


def test_dbl_duplicate_merge_preserves_partition_without_faking_a_hit():
    blocks = [Block(i) for i in range(2)]
    queue = _make_paper_free_block_queue("dbl", blocks)
    block_id = queue.pop_victim(1)
    blocks[block_id].hash = 101
    queue.append(block_id)

    queue.claim_for_merge(block_id)
    queue.append(block_id)
    stats = queue.stats()
    assert stats["a1in_size"] == 1 and stats["am_size"] == 0
    assert stats["a1out_size"] == 0 and stats["amout_size"] == 0


def test_offline_driver_rejects_mismatched_sampling_params():
    clock = _FakeClock()
    with pytest.raises(ValueError):
        run_offline_batches(_FakeEngine(clock), [[1], [2]], [None], clock=clock)


# --- 汇总口径（缺陷 D3）----------------------------------------------------------


def _row(policy: str, *, capture: float) -> dict:
    """一格最小可判定的 GPU 结果行；只填 ``cell_is_valid`` / 配对检查要读的字段。"""
    return {
        "policy": policy,
        "workload": "quality",
        "pressure": 2.0,
        "status": "ok",
        "preemptions": 0,
        "kv_blocks": 4340,
        "trace_fingerprint": "f0",
        "reuse_capture_ratio": capture,
        "prefill_residual_tokens": 0,
        "num_requests_submitted": 512,
    }


def test_a_zero_loss_baseline_cell_is_still_judged_not_dropped():
    """D3：LRU 满分、ARC 让出一截——旧口径按相对降幅算是 0/0，整格被丢掉。"""
    rows = [_row("lru", capture=1.0), _row("arc", capture=0.9)]
    comparison = compare_policies(rows, baseline="lru", candidate="arc")

    assert len(comparison) == 1
    entry = comparison[0]
    assert entry["capture_delta"] == pytest.approx(-0.1)

    verdict = classify_comparison(comparison)
    assert verdict["verdict"] == "observed_regression", verdict
    assert verdict["cells"] == 1


def test_a_zero_loss_baseline_cell_with_no_concession_reads_as_no_effect():
    rows = [_row("lru", capture=1.0), _row("arc", capture=1.0)]
    verdict = classify_comparison(compare_policies(rows, baseline="lru", candidate="arc"))
    assert verdict["verdict"] == "no_effect"
    assert verdict["cells"] == 1


def test_an_invalid_cell_never_counts_as_neutral():
    rows = [
        _row("lru", capture=1.0),
        {**_row("arc", capture=0.9), "preemptions": 50},
    ]
    comparison = compare_policies(rows, baseline="lru", candidate="arc")
    assert comparison[0]["valid"] is False
    assert classify_comparison(comparison)["verdict"] == "no_valid_cell"


# --- oracle 口径（论文 prompt 不按块对齐）------------------------------------------


def test_shareable_block_count_drops_the_last_full_block_only_when_aligned():
    """对齐时被排除的是最后一个完整块，不对齐时被排除的是未封闭尾块。

    这正是论文 prompt 与合成 trace 的差别：合成 trace 恒对齐，两种情形没区别；
    真实文本不对齐，按对齐口径算会让 oracle 系统性少一整块。
    """
    assert shareable_block_count(64, 16) == 3, "4 个完整块，最后一个不参与共享"
    assert shareable_block_count(70, 16) == 4, "4 个完整块全可共享，被排除的是 6 token 的尾块"
    assert shareable_block_count(16, 16) == 0
    assert shareable_block_count(5, 16) == 0
    assert shareable_block_count(0, 16) == 0


def test_same_batch_requests_cannot_reuse_unpublished_blocks():
    prompt = list(range(64))
    assert paper_oracle_reuse_tokens([prompt, prompt], block_size=16, batch_size=2) == [0, 0]
    assert paper_oracle_reuse_tokens([prompt, prompt], block_size=16, batch_size=1) == [0, 48]


def test_the_paper_oracle_counts_the_last_full_block_of_an_unaligned_prompt():
    """与 ``prefix_trace.oracle_reuse_tokens`` 的关键差别，单独钉住。"""
    prompt = list(range(70))  # 4 个完整块 + 6 token 尾块
    oracle = paper_oracle_reuse_tokens([prompt, prompt], block_size=16)
    assert oracle == [0, 64], "第二条应复用全部 4 个完整块"


def test_an_aligned_prompt_never_shares_its_last_block():
    prompt = list(range(64))  # 恰好 4 块
    assert paper_oracle_reuse_tokens([prompt, prompt], block_size=16) == [0, 48]


def test_the_oracle_breaks_the_chain_at_the_first_mismatch():
    first = list(range(70))
    diverged = list(range(32)) + [999] * 38  # 前 2 块相同，第 3 块起不同
    assert paper_oracle_reuse_tokens([first, diverged], block_size=16) == [0, 32]


def test_only_earlier_requests_can_be_reused():
    later = list(range(70))
    assert paper_oracle_reuse_tokens([later], block_size=16) == [0]


def test_working_set_counts_distinct_closed_blocks():
    a = list(range(64))
    b = list(range(32)) + [999] * 32
    # a 贡献 4 块；b 与 a 共享前 2 块，另贡献 2 块
    assert paper_working_set_blocks([a, b], block_size=16) == 6


def test_the_token_fingerprint_separates_different_token_streams():
    assert paper_request_fingerprint([[1, 2, 3]]) != paper_request_fingerprint([[1, 2, 4]])
    assert paper_request_fingerprint([[1, 2], [3]]) != paper_request_fingerprint([[1], [2, 3]])
    assert paper_request_fingerprint([[1, 2, 3]]) == paper_request_fingerprint([[1, 2, 3]])


def test_run_paper_group_rejects_a_warmup_inside_a_batch():
    request_list = build_quality_requests(_corpus(), windows=1, window_size=4)
    with pytest.raises(ValueError, match="batch_size=2"):
        run_paper_group(
            request_list,
            model_path="/nonexistent",
            batch_size=2,
            warmup_requests=1,
        )


def test_run_paper_group_rejects_a_warmup_that_leaves_nothing_to_count():
    """规模缩减时 warmup 必须一起缩；统计段为空要在起引擎**之前**就报错。"""
    request_list = build_quality_requests(_corpus(), windows=1, window_size=4)
    with pytest.raises(ValueError):
        run_paper_group(
            request_list,
            model_path="/nonexistent",
            warmup_requests=len(request_list.prompts),
        )
