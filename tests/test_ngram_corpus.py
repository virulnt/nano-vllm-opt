import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from myvllm.engine.ngram_corpus import SharedNgramCorpus


def test_cross_sequence_hit_borrows_continuation_from_other_sequence():
    corpus = SharedNgramCorpus(k=2, ngram_max=3, ngram_min=2, max_entries=100)
    corpus.record([10, 20, 30, 40, 99, 98])  # 序列 A 的历史
    # 序列 B 自身从没出现过 [30, 40]，靠 A 记录的延续命中
    assert corpus.lookup([77, 78, 30, 40]) == [99, 98]


def test_prefers_longer_context_over_shorter():
    corpus = SharedNgramCorpus(k=1, ngram_max=3, ngram_min=2, max_entries=100)
    corpus.record([7, 8, 9, 200])   # 记 3-gram [7,8,9]->200（同时记 2-gram [8,9]->200）
    corpus.record([8, 9, 100])      # 单独的 2-gram 场景把 [8,9] 覆盖成 100，3-gram 不受影响
    # 查询后缀同时匹配 3-gram [7,8,9] 和已被覆盖的 2-gram [8,9]；应优先取未被覆盖的 3-gram
    assert corpus.lookup([0, 7, 8, 9]) == [200]


def test_bounded_size_evicts_oldest_when_over_capacity():
    corpus = SharedNgramCorpus(k=1, ngram_max=2, ngram_min=2, max_entries=2)
    corpus.record([1, 2, 100])   # 上下文 (1,2)
    corpus.record([3, 4, 200])   # 上下文 (3,4)；表大小=2，达到上限
    corpus.record([5, 6, 300])   # 上下文 (5,6)；插入第 3 个，应淘汰最旧的 (1,2)
    assert len(corpus) <= 2
    assert corpus.lookup([1, 2]) == []       # 被淘汰
    assert corpus.lookup([5, 6]) == [300]    # 最新的还在


def test_no_match_returns_empty():
    corpus = SharedNgramCorpus(k=2, ngram_max=3, ngram_min=2, max_entries=100)
    corpus.record([1, 2, 3, 4, 5])
    assert corpus.lookup([9, 9, 9]) == []


def test_continuation_capped_at_k():
    corpus = SharedNgramCorpus(k=2, ngram_max=2, ngram_min=2, max_entries=100)
    corpus.record([1, 2, 3, 4, 5, 6])
    assert corpus.lookup([1, 2]) == [3, 4]


def test_most_recent_record_overwrites_earlier_continuation():
    corpus = SharedNgramCorpus(k=1, ngram_max=2, ngram_min=2, max_entries=100)
    corpus.record([1, 2, 7])   # [1,2] -> 7
    corpus.record([1, 2, 8])   # 同一上下文再次出现，延续换成 8，应覆盖
    assert corpus.lookup([1, 2]) == [8]


def test_record_only_scans_bounded_tail_window():
    # record 会被高频调用（每个 decode step 一次），传入的是不断增长的完整
    # token_ids；不限窗口会导致每次调用都 O(序列长度) 全量重扫。只应登记
    # 尾部窗口内的位置，太靠前的旧上下文不登记。
    corpus = SharedNgramCorpus(k=1, ngram_max=2, ngram_min=2, max_entries=100, window=10)
    long_history = [5, 6, 999] + [0] * 50 + [7, 8, 888]
    corpus.record(long_history)
    assert corpus.lookup([7, 8]) == [888]   # 尾部窗口内，登记
    assert corpus.lookup([5, 6]) == []      # 超出窗口，不登记
