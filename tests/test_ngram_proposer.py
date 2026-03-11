import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from myvllm.engine.ngram_proposer import NgramProposer


def test_longest_suffix_match_copies_continuation():
    p = NgramProposer(k=3, ngram_max=3, ngram_min=2)
    # 后缀 [7,8] 曾出现在 index 1，其后是 9,10,11
    tokens = [0, 7, 8, 9, 10, 11, 5, 6, 7, 8]
    assert p.propose(tokens) == [9, 10, 11]


def test_prefers_longer_ngram_then_falls_back():
    p = NgramProposer(k=2, ngram_max=3, ngram_min=2)
    # 3-gram [4,7,8] 无历史匹配；退到 2-gram [7,8] 命中 index 1 → 9,10
    tokens = [0, 7, 8, 9, 10, 11, 4, 7, 8]
    assert p.propose(tokens) == [9, 10]


def test_no_match_returns_empty():
    p = NgramProposer(k=3, ngram_max=3, ngram_min=2)
    assert p.propose([1, 2, 3, 4, 5]) == []


def test_too_short_returns_empty():
    p = NgramProposer(k=3, ngram_max=3, ngram_min=2)
    assert p.propose([1]) == []


def test_k_caps_draft_length():
    p = NgramProposer(k=2, ngram_max=2, ngram_min=2)
    tokens = [0, 1, 2, 3, 4, 5, 6, 1, 2]  # 后缀 [1,2] 命中 index 1 → 之后 3,4,5...，取前 2
    assert p.propose(tokens) == [3, 4]


def test_most_recent_occurrence_wins():
    p = NgramProposer(k=1, ngram_max=2, ngram_min=2)
    # 后缀 [1,2] 在 index 0 和 index 3 都出现；应取最近的 index 3 → 后随 8
    tokens = [1, 2, 7, 1, 2, 8, 9, 1, 2]
    assert p.propose(tokens) == [8]
