from benchmarks.needle_probe import (
    build_passkey_prompt, extract_passkey, score_retrieval, QUESTION, aggregate_grid,
)


class WhitespaceTokenizer:
    """按空白切词的假 tokenizer，用于离线测长度逻辑，不依赖模型。"""
    def encode(self, text: str) -> list[int]:
        return list(range(len(text.split())))


def test_prompt_hits_target_length_within_filler_granularity():
    """总 token 数落在目标 ±一句 filler 的粒度内。"""
    tok = WhitespaceTokenizer()
    filler = "word " * 10  # 10 词一句
    prompt = build_passkey_prompt(tok, 200, 0.5, "0123456789", filler=filler.strip())
    n = len(tok.encode(prompt))
    assert abs(n - 200) <= len(tok.encode(filler.strip())) + len(tok.encode(QUESTION))


def test_passkey_sits_near_target_depth():
    """passkey 出现在文本约 50% 处（±15% 容差）。"""
    tok = WhitespaceTokenizer()
    filler = " ".join(["word"] * 10)
    prompt = build_passkey_prompt(tok, 400, 0.5, "0123456789", filler=filler)
    idx = prompt.index("0123456789")
    frac = idx / len(prompt)
    assert 0.35 <= frac <= 0.65


def test_prompt_ends_with_question():
    tok = WhitespaceTokenizer()
    prompt = build_passkey_prompt(tok, 100, 0.1, "0123456789", filler="word word")
    assert prompt.rstrip().endswith(QUESTION.rstrip())


def test_extract_passkey_first_digit_run():
    assert extract_passkey("The passkey is 0123456789.") == "0123456789"
    assert extract_passkey("no digits here") is None
    assert extract_passkey("a 42 then 99") == "42"


def test_score_retrieval_exact_match_only():
    assert score_retrieval("The passkey is 0123456789", "0123456789") is True
    assert score_retrieval("The passkey is 012345678", "0123456789") is False
    assert score_retrieval("", "0123456789") is False


def test_aggregate_grid_merges_configs_and_preserves_non_oom_errors():
    """聚合配置；只有真实 OOM 记 oom，其他失败可审计地保留为 error。"""
    results = {
        "fp16": {"cells": [
            {"length": 2048, "depth": 0.5, "accuracy": 1.0, "status": "ok"},
            {"length": 16384, "depth": 0.5, "accuracy": None,
             "status": "oom:OutOfMemoryError('CUDA out of memory')"},
            {"length": 32768, "depth": 0.5, "accuracy": None,
             "status": "oom:AssertionError()"},
        ]},
        "w8a8_int8kv": {"cells": [
            {"length": 2048, "depth": 0.5, "accuracy": 0.8, "status": "ok"},
            {"length": 16384, "depth": 0.5, "accuracy": 0.6, "status": "ok"},
        ]},
    }
    grid = aggregate_grid(results)
    assert grid["fp16"][(2048, 0.5)] == 1.0
    assert grid["fp16"][(16384, 0.5)] == "oom"
    assert grid["fp16"][(32768, 0.5)] == "error"
    assert grid["w8a8_int8kv"][(16384, 0.5)] == 0.6
