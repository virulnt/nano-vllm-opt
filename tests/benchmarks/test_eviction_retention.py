from argparse import ArgumentTypeError

import pytest

from tests.benchmarks.eviction_retention import (
    build_needle_prompt,
    build_needle_prompts,
    engine_kwargs_for,
    extract_needle_secret,
    needle_secret,
    parse_positive_int_list,
    retention_records,
)


class _Tokenizer:
    def apply_chat_template(self, messages, **_kwargs):
        return "<system>" + messages[0]["content"] + "<user>" + messages[1]["content"] + "<assistant>"

    def encode(self, text):
        return [ord(char) for char in text]


def test_needle_secrets_are_stable_six_digit_values():
    assert needle_secret(0) == needle_secret(0)
    assert needle_secret(0) != needle_secret(1)
    assert needle_secret(0) != needle_secret(0, seed=1)
    assert len(needle_secret(0)) == 6
    assert needle_secret(0).isdigit()


def test_build_needle_prompt_has_exact_requested_length_and_keeps_question_suffix():
    tokenizer = _Tokenizer()
    prompt = build_needle_prompt(tokenizer, secret="123456", prompt_tokens=1024)

    assert len(prompt) == 1024
    text = "".join(chr(token) for token in prompt)
    assert "123456" in text
    assert text.endswith("<assistant>")
    assert "What is the document retrieval code?" in text


def test_build_needle_prompts_assigns_a_distinct_secret_per_request():
    prompts, secrets = build_needle_prompts(_Tokenizer(), num_prompts=3, prompt_tokens=1024)

    assert len(prompts) == len(secrets) == 3
    assert len(set(secrets)) == 3
    assert all(len(prompt) == 1024 for prompt in prompts)


def test_build_needle_prompt_rejects_shorter_than_template():
    with pytest.raises(ValueError, match="小于 chat 模板"):
        build_needle_prompt(_Tokenizer(), secret="123456", prompt_tokens=8)


def test_extract_needle_secret_uses_the_last_standalone_six_digit_value():
    assert extract_needle_secret("first 111111, final 222222") == "222222"
    assert extract_needle_secret("only 12345") is None
    assert extract_needle_secret("1234567") is None


def test_retention_records_preserve_generation_and_score_exact_match():
    records = retention_records(
        [{"text": "The code is 654321", "token_ids": [1, 2]}, {"text": "I do not know", "token_ids": []}],
        ["654321", "123456"],
        prompt_tokens=8192,
    )

    assert [record["correct"] for record in records] == [True, False]
    assert records[0]["num_prompt_tokens"] == 8192
    assert records[0]["num_generated_tokens"] == 2


def test_engine_kwargs_only_enables_eviction_for_non_full_modes():
    assert engine_kwargs_for("full", None, 32) == {}
    assert engine_kwargs_for("score", 2048, 32) == {
        "kv_eviction_min_retained_tokens": 2048,
        "kv_eviction_strategy": "score",
        "kv_eviction_recent_window": 32,
    }
    with pytest.raises(ValueError, match="必须提供"):
        engine_kwargs_for("score", None, 32)


def test_parse_positive_int_list_rejects_invalid_and_duplicate_values():
    assert parse_positive_int_list("4096,2048", name="budgets") == [4096, 2048]
    for invalid in ("", "0", "2048,2048", "x"):
        with pytest.raises(ArgumentTypeError):
            parse_positive_int_list(invalid, name="budgets")
