import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest
from fastapi.testclient import TestClient

from myvllm.engine.async_llm_engine import StreamDelta
from myvllm.server.api_server import create_app, encode_chat

MODEL = os.environ.get("MYVLLM_TEST_MODEL", os.path.expanduser("~/huggingface/Qwen3-0.6B"))

needs_model = pytest.mark.skipif(
    not os.path.isdir(MODEL),
    reason="需要本地测试模型（MYVLLM_TEST_MODEL 可覆盖路径）",
)


class FakeTokenizer:
    # encode 长度 == 字符数，便于精确构造 prompt token 数
    def encode(self, s):
        return [ord(c) % 100 for c in s]

    def decode(self, ids):
        return "".join(chr(97 + i % 26) for i in ids)

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=True):
        assert add_generation_prompt
        return list(range(3 * len(messages)))


class FakeEngine:
    def __init__(self, deltas=None, max_model_len=64, speculative=False):
        self.tokenizer = FakeTokenizer()
        self.max_model_len = max_model_len
        self.speculative = speculative
        self.is_dead = False
        self.calls = []
        self.deltas = deltas or [
            StreamDelta(token_ids=[1, 2], text_delta="he", finish_reason=None),
            StreamDelta(token_ids=[3], text_delta="y", finish_reason="length"),
        ]

    async def generate(self, prompt, sampling_params):
        self.calls.append((prompt, sampling_params))
        for d in self.deltas:
            yield d


def make_client(**kwargs):
    engine = FakeEngine(**kwargs)
    return TestClient(create_app(engine, served_model="fake-model")), engine


def sse_events(resp):
    events = []
    for line in resp.iter_lines():
        if line.startswith("data: "):
            payload = line[len("data: ") :]
            events.append(payload if payload == "[DONE]" else json.loads(payload))
    return events


def test_completions_non_stream():
    client, engine = make_client()
    r = client.post(
        "/v1/completions",
        json={
            "prompt": "hi",
            "max_tokens": 8,
            "temperature": 0.5,
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "text_completion"
    assert body["choices"][0]["text"] == "hey"
    assert body["choices"][0]["finish_reason"] == "length"
    assert body["usage"] == {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}
    prompt, sp = engine.calls[0]
    assert prompt == [ord("h") % 100, ord("i") % 100]
    assert sp.max_tokens == 8
    assert sp.temperature == 0.5
    assert sp.top_p == 1.0
    assert sp.top_k == 0


def test_completions_prompt_token_ids_passthrough():
    client, engine = make_client()
    r = client.post("/v1/completions", json={"prompt": [5, 6, 7], "max_tokens": 4})
    assert r.status_code == 200
    prompt, _ = engine.calls[0]
    assert prompt == [5, 6, 7]


def test_completions_stream_sse():
    client, _ = make_client()
    with client.stream(
        "POST",
        "/v1/completions",
        json={
            "prompt": "hi",
            "max_tokens": 8,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    ) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        events = sse_events(r)
    assert events[-1] == "[DONE]"
    chunks = events[:-1]
    text_chunks = [c for c in chunks if c["choices"]]
    assert all(c["object"] == "text_completion" for c in chunks)
    assert "".join(c["choices"][0]["text"] for c in text_chunks) == "hey"
    assert text_chunks[-1]["choices"][0]["finish_reason"] == "length"
    usage_chunks = [c for c in chunks if not c["choices"]]
    assert len(usage_chunks) == 1
    assert usage_chunks[0]["usage"] == {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}


def test_chat_completions_non_stream():
    client, engine = make_client()
    r = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "hello"}],
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "chat.completion"
    msg = body["choices"][0]["message"]
    assert msg["role"] == "assistant"
    assert msg["content"] == "hey"
    assert body["choices"][0]["finish_reason"] == "length"
    prompt, sp = engine.calls[0]
    assert prompt == [0, 1, 2]  # apply_chat_template 的产物
    assert sp.max_tokens == 61  # chat 默认 1024，被 clamp 到 64 - 3


def test_chat_completions_stream_sse():
    client, _ = make_client()
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "hello"}],
            "stream": True,
        },
    ) as r:
        assert r.status_code == 200
        events = sse_events(r)
    assert events[-1] == "[DONE]"
    chunks = events[:-1]
    assert all(c["object"] == "chat.completion.chunk" for c in chunks)
    assert chunks[0]["choices"][0]["delta"].get("role") == "assistant"
    content = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
    assert content == "hey"
    assert chunks[-1]["choices"][0]["finish_reason"] == "length"


def test_max_tokens_clamped_to_context_budget():
    client, engine = make_client(max_model_len=64)
    r = client.post("/v1/completions", json={"prompt": "x" * 60, "max_tokens": 100})
    assert r.status_code == 200
    _, sp = engine.calls[0]
    assert sp.max_tokens == 4


def test_prompt_too_long_returns_400():
    client, _ = make_client(max_model_len=64)
    r = client.post("/v1/completions", json={"prompt": "x" * 70, "max_tokens": 4})
    assert r.status_code == 400
    assert r.json()["error"]["type"] == "invalid_request_error"


def test_unsupported_params_return_400():
    client, _ = make_client()
    for extra in ({"n": 2}, {"best_of": 2}, {"echo": True}):
        r = client.post("/v1/completions", json={"prompt": "hi", **extra})
        assert r.status_code == 400, extra
        assert "error" in r.json()


def test_non_positive_max_tokens_returns_400():
    client, _ = make_client()
    for bad in (0, -5):
        r = client.post("/v1/completions", json={"prompt": "hi", "max_tokens": bad})
        assert r.status_code == 400, bad
        assert r.json()["error"]["type"] == "invalid_request_error"
    # chat 的 max_tokens=0 不允许被 or 链静默换成默认值 1024
    r = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 0,
        },
    )
    assert r.status_code == 400


def test_greedy_with_speculative_is_accepted():
    """曾在此处 400；EAGLE-3 接入时 rejection_verify 加了确定性分支使贪心投机
    无损（2026-08-19 spec §3.2），入口拒绝随之解除，HTTP 层不应再单独拦一道。
    离线引擎的逐 token 正确性判据见
    tests/engine/test_async_engine.py::test_speculative_accepts_greedy_matches_non_speculative。
    """
    client, engine = make_client(speculative=True)
    r = client.post("/v1/completions", json={"prompt": "hi", "temperature": 0})
    assert r.status_code == 200
    assert engine.calls[-1][1].temperature == 0
    r = client.post("/v1/completions", json={"prompt": "hi", "temperature": 0.7})
    assert r.status_code == 200


def test_sampling_filters_are_passed_through():
    client, engine = make_client()
    r = client.post(
        "/v1/completions",
        json={
            "prompt": "hi",
            "top_p": 0.8,
            "top_k": 20,
            "min_p": 0.05,
            "presence_penalty": 1.5,
        },
    )
    assert r.status_code == 200
    sp = engine.calls[-1][1]
    assert (sp.top_p, sp.top_k, sp.min_p, sp.presence_penalty) == (0.8, 20, 0.05, 1.5)


def test_ignored_params_are_accepted():
    client, _ = make_client()
    r = client.post(
        "/v1/completions",
        json={"prompt": "hi", "stop": ["\n"], "seed": 42, "logprobs": 1},
    )
    assert r.status_code == 200


def test_batch_prompt_returns_400():
    client, _ = make_client()
    r = client.post("/v1/completions", json={"prompt": ["a", "b"]})
    assert r.status_code == 400
    assert "error" in r.json()


def test_ignore_eos_extension_passthrough():
    client, engine = make_client()
    r = client.post("/v1/completions", json={"prompt": "hi", "ignore_eos": True})
    assert r.status_code == 200
    _, sp = engine.calls[0]
    assert sp.ignore_eos is True


@pytest.mark.optional
@needs_model
def test_encode_chat_returns_plain_ints_with_real_tokenizer():
    # transformers 5.x 的 apply_chat_template(tokenize=True) 返回 BatchEncoding，
    # 直接透传会把 Encoding 对象喂进引擎线程并打死它（回归测试）
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL, use_fast=True)
    messages = [{"role": "user", "content": "hi"}]
    ids = encode_chat(tok, messages)
    assert isinstance(ids, list)
    assert ids and all(type(i) is int for i in ids)
    expected = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)["input_ids"]
    assert ids == list(expected)


def test_models_and_health():
    client, engine = make_client()
    r = client.get("/v1/models")
    assert r.status_code == 200
    assert r.json()["data"][0]["id"] == "fake-model"
    assert client.get("/health").status_code == 200
    engine.is_dead = True
    assert client.get("/health").status_code == 503
