"""lm-eval 适配器纯逻辑测试：注入可控 logits/假引擎，不需真模型。

运行: pytest tests/evals/test_lm_eval_adapter.py -v
"""
import sys
from collections import namedtuple
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# 适配器在模块级 import lm_eval，而它属于 eval extra（CI 与最小环境都不装）。
# 收集期先探测，缺失时整文件跳过，避免可选依赖把全量回归变成收集错误。
pytest.importorskip("lm_eval", reason="需要 eval extra（uv sync --extra eval）")

from benchmarks.lm_eval_adapter import encode_pair, NanoVLLMLM

pytestmark = pytest.mark.optional

Req = namedtuple("Req", ["args"])


class FakeTokenizer:
    """字符级 + 一个跨界 merge 规则（"a"+"b"→id 1000），用于验证联合分词。"""

    _MERGE = {("a", "b"): 1000}
    eos_token_id = 0

    def encode(self, s: str) -> list[int]:
        ids, i = [], 0
        while i < len(s):
            if i + 1 < len(s) and (s[i], s[i + 1]) in self._MERGE:
                ids.append(self._MERGE[(s[i], s[i + 1])])
                i += 2
            else:
                ids.append(ord(s[i]))
                i += 1
        return ids


class IdTokenizer:
    """把空格分隔的数字直接当 token id，便于构造已知序列。"""

    eos_token_id = 0

    def encode(self, s: str) -> list[int]:
        return [int(t) for t in s.split()]


class OneHotEngine:
    """forward_logits 让每个位置 argmax = 下一个 token（可控 is_greedy）。"""

    def __init__(self, vocab=8, greedy=True):
        self.vocab, self.greedy = vocab, greedy

    def forward_logits(self, ids):
        n = len(ids)
        logits = torch.zeros(n, self.vocab)
        for i in range(n - 1):
            target = ids[i + 1] if self.greedy else (ids[i + 1] + 1) % self.vocab
            logits[i, target] = 10.0
        return logits


class EchoEngine:
    """generate 回显固定尾巴，用于验证 until 截断与顺序恢复。"""

    def __init__(self):
        self.calls = []

    def generate(self, prompts, sampling_params, use_tqdm=False):
        self.calls.append((tuple(prompts), sampling_params.max_tokens))
        return [{"text": f"{p}=>ANSWER\nSTOP tail"} for p in prompts]


def _adapter(engine, tokenizer=None, **kw):
    return NanoVLLMLM(llm=engine, tokenizer=tokenizer or IdTokenizer(), max_length=64, **kw)


# ---- encode_pair ----

def test_encode_pair_moves_trailing_space():
    tok = FakeTokenizer()
    ctx_ids, cont_ids = encode_pair(tok, "foo ", "bar")
    assert ctx_ids == tok.encode("foo")
    assert cont_ids == tok.encode(" bar")


def test_encode_pair_boundary_merge_uses_whole():
    tok = FakeTokenizer()
    ctx_ids, cont_ids = encode_pair(tok, "a", "b")
    whole = tok.encode("ab")  # → [1000]
    assert ctx_ids == tok.encode("a")  # → [97]
    assert cont_ids == whole[len(ctx_ids):]  # → []（merge 吃掉边界，lm-eval 同语义）


def test_encode_pair_empty_context():
    tok = FakeTokenizer()
    ctx_ids, cont_ids = encode_pair(tok, "", "hello")
    assert ctx_ids == []
    assert cont_ids == tok.encode("hello")


# ---- loglikelihood ----

def test_loglikelihood_is_greedy_true():
    a = _adapter(OneHotEngine(greedy=True))
    (ll, greedy), = a.loglikelihood([Req(("1 2", "3 4"))])
    assert greedy is True
    assert ll < 0.0  # log 概率为负


def test_loglikelihood_is_greedy_false():
    a = _adapter(OneHotEngine(greedy=False))
    (_, greedy), = a.loglikelihood([Req(("1 2", "3 4"))])
    assert greedy is False


def test_loglikelihood_empty_context_uses_prefix():
    a = _adapter(OneHotEngine(greedy=True), prefix_token_id=0)
    (ll, _), = a.loglikelihood([Req(("", "3 4"))])
    assert isinstance(ll, float)


# ---- generate_until ----

def test_generate_until_truncates_at_earliest_stop():
    a = _adapter(EchoEngine())
    reqs = [Req(("Q1", {"until": ["\n", "STOP"], "max_gen_toks": 16}))]
    assert a.generate_until(reqs) == ["Q1=>ANSWER"]  # 在最早的 "\n" 处截断


def test_generate_until_preserves_order_across_groups():
    a = _adapter(EchoEngine())
    reqs = [
        Req(("A", {"until": ["\n"], "max_gen_toks": 8})),
        Req(("B", {"until": ["\n"], "max_gen_toks": 32})),   # 不同 max → 另一组
        Req(("C", {"until": ["\n"], "max_gen_toks": 8})),
    ]
    assert a.generate_until(reqs) == ["A=>ANSWER", "B=>ANSWER", "C=>ANSWER"]
