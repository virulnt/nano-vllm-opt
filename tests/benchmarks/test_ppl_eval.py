import json
import math
from types import SimpleNamespace

import pytest
import torch

from tests.benchmarks.ppl_eval import (
    _FINITE_CHECK_ROWS,
    DEFAULT_CORPUS,
    WIKITEXT2_RAW_TEST_SHA256,
    PPLWindow,
    _dataset_fingerprint,
    _parser,
    aggregate_ppl,
    build_ppl_windows,
    compare_ppl_results,
    main,
    op_ppl_eval,
    window_nll,
)


def test_window_nll_shifts_logits_and_uses_fp32_cross_entropy():
    window = PPLWindow(token_ids=[0, 1, 2], source_start=0, source_end=3, target_start=1)
    logits = torch.tensor([[0.0, 2.0, 0.0], [0.0, 0.0, 3.0], [0.0, 0.0, 0.0]], dtype=torch.float16)

    nll = window_nll(logits, window)

    expected = -math.log(torch.softmax(logits[0].float(), -1)[1].item())
    expected += -math.log(torch.softmax(logits[1].float(), -1)[2].item())
    assert nll == pytest.approx(expected)


def test_window_nll_is_near_zero_for_correct_one_hot_predictions():
    window = PPLWindow(token_ids=[0, 1, 2], source_start=0, source_end=3, target_start=1)
    logits = torch.tensor([[0.0, 100.0, 0.0], [0.0, 0.0, 100.0], [0.0, 0.0, 0.0]])
    assert window_nll(logits, window) == pytest.approx(0.0, abs=1e-6)


def test_aggregate_ppl_is_weighted_by_scored_tokens_not_window_ppl():
    result = aggregate_ppl(
        [
            {"nll": 1.0, "num_scored_tokens": 1},
            {"nll": 9.0, "num_scored_tokens": 9},
        ]
    )

    assert result == {
        "total_nll": pytest.approx(10.0),
        "num_scored_tokens": 10,
        "num_windows": 2,
        "mean_nll": pytest.approx(1.0),
        "ppl": pytest.approx(math.e),
    }


@pytest.mark.parametrize(
    "token_ids,context_length,stride",
    [([], 2, 1), ([1], 2, 1), ([1, 2], 1, 1), ([1, 2], 2, 0), ([1, 2], 2, 3)],
)
def test_build_ppl_windows_rejects_invalid_inputs(token_ids, context_length, stride):
    with pytest.raises(ValueError):
        build_ppl_windows(token_ids, context_length, stride)


def test_sliding_windows_score_every_target_once_and_truncate_tail():
    windows = build_ppl_windows(list(range(11)), context_length=6, stride=2)

    assert [(window.source_start, window.source_end, window.target_start) for window in windows] == [
        (0, 6, 1),
        (2, 8, 4),
        (4, 10, 4),
        (5, 11, 5),
    ]
    scored = [
        token_index
        for window in windows
        for token_index in range(window.source_start + window.target_start, window.source_end)
    ]
    assert scored == list(range(1, 11))
    assert all(len(window.token_ids) <= 6 and window.target_start >= 1 for window in windows)


def test_stride_equal_to_context_keeps_the_required_predictor_token():
    windows = build_ppl_windows(list(range(8)), context_length=4, stride=4)
    scored = [
        index
        for window in windows
        for index in range(window.source_start + window.target_start, window.source_end)
    ]
    assert scored == list(range(1, 8))


def test_dataset_fingerprint_tracks_actual_tokens_not_model_local_tokenizer_name():
    windows = build_ppl_windows([0, 1, 2], context_length=2, stride=1)

    assert _dataset_fingerprint([0, 1, 2], windows, "a" * 64) == _dataset_fingerprint(
        [0, 1, 2], windows, "a" * 64
    )


def test_window_nll_checks_finite_logits_in_bounded_row_chunks(monkeypatch):
    window = PPLWindow(token_ids=list(range(130)), source_start=0, source_end=130, target_start=1)
    logits = torch.zeros((130, 130))
    checked_rows = []
    original_isfinite = torch.isfinite

    def record_isfinite(tensor):
        checked_rows.append(tensor.shape[0] if tensor.ndim else 1)
        return original_isfinite(tensor)

    monkeypatch.setattr(torch, "isfinite", record_isfinite)
    window_nll(logits, window)

    assert checked_rows == [64, 64, 2, 1, 1, 1]
    assert max(checked_rows) == _FINITE_CHECK_ROWS


def test_window_nll_rejects_nonfinite_logits():
    window = PPLWindow(token_ids=[0, 1], source_start=0, source_end=2, target_start=1)
    with pytest.raises(ValueError, match="finite"):
        window_nll(torch.tensor([[float("nan"), 0.0], [0.0, 0.0]]), window)


def _result(*, fingerprint="a" * 64, mode="cache_aware", stride=2):
    return {
        "dataset_fingerprint": fingerprint,
        "mode": mode,
        "kv_cache_read": mode == "cache_aware",
        "context_length": 6,
        "stride": stride,
        "cache_chunk_size": 2,
        "actual_corpus_tokens": 3,
        "tokenizer": "fake-tokenizer",
        "total_nll": 4.0,
        "num_scored_tokens": 2,
        "num_windows": 1,
        "mean_nll": 2.0,
        "ppl": math.exp(2.0),
        "records": [
            {
                "source_start": 0,
                "source_end": 3,
                "target_start": 1,
                "num_scored_tokens": 2,
                "nll": 4.0,
                "mean_nll": 2.0,
            }
        ],
    }


def test_compare_ppl_results_returns_paired_deltas():
    candidate = _result()
    reference = _result()
    reference["total_nll"] = 2.0
    reference["mean_nll"] = 1.0
    reference["ppl"] = math.e
    reference["records"][0]["nll"] = 2.0
    reference["records"][0]["mean_nll"] = 1.0

    assert compare_ppl_results(candidate, reference) == {
        "delta_mean_nll": pytest.approx(1.0),
        "delta_ppl": pytest.approx(math.exp(2.0) - math.e),
        "ppl_ratio": pytest.approx(math.e),
    }


@pytest.mark.parametrize(
    "field,value",
    [("dataset_fingerprint", "b" * 64), ("mode", "fresh"), ("stride", 1)],
)
def test_compare_ppl_results_rejects_incompatible_results(field, value):
    candidate = _result()
    reference = _result()
    reference[field] = value
    with pytest.raises(ValueError, match="不兼容"):
        compare_ppl_results(candidate, reference)


def _install_fake_myvllm(monkeypatch):
    class FakeTokenizer:
        name_or_path = "fake-tokenizer"

        def encode(self, text, *, add_special_tokens=False):
            assert add_special_tokens is False
            return [ord(char) % 5 for char in text]

    class FakeLLM:
        instance = None

        def __init__(self, model, **kwargs):
            self.model = model
            self.kwargs = kwargs
            self.tokenizer = FakeTokenizer()
            self.fresh_calls = []
            self.chunked_calls = []
            FakeLLM.instance = self

        def forward_logits(self, token_ids):
            self.fresh_calls.append(token_ids)
            return _logits(token_ids)

        def forward_logits_chunked(self, token_ids, chunk_size):
            self.chunked_calls.append((token_ids, chunk_size))
            return _logits(token_ids)

        def exit(self):
            pass

    import myvllm

    monkeypatch.setattr(myvllm, "LLM", FakeLLM)
    return FakeLLM


def _logits(token_ids):
    logits = torch.full((len(token_ids), 5), -100.0)
    for index in range(len(token_ids) - 1):
        logits[index, token_ids[index + 1]] = 100.0
    return logits


def _request(corpus, mode):
    return SimpleNamespace(
        model_path="model-path",
        quantization="w8a8",
        kvcache_dtype="int8_per_token_head",
        config={
            "corpus": str(corpus),
            "mode": mode,
            "context_length": 4,
            "stride": 2,
            "cache_chunk_size": 2,
            "gpu_memory_utilization": 0.8,
            "attention_backend": "triton",
            "max_corpus_tokens": None,
            "seed": 7,
        },
    )


@pytest.mark.parametrize("mode,method_name", [("fresh", "fresh_calls"), ("cache_aware", "chunked_calls")])
def test_worker_routes_each_window_to_the_selected_teacher_forcing_path(tmp_path, monkeypatch, mode, method_name):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("abcdef", encoding="utf-8")
    FakeLLM = _install_fake_myvllm(monkeypatch)

    result = op_ppl_eval(_request(corpus, mode))

    llm = FakeLLM.instance
    assert len(getattr(llm, method_name)) == result["cell"]["num_windows"]
    assert not getattr(llm, "chunked_calls" if method_name == "fresh_calls" else "fresh_calls")
    assert llm.kwargs == {
        "quantization": "w8a8",
        "kvcache_dtype": "int8_per_token_head",
        "attention_backend": "triton",
        "tensor_parallel_size": 1,
        "max_num_seqs": 1,
        "max_model_len": 4,
        "max_num_batched_tokens": 4,
        "gpu_memory_utilization": 0.8,
        "enforce_eager": True,
    }
    assert result["cell"]["kv_cache_read"] is (mode == "cache_aware")
    assert all("token_ids" not in record for record in result["cell"]["records"])


def test_cli_uses_worker_result_and_protocol_for_official_output(tmp_path, monkeypatch):
    result_path = tmp_path / "result.json"
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("abc", encoding="utf-8")
    cell = _result()
    worker_result = {"cell": cell, "dataset_fingerprint": cell["dataset_fingerprint"], "corpus_sha256": "c" * 64}
    observed = {}

    monkeypatch.setattr("tests.benchmarks.subprocess_quant.run_worker", lambda *args, **kwargs: worker_result)
    monkeypatch.setattr(
        "tests.benchmarks.protocol.write_result_document",
        lambda *args, **kwargs: observed.update(args=args, kwargs=kwargs) or (result_path, result_path.with_suffix(".manifest.json")),
    )

    assert main(["--model", "model", "--corpus", str(corpus), "--json", str(result_path)]) == 0
    assert observed["args"] == (str(result_path), cell)
    assert observed["kwargs"]["dataset_fingerprint"] == cell["dataset_fingerprint"]
    assert observed["kwargs"]["repeats"] == 1
    assert observed["kwargs"]["config"]["source_sha256"] == "c" * 64


def test_worker_records_actual_max_corpus_tokens(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("abcdef", encoding="utf-8")
    _install_fake_myvllm(monkeypatch)
    request = _request(corpus, "cache_aware")
    request.config["max_corpus_tokens"] = 5

    cell = op_ppl_eval(request)["cell"]

    assert cell["actual_corpus_tokens"] == 5
    assert cell["num_scored_tokens"] == 4


def test_subprocess_worker_dispatches_ppl_eval(tmp_path, monkeypatch):
    from tests.benchmarks import ppl_eval
    from tests.benchmarks.subprocess_quant import WorkerRequest, worker_main

    request_path = tmp_path / "request.json"
    result_path = tmp_path / "result.json"
    request_path.write_text(WorkerRequest("ppl_eval", "model", None, {}).to_json(), encoding="utf-8")
    monkeypatch.setattr(ppl_eval, "op_ppl_eval", lambda request: {"operation": request.operation})

    worker_main(str(request_path), str(result_path))

    assert json.loads(result_path.read_text(encoding="utf-8")) == {"operation": "ppl_eval"}


def test_pinned_wikitext2_raw_test_has_expected_fingerprint():
    import hashlib

    assert DEFAULT_CORPUS.is_file()
    assert hashlib.sha256(DEFAULT_CORPUS.read_bytes()).hexdigest() == WIKITEXT2_RAW_TEST_SHA256


def test_parser_defaults_to_cache_aware_pinned_protocol():
    args = _parser().parse_args(["--model", "model"])
    assert args.mode == "cache_aware"
    assert (args.context_length, args.stride, args.cache_chunk_size) == (2048, 512, 256)
