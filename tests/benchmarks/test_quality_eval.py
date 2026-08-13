import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

from tests.benchmarks.quality_eval import (
    CEVAL_EXPECTED_SUBJECTS,
    GSM8K_DATASET_CONFIG,
    GSM8K_DATASET_REVISION,
    GSM8K_DATASET_SPLIT,
    GSM8K_EXPECTED_TEST_SIZE,
    _parser,
    build_ceval_messages,
    ceval_accuracy_by_subject,
    extract_ceval_choice,
    extract_gsm8k_answer,
    load_jsonl,
    op_quality_eval,
)

_DATA_DIR = Path(__file__).resolve().parent


def _sample():
    return {
        "subject": "computer_network",
        "question": "测试题____。",
        "A": "甲",
        "B": "乙",
        "C": "丙",
        "D": "丁",
        "answer": "C",
    }


def test_local_quality_execution_defaults_use_bounded_continuous_batching():
    args = _parser().parse_args(["--model", "unused"])
    assert args.max_num_seqs == 8
    assert args.max_num_batched_tokens == 4096
    assert args.enforce_eager == "0"
    assert Path(args.gsm8k_samples).name == "gsm8k_test.jsonl"


def test_ceval_prompt_requests_qwen3_multiple_choice_json_answer():
    (message,) = build_ceval_messages(_sample())
    assert message["role"] == "user"
    assert '"answer": "C"' in message["content"]
    assert "A. 甲" in message["content"]
    assert "D. 丁" in message["content"]


def test_ceval_extraction_prefers_structured_answer_field():
    sample = _sample()
    text = '分析中提到 A 和 B，但最终输出如下：\n```json\n{"answer": "C"}\n```'
    assert extract_ceval_choice(text, sample) == "C"


def test_ceval_macro_is_subject_balanced():
    records = [
        {"subject": "large", "correct": True},
        {"subject": "large", "correct": True},
        {"subject": "large", "correct": True},
        {"subject": "small", "correct": False},
    ]
    result = ceval_accuracy_by_subject(records)
    assert result["overall_acc"] == 0.75
    assert result["macro_acc"] == 0.5


def test_default_gsm8k_covers_official_main_test_split():
    records = load_jsonl(_DATA_DIR / "gsm8k_test.jsonl")
    ids = [record["id"] for record in records]
    assert GSM8K_DATASET_CONFIG == "main"
    assert GSM8K_DATASET_SPLIT == "test"
    assert GSM8K_DATASET_REVISION == "740312add88f781978c0658806c59bc2815b9866"
    assert len(records) == GSM8K_EXPECTED_TEST_SIZE == 1319
    assert len(ids) == len(set(ids))
    assert all(extract_gsm8k_answer(record["solution"]) == record["answer"] for record in records)


def test_default_ceval_val_covers_all_official_subjects():
    records = load_jsonl(_DATA_DIR / "ceval_val.jsonl")
    subjects = {record["subject"] for record in records}
    assert subjects == CEVAL_EXPECTED_SUBJECTS
    assert len(records) == 1346
    assert all(record["answer"] in {"A", "B", "C", "D"} for record in records)


def test_ceval_rows_have_stable_unique_ids():
    records = load_jsonl(_DATA_DIR / "ceval_val.jsonl")
    ids = [record["id"] for record in records]
    assert len(ids) == len(set(ids))
    assert json.dumps(ids, ensure_ascii=False) == json.dumps(sorted(ids), ensure_ascii=False)


def test_quality_eval_submits_each_task_as_one_continuous_batch(tmp_path, monkeypatch):
    gsm8k_path = tmp_path / "gsm8k.jsonl"
    gsm8k_path.write_text(
        "\n".join(json.dumps({"question": f"q{i}", "answer": "42"}) for i in range(2)),
        encoding="utf-8",
    )
    fewshot_path = tmp_path / "fewshot.json"
    fewshot_path.write_text("[]", encoding="utf-8")
    ceval_path = tmp_path / "ceval.jsonl"
    ceval_path.write_text(
        "\n".join(json.dumps({**_sample(), "id": f"computer_network:{i:04d}"}) for i in range(3)),
        encoding="utf-8",
    )

    class FakeSamplingParams:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class FakeTokenizer:
        def apply_chat_template(self, messages, **_kwargs):
            return "\n".join(message["content"] for message in messages)

        def encode(self, _prompt):
            return [1] * 32

    class FakeLLM:
        instance = None

        def __init__(self, _model_path, **kwargs):
            self.kwargs = kwargs
            self.tokenizer = FakeTokenizer()
            self.generate_calls = []
            FakeLLM.instance = self

        def generate(self, prompts, params, use_tqdm):
            self.generate_calls.append((prompts, params, use_tqdm))
            is_ceval = prompts and '"answer": "C"' in prompts[0]
            text = '{"answer": "C"}' if is_ceval else "work\n#### 42"
            return [{"text": text, "token_ids": [1, 2]} for _ in prompts]

    fake_myvllm = ModuleType("myvllm")
    fake_myvllm.LLM = FakeLLM
    fake_myvllm.SamplingParams = FakeSamplingParams
    monkeypatch.setitem(sys.modules, "myvllm", fake_myvllm)
    warmed_batch_sizes = []
    monkeypatch.setattr(
        "tests.benchmarks.quality_eval._warm_ceval_sampling_runtime",
        lambda _llm, max_num_seqs: warmed_batch_sizes.append(max_num_seqs),
    )

    req = SimpleNamespace(
        model_path="unused",
        quantization=None,
        kvcache_dtype="fp16",
        config={
            "tasks": ["gsm8k", "ceval"],
            "limit": None,
            "gsm8k_fewshot_path": fewshot_path,
            "gsm8k_samples_path": gsm8k_path,
            "ceval_samples_path": ceval_path,
            "require_full_ceval": False,
            "gpu_memory_utilization": 0.9,
            "max_model_len": 40960,
            "max_num_batched_tokens": 4096,
            "max_num_seqs": 8,
            "enforce_eager": True,
            "show_progress": False,
            "engine_kwargs": {},
            "seed": 0,
        },
    )
    result = op_quality_eval(req)["cell"]

    llm = FakeLLM.instance
    assert llm.kwargs["max_num_seqs"] == 8
    assert llm.kwargs["enforce_eager"] is True
    assert warmed_batch_sizes == [8]
    assert [len(call[0]) for call in llm.generate_calls] == [2, 3]
    assert all(call[2] is False for call in llm.generate_calls)
    assert result["gsm8k"]["num_samples"] == 2
    assert result["gsm8k"]["dataset_config"] == "main"
    assert result["gsm8k"]["dataset_split"] == "test"
    assert all(record["generated_text"] == "work\n#### 42" for record in result["gsm8k"]["records"])
    assert result["ceval"]["num_samples"] == 3
    assert result["ceval"]["execution"]["submission"] == "offline_continuous_batching"
    assert result["ceval"]["execution"]["sampler_precompiled_before_seed"] is True
