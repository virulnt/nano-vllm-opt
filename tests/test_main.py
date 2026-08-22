from types import SimpleNamespace

import pytest
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

import main


class FakeTokenizer:
    def __init__(self):
        self.template_calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.template_calls.append((messages, kwargs))
        return "rendered prompt"

    def encode(self, text):
        return list(range(len(text)))

    def decode(self, token_ids, **_kwargs):
        return "".join(chr(token_id) for token_id in token_ids)


class FakeLLM:
    def __init__(self):
        self.steps = 0
        self.prompts = []

    def add_request(self, prompt, sampling_params):
        self.prompts.append((prompt, sampling_params))

    def is_finished(self):
        return self.steps >= 2

    def step(self):
        self.steps += 1
        if self.steps == 1:
            return [(0, [65], None)], 0, 1
        return [(0, [66], "length")], 0, 1


class InterruptingLLM:
    def __init__(self):
        self.scheduler = SimpleNamespace(waiting=[SimpleNamespace(seq_id=17)])
        self.aborted_request_ids = []

    def add_request(self, _prompt, _sampling_params):
        pass

    def is_finished(self):
        return False

    def step(self):
        raise KeyboardInterrupt

    def abort_request(self, request_id):
        self.aborted_request_ids.append(request_id)


def test_parse_args_uses_claude_code_style_prompt_and_print_mode():
    args = main.parse_args(["-p", "--output-format", "json", "summarize this log"])

    assert args.prompt == "summarize this log"
    assert args.print_mode is True
    assert args.output_format == "json"


def test_build_request_keeps_piped_content_separate_from_the_instruction():
    assert main.build_request("summarize", "line one\nline two") == (
        "summarize\n\n<standard-input>\nline one\nline two\n</standard-input>"
    )
    assert main.build_request(None, "line one") == "line one"


def test_render_chat_prompt_disables_thinking_by_default_choice():
    tokenizer = FakeTokenizer()
    messages = [{"role": "user", "content": "你好"}]

    assert main.render_chat_prompt(tokenizer, messages, thinking=False) == "rendered prompt"
    rendered_messages, kwargs = tokenizer.template_calls[0]
    assert rendered_messages == messages
    assert kwargs == {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}


def test_stream_response_decodes_incremental_tokens_and_reports_metrics():
    llm = FakeLLM()
    tokenizer = FakeTokenizer()
    updates = []

    result = main.stream_response(llm, tokenizer, "rendered prompt", object(), updates.append)

    assert llm.prompts[0][0] == "rendered prompt"
    assert updates == ["A", "AB"]
    assert result.text == "AB"
    assert result.prompt_token_count == len("rendered prompt")
    assert result.token_count == 2
    assert result.tpot_s is not None
    assert result.decode_tokens_per_second is not None
    assert result.ttft_s >= 0
    assert result.elapsed_s >= result.ttft_s


def test_stream_response_aborts_the_active_request_on_ctrl_c():
    llm = InterruptingLLM()

    with pytest.raises(KeyboardInterrupt):
        main.stream_response(llm, FakeTokenizer(), "rendered prompt", object(), lambda _text: None)

    assert llm.aborted_request_ids == [17]


def test_multiline_input_accepts_a_bracketed_paste_then_enter():
    with create_pipe_input() as pipe:
        session = main.create_input_session(input=pipe, output=DummyOutput())
        pipe.send_text("\x1b[200~first line\nsecond line\x1b[201~\r")

        assert session.prompt(multiline=True) == "first line\nsecond line"


def test_multiline_input_uses_ctrl_j_for_a_manual_newline():
    with create_pipe_input() as pipe:
        session = main.create_input_session(input=pipe, output=DummyOutput())
        pipe.send_text("first line\x0asecond line\r")

        assert session.prompt(multiline=True) == "first line\nsecond line"


def test_multiline_input_uses_backslash_enter_for_a_manual_newline():
    with create_pipe_input() as pipe:
        session = main.create_input_session(input=pipe, output=DummyOutput())
        pipe.send_text("first line\\\rsecond line\r")

        assert session.prompt(multiline=True) == "first line\nsecond line"


def test_session_metrics_reports_nearest_rank_percentiles():
    metrics = main.SessionMetrics(
        results=[
            main.GenerationResult("a", 10, 2, 0.1, 0.2),
            main.GenerationResult("b", 10, 2, 0.2, 0.5),
            main.GenerationResult("c", 10, 2, 0.3, 0.9),
        ]
    )

    summary = metrics.summary()

    assert summary["requests"] == 3
    assert summary["prompt_tokens"] == 30
    assert summary["output_tokens"] == 6
    assert summary["ttft_p50"] == 0.2
    assert summary["ttft_p95"] == 0.3
    assert summary["ttlt_p99"] == 0.9
