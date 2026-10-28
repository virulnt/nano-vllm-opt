import argparse
import json
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from math import ceil
from time import perf_counter

from prompt_toolkit import PromptSession
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.key_binding import KeyBindings
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from transformers import AutoTokenizer

from myvllm import LLM, SamplingParams
from myvllm.config import DEFAULT_NUM_SPECULATIVE_TOKENS

DEFAULT_MODEL = "~/huggingface/Qwen3.5-4B-W8A8-FP8"
CHAT_REFRESH_PER_SECOND = 12
SYSTEM_PROMPT = (
    "你是一名 AI Infra 工程师。回答简洁、准确，优先给出可执行的实现或排查建议；"
    "涉及模型推理、CUDA、分布式、量化或 KV Cache 时说明关键假设与风险；不确定时明确说明。"
)


_MTP_OPTION_FIELDS = (
    "mtp_draft_cuda_graph",
    "mtp_draft_head_quantization",
    "mtp_draft_head_backend",
    "mtp_draft_vocab",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """解析 Claude Code 风格的交互与单次生成入口。"""
    parser = argparse.ArgumentParser(description="myvllm 本地终端助手")
    parser.add_argument("prompt", nargs="?", help="初始用户消息；不带 -p 时进入交互会话")
    parser.add_argument("-p", "--print", dest="print_mode", action="store_true", help="输出一次回复后退出")
    parser.add_argument(
        "--output-format",
        choices=("text", "json"),
        default="text",
        help="-p 模式的输出格式（默认 text）",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"本地模型目录，默认 {DEFAULT_MODEL}")
    parser.add_argument("--mode", choices=("qwen35", "llm"), default="qwen35")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument(
        "--thinking",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="启用模型的 thinking mode（默认关闭以优先响应速度）",
    )
    parser.add_argument(
        "--kv-cache-dtype", choices=("bf16", "fp8"),
        help="KV 存储精度（默认 BF16；FP8 使用 per-token-head scale）",
    )
    parser.add_argument(
        "--mtp",
        default=None,
        help="MTP draft 产物目录（python -m myvllm.quant.mtp_artifact 抽出的 mtp.*）；给出即开启 MTP 投机",
    )
    parser.add_argument(
        "--spec-tokens",
        type=int,
        default=DEFAULT_NUM_SPECULATIVE_TOKENS,
        help="MTP 每步最多提议的 draft 数 k（默认 %(default)s）",
    )
    parser.add_argument("--mtp-draft-cuda-graph", action="store_true", default=None, help="启用逐步 Draft CUDA Graph")
    parser.add_argument("--mtp-draft-head-quantization", choices=("fp8",), help="Draft Head 固定为 FP8")
    parser.add_argument(
        "--mtp-draft-head-backend", choices=("auto", "separate", "cute_fused"),
        help="FP8 Draft Head 后端（默认 auto，选 cute_fused）",
    )
    parser.add_argument("--mtp-draft-vocab", help="Draft 子集的 token_ids JSON；不改变 Target 词表")
    args = parser.parse_args(argv)
    if args.mtp is not None and args.mode != "qwen35":
        parser.error("--mtp 仅支持 --mode qwen35")
    if args.mtp is not None and args.kv_cache_dtype != "fp8":
        parser.error("--mtp 要求 --kv-cache-dtype fp8")
    if args.mtp is not None and args.temperature != 0:
        parser.error("--mtp 要求 --temperature 0")
    if args.mtp is None and any(getattr(args, field) is not None for field in _MTP_OPTION_FIELDS):
        parser.error("MTP 相关选项需要 --mtp")
    if args.output_format != "text" and not args.print_mode:
        parser.error("--output-format 仅可与 -p/--print 一起使用")
    return args


def read_piped_input() -> str:
    """读取非终端 stdin，使管道内容可作为单次或初始请求的上下文。"""
    return "" if sys.stdin.isatty() else sys.stdin.read()


def build_request(prompt: str | None, piped_input: str) -> str | None:
    """组合命令行消息与管道内容，保留后者的上下文边界。"""
    if not piped_input:
        return prompt
    if not prompt:
        return piped_input
    return f"{prompt}\n\n<standard-input>\n{piped_input}\n</standard-input>"


def build_llm(path: str, args: argparse.Namespace) -> LLM:
    """按选定模式构造离线 LLM。"""
    kv_options = {"kvcache_dtype": args.kv_cache_dtype} if args.kv_cache_dtype else {}
    if args.mode == "llm":
        return LLM(path, **kv_options)

    speculative = (
        {"speculative_method": "mtp", "num_speculative_tokens": args.spec_tokens, "mtp_model": args.mtp}
        if args.mtp is not None
        else {}
    )
    if speculative:
        speculative.update({field: val for field in _MTP_OPTION_FIELDS if (val := getattr(args, field)) is not None})
    return LLM(
        path,
        **speculative,
        **kv_options,
        max_num_batched_tokens=1024,
        max_num_seqs=2,
        gpu_memory_utilization=0.9,
    )


@dataclass(frozen=True)
class GenerationResult:
    """单轮流式生成的文本、延迟与吞吐统计。"""

    text: str
    prompt_token_count: int
    token_count: int
    ttft_s: float
    elapsed_s: float

    @property
    def tpot_s(self) -> float | None:
        """返回首 token 之后的平均 token 间隔；单 token 输出没有定义。"""
        if self.token_count < 2:
            return None
        return (self.elapsed_s - self.ttft_s) / (self.token_count - 1)

    @property
    def decode_tokens_per_second(self) -> float | None:
        """返回首 token 之后的平均 decode 吞吐。"""
        tpot_s = self.tpot_s
        return None if tpot_s is None else 1 / max(tpot_s, 1e-9)

    @property
    def end_to_end_tokens_per_second(self) -> float:
        """返回含 TTFT 的有效输出吞吐。"""
        return self.token_count / max(self.elapsed_s, 1e-9)


@dataclass
class SessionMetrics:
    """聚合当前终端会话已完成请求的低基数 SLI。"""

    results: list[GenerationResult] = field(default_factory=list)

    def add(self, result: GenerationResult) -> None:
        self.results.append(result)

    @staticmethod
    def percentile(values: list[float], percentile: int) -> float | None:
        """按 nearest-rank 计算会话内 SLI 分位数。"""
        if not values:
            return None
        return sorted(values)[ceil(percentile / 100 * len(values)) - 1]

    def summary(self) -> dict[str, float | int | None]:
        """返回 /stats 显示所需的聚合 SLI。"""
        ttfts = [result.ttft_s for result in self.results]
        tpots = [result.tpot_s for result in self.results if result.tpot_s is not None]
        ttlts = [result.elapsed_s for result in self.results]
        generation_elapsed_s = sum(result.elapsed_s for result in self.results)
        return {
            "requests": len(self.results),
            "prompt_tokens": sum(result.prompt_token_count for result in self.results),
            "output_tokens": sum(result.token_count for result in self.results),
            "output_tokens_per_second": sum(result.token_count for result in self.results)
            / max(generation_elapsed_s, 1e-9),
            "ttft_p50": self.percentile(ttfts, 50),
            "ttft_p95": self.percentile(ttfts, 95),
            "ttft_p99": self.percentile(ttfts, 99),
            "tpot_p50": self.percentile(tpots, 50),
            "tpot_p95": self.percentile(tpots, 95),
            "tpot_p99": self.percentile(tpots, 99),
            "ttlt_p50": self.percentile(ttlts, 50),
            "ttlt_p95": self.percentile(ttlts, 95),
            "ttlt_p99": self.percentile(ttlts, 99),
        }


def render_chat_prompt(tokenizer, messages: list[dict[str, str]], thinking: bool) -> str:
    """渲染 Qwen chat template，并显式选择是否生成思考过程。"""
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=thinking,
    )


def format_prompts(tokenizer, prompts: list[str], thinking: bool) -> list[str]:
    """把独立的用户消息转换为模型的 chat prompt。"""
    return [
        render_chat_prompt(
            tokenizer,
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
            thinking,
        )
        for prompt in prompts
    ]


def stream_response(
    llm: LLM,
    tokenizer,
    prompt: str,
    sampling_params: SamplingParams,
    on_update: Callable[[str], None],
) -> GenerationResult:
    """驱动单请求 step loop，将累积文本交给终端渲染器。"""
    started_at = perf_counter()
    prompt_token_count = len(tokenizer.encode(prompt))
    llm.add_request(prompt, sampling_params)
    scheduler = getattr(llm, "scheduler", None)
    waiting = getattr(scheduler, "waiting", ())
    request_id = waiting[-1].seq_id if waiting else None
    token_ids: list[int] = []
    first_token_at = None
    try:
        while not llm.is_finished():
            outputs, _, _ = llm.step()
            for _, delta, _ in outputs:
                if not delta:
                    continue
                token_ids.extend(delta)
                first_token_at = first_token_at or perf_counter()
                on_update(tokenizer.decode(token_ids, skip_special_tokens=True))
    except KeyboardInterrupt:
        if request_id is not None:
            llm.abort_request(request_id)
        raise

    finished_at = perf_counter()
    return GenerationResult(
        text=tokenizer.decode(token_ids, skip_special_tokens=True),
        prompt_token_count=prompt_token_count,
        token_count=len(token_ids),
        ttft_s=(first_token_at or finished_at) - started_at,
        elapsed_s=finished_at - started_at,
    )


def assistant_panel(text: str, generating: bool = False) -> Panel:
    """构造不占满终端的 assistant 消息卡片。"""
    title = "Assistant · generating" if generating else "Assistant"
    return Panel(Markdown(text or "正在生成…"), title=title, border_style="cyan", padding=(0, 1))


def format_duration(value: float | None) -> str:
    """将秒级 SLI 转为紧凑的人类可读单位。"""
    if value is None:
        return "—"
    return f"{value * 1_000:.1f}ms" if value < 1 else f"{value:.2f}s"


def format_rate(value: float | None) -> str:
    """将 tokens/s 吞吐转为终端展示文本。"""
    return "—" if value is None else f"{value:.1f} tok/s"


def print_turn_metrics(console: Console, result: GenerationResult) -> None:
    """显示单请求的 TTFT、TPOT、TTLT 及吞吐 SLI。"""
    prompt_tokens_per_second = result.prompt_token_count / max(result.ttft_s, 1e-9)
    console.print(
        "[dim]"
        f"Input {result.prompt_token_count} tok · Output {result.token_count} tok · "
        f"TTFT {format_duration(result.ttft_s)} · TPOT {format_duration(result.tpot_s)} · "
        f"TTLT {format_duration(result.elapsed_s)}\n"
        f"Prompt {format_rate(prompt_tokens_per_second)} · Decode {format_rate(result.decode_tokens_per_second)} · "
        f"E2E {format_rate(result.end_to_end_tokens_per_second)}"
        "[/]"
    )


def print_session_metrics(console: Console, metrics: SessionMetrics) -> None:
    """显示当前会话的请求量、token 总量和 p50/p95/p99 延迟。"""
    summary = metrics.summary()
    if not summary["requests"]:
        console.print("[dim]本次会话尚无已完成请求。[/]")
        return
    console.print(
        Panel.fit(
            "[bold]Session metrics[/]\n"
            f"[dim]Requests {summary['requests']} · Input {summary['prompt_tokens']} tok · "
            f"Output {summary['output_tokens']} tok · E2E {format_rate(summary['output_tokens_per_second'])}[/]\n"
            f"[dim]TTFT  p50 {format_duration(summary['ttft_p50'])}  "
            f"p95 {format_duration(summary['ttft_p95'])}  p99 {format_duration(summary['ttft_p99'])}\n"
            f"TPOT  p50 {format_duration(summary['tpot_p50'])}  "
            f"p95 {format_duration(summary['tpot_p95'])}  p99 {format_duration(summary['tpot_p99'])}\n"
            f"TTLT  p50 {format_duration(summary['ttlt_p50'])}  "
            f"p95 {format_duration(summary['ttlt_p95'])}  p99 {format_duration(summary['ttlt_p99'])}[/]",
            border_style="bright_black",
            padding=(0, 1),
        )
    )


def create_input_key_bindings() -> KeyBindings:
    """实现 Claude Code 的 Enter 发送，Ctrl+J 与 ``\\ + Enter`` 换行。"""
    bindings = KeyBindings()

    @bindings.add("enter", eager=True)
    def submit(event) -> None:
        if event.current_buffer.document.current_line_before_cursor.endswith("\\"):
            event.current_buffer.delete_before_cursor(count=1)
            event.current_buffer.insert_text("\n")
            return
        event.current_buffer.validate_and_handle()

    @bindings.add("c-j", eager=True)
    def newline(event) -> None:
        event.current_buffer.insert_text("\n")

    return bindings


def create_input_session(**kwargs) -> PromptSession:
    """创建支持 history、直接粘贴多行内容的输入会话。"""
    return PromptSession(history=InMemoryHistory(), key_bindings=create_input_key_bindings(), **kwargs)


def print_welcome(console: Console, model_path: str, thinking: bool) -> None:
    """显示紧凑的交互入口说明。"""
    mode = "thinking" if thinking else "direct"
    console.print()
    console.print(
        Panel.fit(
            f"[bold cyan]nano-vllm[/]  [dim]local chat[/]\n"
            f"[dim]{os.path.basename(model_path)} · {mode} · FP8 KV[/]\n"
            "[dim]Enter 发送  Ctrl+J 或 \\ + Enter 换行  Ctrl+C 强制停止  /stats 查看 SLI[/]",
            border_style="bright_black",
            padding=(0, 2),
        )
    )


def run_chat(
    llm: LLM,
    tokenizer,
    sampling_params: SamplingParams,
    thinking: bool,
    model_path: str,
    initial_prompt: str | None = None,
) -> None:
    """运行带 Markdown 流式渲染的终端对话，并保留本次会话历史。"""
    console = Console()
    input_session = create_input_session()
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    metrics = SessionMetrics()
    pending_input = initial_prompt
    print_welcome(console, model_path, thinking)
    while True:
        try:
            if pending_input is None:
                user_input = input_session.prompt(
                    "\nYou › ",
                    multiline=True,
                    prompt_continuation=lambda width, *_: "… ".rjust(width),
                ).strip()
            else:
                user_input = pending_input.strip()
                pending_input = None
                console.print("\nYou › ", end="")
                console.print(user_input, markup=False)
        except EOFError:
            console.print()
            return
        except KeyboardInterrupt:
            console.print("\n[dim]已取消输入。[/]")
            continue
        if user_input in {"/exit", "/quit"}:
            return
        if user_input == "/help":
            console.print(
                "[dim]Enter 发送；Ctrl+J 或 \\ + Enter 换行；可直接粘贴多行代码；Ctrl+C 强制停止生成。"
                "/stats 查看会话 SLI；/clear 清空上下文；/exit 或 /quit 退出；--thinking 开启思考模式。[/]"
            )
            continue
        if user_input == "/stats":
            print_session_metrics(console, metrics)
            continue
        if user_input == "/clear":
            messages[:] = [{"role": "system", "content": SYSTEM_PROMPT}]
            console.print("[dim]上下文已清空。[/]")
            continue
        if not user_input:
            continue

        messages.append({"role": "user", "content": user_input})
        prompt = render_chat_prompt(tokenizer, messages, thinking)
        with Live(
            assistant_panel("", generating=True),
            console=console,
            refresh_per_second=CHAT_REFRESH_PER_SECOND,
            transient=True,
        ) as live:
            try:
                result = stream_response(
                    llm,
                    tokenizer,
                    prompt,
                    sampling_params,
                    lambda text: live.update(assistant_panel(text, generating=True)),
                )
            except KeyboardInterrupt:
                messages.pop()
                live.console.print("\n[yellow]生成已强制停止。[/]")
                continue
        messages.append({"role": "assistant", "content": result.text})
        metrics.add(result)
        console.print(assistant_panel(result.text))
        print_turn_metrics(console, result)


def main() -> None:
    args = parse_args()
    request = build_request(args.prompt, read_piped_input())
    if args.print_mode and not request:
        raise SystemExit("main.py: -p/--print 需要 positional prompt 或管道输入")

    path = os.path.expanduser(args.model)
    sampling_params = SamplingParams(temperature=args.temperature, max_tokens=args.max_tokens)
    tokenizer = AutoTokenizer.from_pretrained(path)

    llm = build_llm(path, args)
    try:
        if args.print_mode:
            output = llm.generate(format_prompts(tokenizer, [request], args.thinking), sampling_params, use_tqdm=False)[
                0
            ]["text"]
            if args.output_format == "json":
                print(json.dumps({"result": output}, ensure_ascii=False))
            else:
                print(output)
        else:
            run_chat(llm, tokenizer, sampling_params, args.thinking, path, initial_prompt=request)
    finally:
        llm.exit()


if __name__ == "__main__":
    main()
