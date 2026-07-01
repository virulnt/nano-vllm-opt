import json
import logging
import time
import uuid

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse

from myvllm.sampling_params import SamplingParams
from myvllm.server.protocol import ChatCompletionRequest, CompletionRequest

logger = logging.getLogger("myvllm.server")

# 收到即忽略（打警告日志）的 OpenAI 参数：硬拒会让标准工具跑不起来
IGNORED_PARAMS = frozenset(
    {
        "stop",
        "frequency_penalty",
        "repetition_penalty",
        "seed",
        "logprobs",
        "top_logprobs",
        "logit_bias",
        "suffix",
        "user",
        "min_tokens",
    }
)


class ApiError(Exception):
    """携带 HTTP status 与 OpenAI error type 的结构化请求错误。"""

    def __init__(self, message: str, status: int = 400, err_type: str = "invalid_request_error"):
        super().__init__(message)
        self.message = message
        self.status = status
        self.err_type = err_type


def _error_response(message: str, status: int, err_type: str = "invalid_request_error") -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"error": {"message": message, "type": err_type, "code": status}},
    )


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def encode_chat(tokenizer, messages: list[dict]) -> list[int]:
    """chat 消息 → prompt token ids。transformers 5.x 返回 BatchEncoding，须取 input_ids；
    统一强转 int，确保脏类型在请求侧报错而不是穿进引擎线程。"""
    out = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
    if hasattr(out, "keys"):  # BatchEncoding / dict
        out = out["input_ids"]
    return [int(t) for t in out]


def create_app(engine, served_model: str) -> FastAPI:
    """创建 OpenAI-compatible completion 与 chat completion 应用。

    Args:
        engine: 提供 ``tokenizer``、``max_model_len``、``speculative``、``is_dead`` 与
            异步 ``generate()`` 的引擎。
        served_model: 对外响应中返回的模型名称。

    Returns:
        配置好错误处理、流式 SSE 与健康检查路由的 ``FastAPI`` 应用。
    """
    app = FastAPI(title="myvllm OpenAI-compatible server")
    app_created = int(time.time())

    @app.exception_handler(ApiError)
    async def _api_error(request, exc: ApiError):
        return _error_response(exc.message, exc.status, exc.err_type)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request, exc: RequestValidationError):
        first = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(p) for p in first.get("loc", ()))
        return _error_response(f"invalid request: {loc}: {first.get('msg', 'validation error')}", 400)

    def build_sampling_params(req, num_prompt_tokens: int, requested_max_tokens: int) -> SamplingParams:
        if req.n != 1 or (getattr(req, "best_of", None) or 1) != 1:
            raise ApiError("n > 1 / best_of > 1 is not supported")
        if getattr(req, "echo", False):
            raise ApiError("echo is not supported")
        if req.temperature < 0:
            raise ApiError("temperature must be non-negative")
        if not 0 < req.top_p <= 1:
            raise ApiError("top_p must be in (0, 1]")
        if req.top_k < 0:
            raise ApiError("top_k must be >= 0")
        if not 0 <= req.min_p <= 1:
            raise ApiError("min_p must be in [0, 1]")
        if not -2 <= req.presence_penalty <= 2:
            raise ApiError("presence_penalty must be in [-2, 2]")
        if requested_max_tokens < 1:
            raise ApiError("max_tokens must be >= 1")
        ignored = set(req.model_extra or ()) & IGNORED_PARAMS
        if ignored:
            logger.warning("忽略不支持的参数: %s", sorted(ignored))
        budget = engine.max_model_len - num_prompt_tokens
        if budget <= 0:
            raise ApiError(f"prompt 长度 {num_prompt_tokens} 超出 max_model_len {engine.max_model_len}")
        return SamplingParams(
            temperature=req.temperature,
            max_tokens=min(requested_max_tokens, budget),
            ignore_eos=req.ignore_eos,
            top_p=req.top_p,
            top_k=req.top_k,
            min_p=req.min_p,
            presence_penalty=req.presence_penalty,
        )

    def usage_dict(num_prompt_tokens: int, num_completion_tokens: int) -> dict:
        return {
            "prompt_tokens": num_prompt_tokens,
            "completion_tokens": num_completion_tokens,
            "total_tokens": num_prompt_tokens + num_completion_tokens,
        }

    # ---------------- completions ----------------

    @app.post("/v1/completions")
    async def completions(req: CompletionRequest):
        if isinstance(req.prompt, str):
            prompt_ids = engine.tokenizer.encode(req.prompt)
        else:
            prompt_ids = list(req.prompt)
        if not prompt_ids:
            raise ApiError("prompt must not be empty")
        sp = build_sampling_params(req, len(prompt_ids), req.max_tokens)
        rid = f"cmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        model_name = req.model or served_model

        def chunk(text: str, finish: str | None) -> dict:
            return {
                "id": rid,
                "object": "text_completion",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "text": text, "finish_reason": finish}],
            }

        if req.stream:
            include_usage = bool(req.stream_options and req.stream_options.include_usage)

            async def stream():
                completion_tokens = 0
                async for d in engine.generate(prompt_ids, sp):
                    completion_tokens += len(d.token_ids)
                    yield _sse(chunk(d.text_delta, d.finish_reason))
                if include_usage:
                    yield _sse(
                        {
                            "id": rid,
                            "object": "text_completion",
                            "created": created,
                            "model": model_name,
                            "choices": [],
                            "usage": usage_dict(len(prompt_ids), completion_tokens),
                        }
                    )
                yield "data: [DONE]\n\n"

            return StreamingResponse(stream(), media_type="text/event-stream")

        text, completion_tokens, finish = "", 0, None
        async for d in engine.generate(prompt_ids, sp):
            text += d.text_delta
            completion_tokens += len(d.token_ids)
            finish = d.finish_reason
        return {
            "id": rid,
            "object": "text_completion",
            "created": created,
            "model": model_name,
            "choices": [{"index": 0, "text": text, "finish_reason": finish}],
            "usage": usage_dict(len(prompt_ids), completion_tokens),
        }

    # ---------------- chat completions ----------------

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest):
        if not req.messages:
            raise ApiError("messages must not be empty")
        prompt_ids = encode_chat(engine.tokenizer, [m.model_dump() for m in req.messages])
        # 显式判 None：0 是非法值，须进校验报 400，不允许被 or 链静默换成默认值
        requested = req.max_tokens if req.max_tokens is not None else req.max_completion_tokens
        if requested is None:
            requested = 1024
        sp = build_sampling_params(req, len(prompt_ids), requested)
        rid = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        model_name = req.model or served_model

        def chunk(delta: dict, finish: str | None) -> dict:
            return {
                "id": rid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }

        if req.stream:
            include_usage = bool(req.stream_options and req.stream_options.include_usage)

            async def stream():
                yield _sse(chunk({"role": "assistant"}, None))
                completion_tokens, finish = 0, None
                async for d in engine.generate(prompt_ids, sp):
                    completion_tokens += len(d.token_ids)
                    finish = d.finish_reason
                    if d.text_delta:
                        yield _sse(chunk({"content": d.text_delta}, None))
                yield _sse(chunk({}, finish))
                if include_usage:
                    yield _sse(
                        {
                            "id": rid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [],
                            "usage": usage_dict(len(prompt_ids), completion_tokens),
                        }
                    )
                yield "data: [DONE]\n\n"

            return StreamingResponse(stream(), media_type="text/event-stream")

        text, completion_tokens, finish = "", 0, None
        async for d in engine.generate(prompt_ids, sp):
            text += d.text_delta
            completion_tokens += len(d.token_ids)
            finish = d.finish_reason
        return {
            "id": rid,
            "object": "chat.completion",
            "created": created,
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": finish,
                }
            ],
            "usage": usage_dict(len(prompt_ids), completion_tokens),
        }

    # ---------------- 辅助端点 ----------------

    @app.get("/v1/models")
    async def models():
        return {
            "object": "list",
            "data": [{"id": served_model, "object": "model", "created": app_created, "owned_by": "myvllm"}],
        }

    @app.get("/health")
    async def health():
        if engine.is_dead:
            return JSONResponse(status_code=503, content={"status": "dead"})
        return {"status": "ok"}

    return app
