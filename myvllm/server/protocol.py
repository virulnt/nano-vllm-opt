from pydantic import BaseModel, ConfigDict


class StreamOptions(BaseModel):
    include_usage: bool = False


class ChatMessage(BaseModel):
    role: str
    content: str


class CompletionRequest(BaseModel):
    # 未声明的参数（top_p 等）收进 model_extra，忽略并告警，不硬拒——标准工具常带
    model_config = ConfigDict(extra="allow")

    model: str = ""
    prompt: str | list[int]
    max_tokens: int = 16
    temperature: float = 1.0
    stream: bool = False
    stream_options: StreamOptions | None = None
    ignore_eos: bool = False  # vLLM 扩展字段，压测必需
    n: int = 1
    best_of: int | None = None
    echo: bool = False


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = ""
    messages: list[ChatMessage]
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    temperature: float = 1.0
    stream: bool = False
    stream_options: StreamOptions | None = None
    ignore_eos: bool = False
    n: int = 1
