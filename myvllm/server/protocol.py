from pydantic import BaseModel, ConfigDict


class StreamOptions(BaseModel):
    """流式响应的兼容选项；当前只实现结束前附带 usage。"""

    include_usage: bool = False


class ChatMessage(BaseModel):
    """chat template 接受的单条 role/content 消息。"""

    role: str
    content: str


class CompletionRequest(BaseModel):
    """服务端当前支持的 OpenAI completions 请求子集。"""

    # 未声明的参数收进 model_extra，忽略并告警，不硬拒——标准工具常带扩展字段。
    model_config = ConfigDict(extra="allow")

    model: str = ""
    prompt: str | list[int]
    max_tokens: int = 16
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    presence_penalty: float = 0.0
    stream: bool = False
    stream_options: StreamOptions | None = None
    ignore_eos: bool = False  # vLLM 扩展字段，压测必需
    n: int = 1
    best_of: int | None = None
    echo: bool = False


class ChatCompletionRequest(BaseModel):
    """服务端当前支持的 OpenAI chat completions 请求子集。"""

    model_config = ConfigDict(extra="allow")

    model: str = ""
    messages: list[ChatMessage]
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    presence_penalty: float = 0.0
    stream: bool = False
    stream_options: StreamOptions | None = None
    ignore_eos: bool = False
    n: int = 1
