from dataclasses import dataclass


@dataclass(slots=True)
class SamplingParams:
    """单条生成请求的采样与停止参数。

    ``temperature=0`` 表示贪心解码；``max_tokens`` 只限制新增 token，不包含
    prompt 长度。
    """

    temperature: float = 1.0
    max_tokens: int = 64
    ignore_eos: bool = False

    def __post_init__(self):
        assert self.temperature >= 0, "temperature must be non-negative (0 = greedy)"
        # <=0 时判停条件 num_completion_tokens == max_tokens 永不命中，序列会无界增长
        assert self.max_tokens >= 1, "max_tokens must be >= 1"
