from dataclasses import dataclass


@dataclass(slots=True)
class SamplingParams:
    """单条生成请求的采样、logits 处理与停止参数。

    ``temperature=0`` 表示贪心解码；此时 top-p/top-k/min-p 不参与选 token，
    presence penalty 仍在 argmax 前生效。``max_tokens`` 只限制新增 token。
    """

    temperature: float = 1.0
    max_tokens: int = 64
    ignore_eos: bool = False
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    presence_penalty: float = 0.0

    def __post_init__(self):
        assert self.temperature >= 0, "temperature must be non-negative (0 = greedy)"
        # <=0 时判停条件 num_completion_tokens == max_tokens 永不命中，序列会无界增长
        assert self.max_tokens >= 1, "max_tokens must be >= 1"
        assert 0 < self.top_p <= 1, "top_p must be in (0, 1]"
        assert self.top_k >= 0, "top_k must be >= 0 (0 = disabled)"
        assert 0 <= self.min_p <= 1, "min_p must be in [0, 1]"
        assert -2 <= self.presence_penalty <= 2, "presence_penalty must be in [-2, 2]"

    @property
    def uses_distribution_filters(self) -> bool:
        return self.top_p < 1 or self.top_k > 0 or self.min_p > 0
