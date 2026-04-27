import torch
from torch import nn


class Sampler(nn.Module):
    """逐序列执行贪心或 temperature sampling。

    ``temperatures`` 与 logits 的 batch 行一一对应；零温度行走 argmax，其余行
    使用 Gumbel-max，因而同一批次可混合两种策略。
    """

    @torch.compile
    def forward(self, logits: torch.Tensor, temperatures: torch.Tensor):
        # temperature==0 走贪心。除法用 clamp 后的温度防 NaN，脏行结果被 where 丢弃
        sampled = self.sample(self.probs(logits, temperatures.clamp_min(1e-10)))
        return torch.where(temperatures == 0, logits.argmax(dim=-1), sampled)

    def probs(self, logits: torch.Tensor, temperatures: torch.Tensor) -> torch.Tensor:
        # 不原地改入参：投机验证会复用同一份 logits/probs
        logits = logits.float() / temperatures.unsqueeze(dim=1)
        return torch.softmax(logits, dim=-1)

    def sample(self, probs: torch.Tensor) -> torch.Tensor:
        # gumbel-max：对每行按 probs 采样，不原地改 probs
        q = torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)
        return probs.div(q).argmax(dim=-1)
