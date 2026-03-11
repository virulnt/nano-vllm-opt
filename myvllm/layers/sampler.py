import torch
from torch import nn


class Sampler(nn.Module):

    @torch.compile
    def forward(self, logits: torch.Tensor, temperatures: torch.Tensor):
        return self.sample(self.probs(logits, temperatures))

    def probs(self, logits: torch.Tensor, temperatures: torch.Tensor) -> torch.Tensor:
        # 不原地改入参：投机验证会复用同一份 logits/probs
        logits = logits.float() / temperatures.unsqueeze(dim=1)
        return torch.softmax(logits, dim=-1)

    def sample(self, probs: torch.Tensor) -> torch.Tensor:
        # gumbel-max：对每行按 probs 采样，不原地改 probs
        q = torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)
        return probs.div(q).argmax(dim=-1)
