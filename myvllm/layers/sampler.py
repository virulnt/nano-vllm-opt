import torch
from torch import nn


class Sampler(nn.Module):
    """逐序列执行 greedy 或 temperature/top-p/top-k/min-p sampling。

    参数张量与 logits 的 batch 行一一对应，因此同一批次可以混合不同策略。
    presence penalty 依赖每条序列的历史 token，由 ``ModelRunner`` 在调用前处理。
    """

    def forward_eager(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        top_ps: torch.Tensor | None = None,
        top_ks: torch.Tensor | None = None,
        min_ps: torch.Tensor | None = None,
    ):
        # temperature==0 走贪心。除法用 clamp 后的温度防 NaN，采样分支结果被 where 丢弃。
        sampled = self.sample(
            self.probs(
                logits,
                temperatures.clamp_min(1e-10),
                top_ps=top_ps,
                top_ks=top_ks,
                min_ps=min_ps,
            )
        )
        return torch.where(temperatures == 0, logits.argmax(dim=-1), sampled)

    forward = torch.compile(forward_eager)

    def probs(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        top_ps: torch.Tensor | None = None,
        top_ks: torch.Tensor | None = None,
        min_ps: torch.Tensor | None = None,
        *,
        max_top_k: int | None = None,
    ) -> torch.Tensor:
        """构造完整词表分布；实验参数 max_top_k 不保证与全词表路径的 top-p 截断一致。"""
        scores = logits.float() / temperatures.unsqueeze(dim=1)
        batch, vocab = scores.shape
        shortlist = None

        if max_top_k is not None:
            from operators.sampling.top_k import top_k_indices

            # 先按 ID 排小表，后续两个稳定排序与宽词表的 Torch radix sort 使用同一并列顺序。
            shortlist = top_k_indices(scores, max_top_k).sort(dim=-1).values
            scores = scores.gather(1, shortlist)
            vocab = max_top_k

        if top_ks is not None:
            sorted_indices = scores.argsort(dim=-1, descending=True, stable=shortlist is not None)
            ranks = torch.arange(vocab, device=scores.device).expand(batch, -1)
            remove_sorted = (top_ks.unsqueeze(1) > 0) & (ranks >= top_ks.unsqueeze(1))
            remove = torch.zeros_like(remove_sorted).scatter(1, sorted_indices, remove_sorted)
            scores = scores.masked_fill(remove, -torch.inf)

        probs = torch.softmax(scores, dim=-1)
        if top_ps is not None:
            sorted_probs, sorted_indices = probs.sort(dim=-1, descending=True, stable=shortlist is not None)
            remove_sorted = sorted_probs.cumsum(dim=-1) > top_ps.unsqueeze(1)
            # 保留第一个让累计概率越过阈值的 token，与 Transformers TopPLogitsWarper 一致。
            remove_sorted[:, 1:] = remove_sorted[:, :-1].clone()
            remove_sorted[:, 0] = False
            remove = torch.zeros_like(remove_sorted).scatter(1, sorted_indices, remove_sorted)
            probs = probs.masked_fill(remove, 0.0)

        if min_ps is not None:
            threshold = probs.max(dim=-1, keepdim=True).values * min_ps.unsqueeze(1)
            probs = probs.masked_fill(probs < threshold, 0.0)

        probs = probs / probs.sum(dim=-1, keepdim=True)
        if shortlist is not None:
            return probs.new_zeros(logits.shape).scatter_(1, shortlist, probs)
        return probs

    def sample(self, probs: torch.Tensor) -> torch.Tensor:
        # gumbel-max：对每行按 probs 采样，不原地改 probs
        q = torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)
        return probs.div(q).argmax(dim=-1)
