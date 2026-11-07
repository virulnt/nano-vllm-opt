import torch
import torch.nn.functional as F
from torch import nn

from myvllm.context import get_context
from myvllm.loader import default_weight_loader


class TokenEmbedding(nn.Module):
    """单卡完整词表 embedding。"""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
    ):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim))
        self.weight.weight_loader = default_weight_loader

    def forward(self, x: torch.Tensor):
        return F.embedding(x, self.weight)


class LMHead(TokenEmbedding):
    """复用完整词表 embedding 权重计算 logits。"""

    def forward(self, x: torch.Tensor):
        context = get_context()
        if context.logits_indices is not None:
            # 投机验证：只保留需要的 query 行（decode 全行 + prefill 末位）
            x = x[context.logits_indices].contiguous()
        elif context.is_prefill:
            last_indices = context.cu_seqlens_q[1:] - 1
            x = x[last_indices].contiguous()
        return F.linear(x, self.weight)
