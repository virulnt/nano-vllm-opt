import torch
from torch import nn

from myvllm.engine.kv_backend import KVCacheStorage, get_kv_backend
from myvllm.utils.context import get_context


class Attention(nn.Module):
    """按当前批次 ``Context`` 执行 prefill 或 paged decode attention。

    输入 q/k/v 使用展平 token 维，shape 分别为 ``[T, Hq, D]``、
    ``[T, Hkv, D]``、``[T, Hkv, D]``。KV payload、可选缩放页与驱逐分数
    由 ``ModelRunner`` 按层绑定，具体读写路径由进程级 KV backend 决定。
    """

    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.k_cache = self.v_cache = torch.tensor([])
        # 8-bit KV 的 per-token-per-kv-head FP32 缩放页；FP16 路径保持空张量。
        self.k_scale_cache = self.v_scale_cache = torch.tensor([])
        # 块级驱逐分数 float32[num_blocks]，全层共享同一张量；FP16 路径保持空张量。
        self.kv_score_sum = torch.tensor([])

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        context = get_context()
        storage = KVCacheStorage(
            self.k_cache,
            self.v_cache,
            self.k_scale_cache if self.k_scale_cache.numel() else None,
            self.v_scale_cache if self.v_scale_cache.numel() else None,
            self.kv_score_sum if self.kv_score_sum.numel() else None,
        )
        backend = get_kv_backend()
        if context.is_prefill:
            return backend.prefill(q, k, v, storage, context, self.scale)
        return backend.decode(q, k, v, storage, context, self.scale)
