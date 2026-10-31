import torch
from torch import nn

from myvllm.context import get_context
from myvllm.engine.kv.backend import KVAttention, KVCacheStorage


class Attention(nn.Module):
    """按当前批次 ``Context`` 执行 prefill 或 paged decode attention。

    输入 q/k/v 使用展平 token 维，shape 分别为 ``[T, Hq, D]``、
    ``[T, Hkv, D]``、``[T, Hkv, D]``。KV payload 与可选缩放页
    由 worker 按层绑定；同一 worker 的 Target 和 Draft 共用 KV 执行对象。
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
        self.kv_attention: KVAttention | None = None
        empty = torch.empty(0)
        self.kv_storage = KVCacheStorage(empty, empty, None, None)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        context = get_context()
        storage = self.kv_storage
        backend = self.kv_attention
        if backend is None:
            raise RuntimeError("Attention 尚未绑定 worker 的 KV 执行对象")
        if context.is_prefill:
            return backend.prefill(q, k, v, storage, context, self.scale)
        return backend.decode(q, k, v, storage, context, self.scale)
