import torch
from torch import nn

from myvllm.engine.kv.backend import KVCacheStorage, get_kv_backend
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
        # warmup 发生在 KV cache 绑定前，此时 score 为空；正式绑定后由
        # bind_kv_cache_to_modules 按模型执行顺序写入非负层号。
        self.layer_id = -1
        self.k_cache = self.v_cache = torch.tensor([])
        # 8-bit KV 的 per-token-per-kv-head FP32 缩放页；FP16 路径保持空张量。
        self.k_scale_cache = self.v_scale_cache = torch.tensor([])
        # 驱逐分数 float32[num_blocks, block_size, kv_heads]，独立于 KV payload
        # dtype、由全层共享；关闭 score 驱逐时保持为空。
        self.kv_score_sum = torch.tensor([])

    def _storage(self) -> KVCacheStorage:
        """返回当前层已绑定 KV payload、scale 与 score 页的轻量视图。"""
        return KVCacheStorage(
            self.k_cache,
            self.v_cache,
            self.k_scale_cache if self.k_scale_cache.numel() else None,
            self.v_scale_cache if self.v_scale_cache.numel() else None,
            self.kv_score_sum if self.kv_score_sum.numel() else None,
            self.layer_id,
        )

    def preprocess_and_store(
        self,
        qkv: torch.Tensor,
        positions: torch.Tensor,
        q_norm_weight: torch.Tensor,
        k_norm_weight: torch.Tensor,
        eps: float,
        cos_sin_cache: torch.Tensor,
    ) -> torch.Tensor:
        """委托当前 KV backend 执行 Qwen3 decode 的融合前处理与写入。

        Args:
            qkv: QKV projection 输出，融合路径会原地改写其 Q 段。
            positions: 当前 token 的绝对位置。
            q_norm_weight: Q RMSNorm 权重。
            k_norm_weight: K RMSNorm 权重。
            eps: RMSNorm epsilon。
            cos_sin_cache: 预计算的 NeoX RoPE FP32 cache。

        Returns:
            与 ``qkv`` 共享 storage 的 query view。

        Raises:
            RuntimeError: 当前 KV backend 不支持该 Qwen3 decode 融合路径。
        """
        context = get_context()
        return get_kv_backend().preprocess_and_store(
            qkv,
            positions,
            q_norm_weight,
            k_norm_weight,
            eps,
            cos_sin_cache,
            self._storage(),
            context,
        )

    def decode_cached(self, q: torch.Tensor) -> torch.Tensor:
        """只消费已写 cache；prefill 必须继续携带本轮原精度 K/V。"""
        context = get_context()
        if context.is_prefill:
            raise RuntimeError("Attention.decode_cached 只允许 decode context")
        return get_kv_backend().decode_cached(q, self._storage(), context, self.scale)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        context = get_context()
        storage = self._storage()
        backend = get_kv_backend()
        if context.is_prefill:
            return backend.prefill(q, k, v, storage, context, self.scale)
        return backend.decode(q, k, v, storage, context, self.scale)
