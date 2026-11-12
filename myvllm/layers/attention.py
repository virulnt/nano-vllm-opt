from dataclasses import dataclass

import torch
from torch import nn

from myvllm.context import Context, PrefillGroup, get_context
from operators.kv import store_fp8, store_fp16
from operators.kv.flashinfer import run_fresh, run_paged


@dataclass(slots=True)
class KVCacheStorage:
    """单层 KV cache 及可选 scale 页。"""

    k_cache: torch.Tensor
    v_cache: torch.Tensor
    k_scale_cache: torch.Tensor | None
    v_scale_cache: torch.Tensor | None


class Attention(nn.Module):
    """按当前批次 ``Context`` 执行 prefill 或 paged decode attention。

    输入 q/k/v 使用展平 token 维，shape 分别为 ``[T, Hq, D]``、
    ``[T, Hkv, D]``、``[T, Hkv, D]``。KV payload 与可选缩放页
    由 worker 在 warmup 后按层绑定。
    """

    generic = False
    use_flashinfer = True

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
        empty = torch.empty(0)
        self.kv_storage = KVCacheStorage(empty, empty, None, None)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        context = get_context()
        storage = self.kv_storage
        groups = _validated_prefill_groups(context, q.size(0)) if context.is_prefill else None
        # 先写全批再按组读取；首次 warmup 还没有缓存，fresh prefill 直接读本步 K/V。
        if storage.k_cache.numel() and storage.v_cache.numel():
            if self.generic:
                from myvllm.generic import write_kv

                write_kv(storage, context.slot_mapping, k, v, unpadded=True)
            elif storage.k_cache.dtype == torch.float8_e4m3fn:
                _require_fp8_storage(storage)
                store_fp8(k, v, context.slot_mapping, storage.k_cache, storage.v_cache,
                          storage.k_scale_cache, storage.v_scale_cache)
            else:
                store_fp16(k, v, context.slot_mapping, storage.k_cache, storage.v_cache)

        if not context.is_prefill:
            if not self.use_flashinfer:
                from myvllm.generic import torch_attention

                return torch_attention(q, k, v, storage, context, self.scale)
            return run_paged(q, storage, context, self.scale)
        if groups is None:
            return self._prefill(q, k, v, context)
        outputs = []
        for group in groups:
            rows = slice(group.query_start, group.query_end)
            outputs.append(self._prefill(q[rows], k[rows], v[rows], group))
        return torch.cat(outputs, dim=0)

    def _prefill(self, q, k, v, metadata: Context | PrefillGroup):
        if not self.use_flashinfer:
            from myvllm.generic import torch_attention

            return torch_attention(q, k, v, self.kv_storage, metadata, self.scale)
        if metadata.block_tables is None:
            return run_fresh(q, k, v, metadata, self.scale)

        storage = self.kv_storage
        if storage.k_cache.dtype == torch.float8_e4m3fn and metadata.context_lens is not None:
            if q.size(0) != metadata.context_lens.numel():
                raise ValueError(
                    "带 context_lens 的 prefill 组必须每条序列恰好一行 query："
                    f"{q.size(0)} 行 vs {metadata.context_lens.numel()} 条序列"
                )
            if getattr(metadata, "is_prefill", False):
                raise RuntimeError("decode_cached 只允许 decode metadata")
        return run_paged(q, storage, metadata, self.scale)


def _validated_prefill_groups(
    metadata: Context,
    num_query_rows: int,
) -> tuple[PrefillGroup, ...] | None:
    """校验 mixed-prefill 分组完整覆盖 query。"""
    groups = getattr(metadata, "prefill_groups", None)
    if not groups:
        return None

    expected_start = 0
    for group in groups:
        if group.query_start != expected_start or group.query_end <= group.query_start:
            raise ValueError(
                "prefill_groups 必须按顺序无空洞覆盖 query："
                f"期望 start={expected_start}，实际 "
                f"[{group.query_start}, {group.query_end})"
            )
        expected_start = group.query_end

    if expected_start != num_query_rows:
        raise ValueError(f"prefill_groups 只覆盖 {expected_start}/{num_query_rows} 个 query 行")
    return groups


def _require_fp8_storage(
    storage: KVCacheStorage,
    payload_dtype: torch.dtype = torch.float8_e4m3fn,
) -> None:
    if storage.k_cache.dtype != payload_dtype or storage.v_cache.dtype != payload_dtype:
        raise TypeError(f"8-bit backend 要求 K/V payload 为 {payload_dtype}")
    if storage.k_scale_cache is None or storage.v_scale_cache is None:
        raise ValueError("8-bit backend 要求 K/V 缩放页")

    expected_shape = tuple(storage.k_cache.shape[:-1])
    if tuple(storage.k_scale_cache.shape) != expected_shape or tuple(storage.v_scale_cache.shape) != expected_shape:
        raise ValueError("8-bit backend 要求缩放页 shape 为 payload.shape[:-1]")
    if storage.k_scale_cache.dtype != torch.float32 or storage.v_scale_cache.dtype != torch.float32:
        raise TypeError("8-bit backend 要求 K/V 缩放页为 float32")
