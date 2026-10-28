"""单层 KV 写入及 FlashInfer attention。"""

from dataclasses import dataclass

import torch

from myvllm.engine.kv.flashinfer import run_fresh, run_paged
from myvllm.engine.kv.quant import KVQuantMode, get_kv_quant_mode
from myvllm.utils.context import Context, PrefillGroup
from operators.kv.cuda import store_fp16, store_fp8


@dataclass(slots=True)
class KVCacheStorage:
    """单层 KV cache 及可选 scale 页。"""

    k_cache: torch.Tensor
    v_cache: torch.Tensor
    k_scale_cache: torch.Tensor | None
    v_scale_cache: torch.Tensor | None


class KVAttention:
    """Worker 内共享的 KV 执行路径；先写全批 cache，再按组读取。"""

    def __init__(self, kvcache_dtype: str) -> None:
        self.fp8 = get_kv_quant_mode(kvcache_dtype) is KVQuantMode.FP8_PER_TOKEN_HEAD

    def prefill(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
        softmax_scale: float,
    ) -> torch.Tensor:
        groups = _validated_prefill_groups(metadata, q.size(0))
        self._store(k, v, storage, metadata)

        if groups is None:
            return self._prefill_attention(
                q,
                k,
                v,
                storage,
                metadata,
                softmax_scale,
            )

        return torch.cat(
            [
                self._prefill_attention(
                    q[group.query_start : group.query_end],
                    k[group.query_start : group.query_end],
                    v[group.query_start : group.query_end],
                    storage,
                    group,
                    softmax_scale,
                )
                for group in groups
            ],
            dim=0,
        )

    def decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
        softmax_scale: float,
    ) -> torch.Tensor:
        self._store(k, v, storage, metadata)
        return self._decode_cached(q, storage, metadata, softmax_scale)

    def _store(self, k, v, storage: KVCacheStorage, metadata: Context) -> None:
        if not _has_storage(storage):
            return  # 首轮 warmup 先于 KV 分配，只读本轮 K/V。
        if self.fp8:
            _require_fp8_storage(storage)
            store_fp8(k, v, metadata.slot_mapping, storage.k_cache, storage.v_cache,
                      storage.k_scale_cache, storage.v_scale_cache)
        else:
            store_fp16(k, v, metadata.slot_mapping, storage.k_cache, storage.v_cache)

    def _prefill_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context | PrefillGroup,
        softmax_scale: float,
    ) -> torch.Tensor:
        # Fresh prefill 读取本轮原精度 K/V。
        if metadata.block_tables is None:
            return run_fresh(q, k, v, metadata, softmax_scale)

        # FP8 的单 token/sequence mixed group 直接走 decode wrapper。
        decode_context_lens = getattr(metadata, "context_lens", None)
        if self.fp8 and decode_context_lens is not None:
            if q.size(0) != decode_context_lens.numel():
                raise ValueError(
                    "带 context_lens 的 prefill 组必须每条序列恰好一行 query："
                    f"{q.size(0)} 行 vs "
                    f"{decode_context_lens.numel()} 条序列"
                )
            return self._decode_cached(q, storage, metadata, softmax_scale)

        # Prefix/chunked prefill 直接读 paged cache 及其可选 scale。
        return run_paged(q, storage, metadata, softmax_scale)

    def _decode_cached(
        self,
        q: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context | PrefillGroup,
        softmax_scale: float,
    ) -> torch.Tensor:
        _require_decode_metadata(metadata)
        return run_paged(q, storage, metadata, softmax_scale)


def _has_storage(storage: KVCacheStorage) -> bool:
    return bool(storage.k_cache.numel() and storage.v_cache.numel())


def _require_decode_metadata(metadata: Context | PrefillGroup) -> None:
    if getattr(metadata, "is_prefill", False):
        raise RuntimeError("decode_cached 只允许 decode metadata")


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
