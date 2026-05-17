"""一次 Attention 调用内的 KV 写入与 attention 计算后端。"""

from dataclasses import dataclass
from typing import Protocol

import torch

from myvllm.utils.context import Context
from operators.mini_flash_attention.pytorch import varlen_attention_ref
from operators.mini_flash_attention.triton.decode import paged_decode_triton
from operators.mini_flash_attention.triton.paged_decode_int8 import paged_decode_int8
from operators.mini_flash_attention.triton.prefill import (
    paged_prefill_int8_triton,
    paged_prefill_triton,
    varlen_prefill_triton,
)
from operators.kv_cache.pytorch import (
    paged_attention_int8_reference,
    paged_prefill_attention_int8_reference,
    scatter_int8_reference,
)
from operators.kv_cache.triton import quantize_and_scatter_int8, store_kvcache


@dataclass(slots=True)
class KVCacheStorage:
    """单层 K/V payload、可选 INT8 qparams 页与可选跨层驱逐分数的轻量视图。"""

    k_cache: torch.Tensor
    v_cache: torch.Tensor
    k_qparams: torch.Tensor | None
    v_qparams: torch.Tensor | None
    score_sum: torch.Tensor | None = None


class KVCacheBackend(Protocol):
    """Attention 的 KV 写入与读取策略接口。

    ``prefill`` 和 ``decode`` 必须先把本轮 K/V 写入 ``storage``，再按
    ``metadata`` 选择 dense 或 paged 读取；返回张量保持 query 的逻辑 shape。
    """

    def prefill(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
        softmax_scale: float,
    ) -> torch.Tensor: ...

    def decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
        softmax_scale: float,
    ) -> torch.Tensor: ...


def _import_flash_attn():
    """延迟导入可选的 flash-attn 对照后端。"""
    try:
        import flash_attn
    except ImportError as error:
        raise ImportError(
            "attention_backend='flash_attn' 需要 flash-attn 库（仅用于对比基线），"
            "默认 triton 后端无需安装"
        ) from error
    return flash_attn


class Fp16KVBackend:
    """保持既有模型 dtype KV Cache 行为的无状态 backend。"""

    def __init__(self, attention_backend: str = "triton"):
        if attention_backend not in ("flash_attn", "triton"):
            raise ValueError(f"未知 attention_backend: {attention_backend!r}")
        self.attention_backend = attention_backend

    @staticmethod
    def _store(
        k: torch.Tensor,
        v: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
    ) -> None:
        if storage.k_cache.numel() and storage.v_cache.numel():
            store_kvcache(
                k,
                v,
                storage.k_cache,
                storage.v_cache,
                metadata.slot_mapping,
            )

    def prefill(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
        softmax_scale: float,
    ) -> torch.Tensor:
        self._store(k, v, storage, metadata)
        if self.attention_backend == "triton":
            if metadata.block_tables is not None:
                return paged_prefill_triton(
                    q,
                    storage.k_cache,
                    storage.v_cache,
                    metadata.block_tables,
                    metadata.cu_seqlens_q,
                    metadata.cu_seqlens_k,
                    metadata.max_seqlen_q,
                    scale=softmax_scale,
                )
            return varlen_prefill_triton(
                q,
                k,
                v,
                metadata.cu_seqlens_q,
                metadata.cu_seqlens_k,
                metadata.max_seqlen_q,
                scale=softmax_scale,
            )

        if metadata.block_tables is not None:
            k, v = storage.k_cache, storage.v_cache
        return _import_flash_attn().flash_attn_varlen_func(
            q,
            k,
            v,
            max_seqlen_q=metadata.max_seqlen_q,
            cu_seqlens_q=metadata.cu_seqlens_q,
            max_seqlen_k=metadata.max_seqlen_k,
            cu_seqlens_k=metadata.cu_seqlens_k,
            softmax_scale=softmax_scale,
            causal=True,
            block_table=metadata.block_tables,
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
        if self.attention_backend == "triton":
            return paged_decode_triton(
                q,
                storage.k_cache,
                storage.v_cache,
                metadata.block_tables,
                metadata.context_lens,
                scale=softmax_scale,
            )
        return _import_flash_attn().flash_attn_with_kvcache(
            q.unsqueeze(1),
            storage.k_cache,
            storage.v_cache,
            cache_seqlens=metadata.context_lens,
            block_table=metadata.block_tables,
            softmax_scale=softmax_scale,
            causal=True,
        )


def _has_storage(storage: KVCacheStorage) -> bool:
    return bool(storage.k_cache.numel() and storage.v_cache.numel())


def _require_int8_storage(storage: KVCacheStorage) -> None:
    if not _has_storage(storage):
        return
    if storage.k_cache.dtype != torch.uint8 or storage.v_cache.dtype != torch.uint8:
        raise TypeError("INT8 backend 要求 K/V payload 为 torch.uint8")
    if storage.k_qparams is None or storage.v_qparams is None:
        raise ValueError("INT8 backend 要求 K/V qparams 页")
    expected_shape = storage.k_cache.shape[:-1] + (2,)
    if (
        tuple(storage.k_qparams.shape) != expected_shape
        or tuple(storage.v_qparams.shape) != expected_shape
    ):
        raise ValueError("INT8 backend 要求 qparams shape 为 payload.shape[:-1] + (2,)")
    if (
        storage.k_qparams.dtype != storage.v_qparams.dtype
        or storage.k_qparams.dtype not in (torch.float16, torch.bfloat16)
    ):
        raise TypeError("INT8 backend 要求 K/V qparams 同为模型 FP16/BF16 dtype")


class TorchReferenceKVBackend:
    """纯 PyTorch INT8 路径，作为融合 kernel 的长期 correctness oracle。"""

    @staticmethod
    def _store(
        k: torch.Tensor,
        v: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
    ) -> None:
        _require_int8_storage(storage)
        if _has_storage(storage):
            scatter_int8_reference(
                k,
                v,
                metadata.slot_mapping,
                storage.k_cache,
                storage.v_cache,
                storage.k_qparams,
                storage.v_qparams,
                score_sum=storage.score_sum,
            )

    def prefill(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
        softmax_scale: float,
    ) -> torch.Tensor:
        self._store(k, v, storage, metadata)
        if metadata.block_tables is None:
            return varlen_attention_ref(
                q,
                k,
                v,
                metadata.cu_seqlens_q,
                metadata.cu_seqlens_k,
                scale=softmax_scale,
            )
        return paged_prefill_attention_int8_reference(
            q,
            storage.k_cache,
            storage.v_cache,
            storage.k_qparams,
            storage.v_qparams,
            metadata.block_tables,
            metadata.cu_seqlens_q,
            metadata.cu_seqlens_k,
            scale=softmax_scale,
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
        return paged_attention_int8_reference(
            q,
            storage.k_cache,
            storage.v_cache,
            storage.k_qparams,
            storage.v_qparams,
            metadata.block_tables,
            metadata.context_lens,
            scale=softmax_scale,
        )


class CudaInt8KVBackend:
    """融合写入、普通高精度 prefill 与融合 INT8 decode 的真实路径。"""

    @staticmethod
    def _store(
        k: torch.Tensor,
        v: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
    ) -> None:
        _require_int8_storage(storage)
        if _has_storage(storage):
            quantize_and_scatter_int8(
                k,
                v,
                metadata.slot_mapping,
                storage.k_cache,
                storage.v_cache,
                storage.k_qparams,
                storage.v_qparams,
                score_sum=storage.score_sum,
            )

    def prefill(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
        softmax_scale: float,
    ) -> torch.Tensor:
        self._store(k, v, storage, metadata)
        if metadata.block_tables is None:
            # fresh prefill：K/V 全新且未量化，直接用 raw FP16 更准（与 FP16 backend 一致）
            return varlen_prefill_triton(
                q,
                k,
                v,
                metadata.cu_seqlens_q,
                metadata.cu_seqlens_k,
                metadata.max_seqlen_q,
                scale=softmax_scale,
            )
        # prefix/chunked 命中：全量 KV 已在分页 uint8 cache，走 consumer-fused read
        return paged_prefill_int8_triton(
            q,
            storage.k_cache,
            storage.v_cache,
            storage.k_qparams,
            storage.v_qparams,
            metadata.block_tables,
            metadata.cu_seqlens_q,
            metadata.cu_seqlens_k,
            metadata.max_seqlen_q,
            scale=softmax_scale,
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
        return paged_decode_int8(
            q,
            storage.k_cache,
            storage.v_cache,
            storage.k_qparams,
            storage.v_qparams,
            metadata.block_tables,
            metadata.context_lens,
            scale=softmax_scale,
            # Decode scheduler already knows this host integer.  Passing it
            # avoids a per-layer device→host sync merely to choose split-K.
            max_context_len=getattr(metadata, "max_seqlen_k", 0) or None,
        )


def build_kv_backend(
    kvcache_dtype: str,
    attention_backend: str = "triton",
) -> KVCacheBackend:
    """根据配置构造无状态 backend。"""
    if kvcache_dtype == "fp16":
        if attention_backend == "triton":
            return _FP16_TRITON_BACKEND
        if attention_backend == "flash_attn":
            return _FP16_FLASH_BACKEND
        raise ValueError(f"未知 attention_backend: {attention_backend!r}")
    if kvcache_dtype == "int8":
        if attention_backend != "triton":
            raise ValueError("INT8 KV Cache 不支持 flash_attn attention backend")
        return _CUDA_INT8_BACKEND
    raise ValueError(f"未知 kvcache_dtype: {kvcache_dtype!r}")


_FP16_TRITON_BACKEND = Fp16KVBackend("triton")
_FP16_FLASH_BACKEND = Fp16KVBackend("flash_attn")
_CUDA_INT8_BACKEND = CudaInt8KVBackend()
_KV_BACKEND: KVCacheBackend = _FP16_TRITON_BACKEND


def set_kv_backend(backend: KVCacheBackend) -> None:
    """设置当前进程所有 Attention 模块共享的 KV backend。"""
    global _KV_BACKEND
    _KV_BACKEND = backend


def get_kv_backend() -> KVCacheBackend:
    """返回当前进程所有 Attention 层共享的 KV backend。"""
    return _KV_BACKEND


def set_attention_backend(attention_backend: str) -> None:
    """兼容旧入口：为 FP16 KV 路径切换 attention 实现。"""
    set_kv_backend(build_kv_backend("fp16", attention_backend))
