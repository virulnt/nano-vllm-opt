"""一次 Attention 调用内的 KV 写入与 attention 计算后端。"""

from dataclasses import dataclass
from typing import Protocol

import torch

from myvllm.engine.kv_quant import KVQuantMode, get_kv_quant_mode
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
from operators.kv_cache.triton import quantize_and_scatter_per_token_head, store_kvcache


@dataclass(slots=True)
class KVCacheStorage:
    """单层 K/V payload、可选 8-bit 缩放页与可选跨层驱逐分数的轻量视图。"""

    k_cache: torch.Tensor
    v_cache: torch.Tensor
    k_scale_cache: torch.Tensor | None
    v_scale_cache: torch.Tensor | None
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


def _require_int8_storage(
    storage: KVCacheStorage, payload_dtype: torch.dtype = torch.int8
) -> None:
    if not _has_storage(storage):
        return
    if storage.k_cache.dtype != payload_dtype or storage.v_cache.dtype != payload_dtype:
        raise TypeError(f"8-bit backend 要求 K/V payload 为 {payload_dtype}")
    if storage.k_scale_cache is None or storage.v_scale_cache is None:
        raise ValueError("8-bit backend 要求 K/V 缩放页")
    expected_shape = tuple(storage.k_cache.shape[:-1])
    if (
        tuple(storage.k_scale_cache.shape) != expected_shape
        or tuple(storage.v_scale_cache.shape) != expected_shape
    ):
        raise ValueError("8-bit backend 要求缩放页 shape 为 payload.shape[:-1]")
    if (
        storage.k_scale_cache.dtype != torch.float32
        or storage.v_scale_cache.dtype != torch.float32
    ):
        raise TypeError("8-bit backend 要求 K/V 缩放页为 float32")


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
                storage.k_scale_cache,
                storage.v_scale_cache,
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
            storage.k_scale_cache,
            storage.v_scale_cache,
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
            storage.k_scale_cache,
            storage.v_scale_cache,
            metadata.block_tables,
            metadata.context_lens,
            scale=softmax_scale,
        )


class CudaQuantizedKVBackend:
    """融合写入、普通高精度 prefill 与融合 8-bit decode 的真实路径。"""

    def __init__(self, payload_dtype: torch.dtype = torch.int8):
        self.payload_dtype = payload_dtype

    def _store(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
    ) -> None:
        _require_int8_storage(storage, self.payload_dtype)
        if _has_storage(storage):
            quantize_and_scatter_per_token_head(
                k,
                v,
                metadata.slot_mapping,
                storage.k_cache,
                storage.v_cache,
                storage.k_scale_cache,
                storage.v_scale_cache,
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
        # prefix/chunked 命中：全量 KV 已在分页 int8 cache，走 consumer-fused read
        return paged_prefill_int8_triton(
            q,
            storage.k_cache,
            storage.v_cache,
            storage.k_scale_cache,
            storage.v_scale_cache,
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
            storage.k_scale_cache,
            storage.v_scale_cache,
            metadata.block_tables,
            metadata.context_lens,
            scale=softmax_scale,
            # Decode scheduler already knows this host integer.  Passing it
            # avoids a per-layer device→host sync merely to choose split-K.
            max_context_len=getattr(metadata, "max_seqlen_k", 0) or None,
        )


class CudaInt8KVBackend(CudaQuantizedKVBackend):
    """INT8 兼容 backend，保留 benchmark 乙档使用的 static 写入入口。"""

    def __init__(self):
        super().__init__(torch.int8)

    @staticmethod
    def _store(
        k: torch.Tensor,
        v: torch.Tensor,
        storage: KVCacheStorage,
        metadata: Context,
    ) -> None:
        _require_int8_storage(storage, torch.int8)
        if _has_storage(storage):
            quantize_and_scatter_per_token_head(
                k,
                v,
                metadata.slot_mapping,
                storage.k_cache,
                storage.v_cache,
                storage.k_scale_cache,
                storage.v_scale_cache,
                score_sum=storage.score_sum,
            )


class CudaFp8KVBackend(CudaQuantizedKVBackend):
    """FP8 E4M3FN backend；读侧复用 QUANT_KV 指针 dtype 特化。"""

    def __init__(self):
        super().__init__(torch.float8_e4m3fn)


def build_kv_backend(
    kvcache_dtype: str,
    attention_backend: str = "triton",
) -> KVCacheBackend:
    """根据配置构造无状态 backend。"""
    mode = get_kv_quant_mode(kvcache_dtype)
    if mode is KVQuantMode.NONE:
        if attention_backend == "triton":
            return _FP16_TRITON_BACKEND
        if attention_backend == "flash_attn":
            return _FP16_FLASH_BACKEND
        raise ValueError(f"未知 attention_backend: {attention_backend!r}")
    if mode in (
        KVQuantMode.INT8_PER_TOKEN_HEAD,
        KVQuantMode.FP8_PER_TOKEN_HEAD,
    ):
        if attention_backend != "triton":
            raise ValueError("8-bit KV Cache 不支持 flash_attn attention backend")
        return (
            _CUDA_INT8_BACKEND
            if mode is KVQuantMode.INT8_PER_TOKEN_HEAD
            else _CUDA_FP8_BACKEND
        )
    raise AssertionError(f"未处理的 KV 量化模式: {mode}")


_FP16_TRITON_BACKEND = Fp16KVBackend("triton")
_FP16_FLASH_BACKEND = Fp16KVBackend("flash_attn")
_CUDA_INT8_BACKEND = CudaInt8KVBackend()
_CUDA_FP8_BACKEND = CudaFp8KVBackend()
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
